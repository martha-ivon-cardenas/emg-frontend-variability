"""Sim-to-real contraction detection with leave-one-device-out validation.

Usage:  python experiments.py
Output: results/table_detection.csv, results/table_detection_summary.csv

Conditions
  B0  threshold detector on the normalised envelope (no learning)
  B1  CNN trained on reference (BIOPAC) envelopes only
  B2  CNN trained on reference + simulated versions of the other devices
      (documented hardware, calibrated parameter)
  B3  B2 + domain randomisation of the front-end (random filter, noise,
      offset, resolution, envelope smoothing and output compression)
For each held-out device d: training never sees d's hardware nor d's subjects.
Test 1 (real):  real recordings of d; metric = |detected - 5| contractions.
Test 2 (sim):   d simulated from its own subjects; frame-level F1.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from emgsim import (FS_REF, HW, SUBJECTS, bandpass, contractions, envelope,
                    fit_parameter, load_biopac, load_prototype, reference_envelope,
                    simulate)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FR = 20                    # frame rate of the model input (Hz)
N_EXPECTED = 5             # contractions per recording (protocol)
SEEDS = [0, 1, 2, 3, 4]
DEVICES_TEST = ["ASTRA", "BalanceChampion", "MyoLink", "MyoTurtle", "Squishup"]
torch.set_num_threads(2)


# ----------------------------------------------------------------- helpers
def to_frames(t, e, T=None):
    T = T if T is not None else t[-1]
    grid = np.arange(0, T, 1 / FR)
    return np.interp(grid, t, e)


def normalise(z):
    lo, hi = np.percentile(z, 10), np.percentile(z, 98)
    return np.clip((z - lo) / (hi - lo + 1e-12), -0.5, 2.0)


def labels_from_reference(e_ref):
    seg = contractions(e_ref, FS_REF)
    n = int(len(e_ref) / FS_REF * FR)
    y = np.zeros(n, np.float32)
    for a, b in seg:
        y[int(a * FR):int(b * FR)] = 1
    return y


def postprocess(p, thr=0.5):
    on = p > thr
    k = 5
    on = np.convolve(on.astype(float), np.ones(k) / k, "same") > 0.5
    d = np.diff(np.r_[0, on.astype(int), 0])
    seg = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if seg and (a - seg[-1][1]) / FR < 1.0:
            seg[-1] = (seg[-1][0], b)
        else:
            seg.append((a, b))
    seg = [(a, b) for a, b in seg if (b - a) / FR >= 0.3]
    mask = np.zeros(len(p), bool)
    for a, b in seg:
        mask[a:b] = True
    return len(seg), mask


def f1(mask, y):
    tp = np.sum(mask & (y > .5)); fp = np.sum(mask & (y < .5)); fn = np.sum(~mask & (y > .5))
    return 2 * tp / (2 * tp + fp + fn + 1e-12)


# ------------------------------------------------------------ data assembly
def build_reference():
    ref = {}
    for code, dev, bfile, pfile, good in SUBJECTS:
        if not good:
            continue
        x = load_biopac(dev, bfile)
        e = reference_envelope(x)
        ref[code] = dict(device=dev, x=x, y=labels_from_reference(e),
                         z=normalise(to_frames(np.arange(len(e)) / FS_REF, e)), pfile=pfile)
    return ref


def calibrated_params(ref):
    """One parameter per device, fitted on all its paired subjects (median)."""
    par = {}
    for dev in DEVICES_TEST:
        ps = []
        for code, r in ref.items():
            if r["device"] == dev and r["pfile"]:
                target = __import__("emgsim").contrast_db(load_prototype(dev, r["pfile"])[1])
                ps.append(fit_parameter(r["x"], HW[dev], target)[0])
        par[dev] = float(np.median(ps))
    par["CyberQuack"] = par["TorreBluey"] = 0.01      # report-only: generic noise
    return par


def sim_frames(x, hw, par, seed):
    kw = dict(offset=par, sigma=0.002) if hw["out"] == "env_off" else dict(sigma=par)
    e = simulate(x, hw, seed=seed, **kw)
    return normalise(to_frames(np.arange(len(e)) / FS_REF, e))


def random_frontend(x, rng):
    hw = dict(order=int(rng.integers(2, 13)), lo=float(rng.uniform(15, 45)),
              hi=float(rng.uniform(300, 500)), notch=bool(rng.random() < .5),
              bits=int(rng.choice([10, 12, 14])), out="env_off" if rng.random() < .4 else "raw")
    sigma = float(10 ** rng.uniform(-3, -0.7))
    offset = float(10 ** rng.uniform(-3, -0.7)) if hw["out"] == "env_off" else 0.0
    e = simulate(x, hw, sigma=sigma, offset=offset, seed=int(rng.integers(1e9)))
    w = int(rng.uniform(0.1, 0.5) * FS_REF)                     # envelope smoothing
    e = np.convolve(e, np.ones(w) / w, "same")
    if rng.random() < .3:                                       # output compression
        c = np.percentile(e, 90) * rng.uniform(.3, 3)
        e = c * np.tanh(e / c)
    return normalise(to_frames(np.arange(len(e)) / FS_REF, e))


# ------------------------------------------------------------------- model
class TCN(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        layers, c_in = [], 1
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(c_in, ch, 7, padding=3 * d, dilation=d), nn.ReLU()]
            c_in = ch
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(ch, 1, 1)

    def forward(self, z):
        return self.head(self.body(z)).squeeze(1)


def train(seqs, seed, steps=600, crop=400, bs=32):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = TCN(); opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        Z, Y = [], []
        for _ in range(bs):
            z, y = seqs[rng.integers(len(seqs))]
            n = min(len(z), len(y))
            a = rng.integers(0, max(n - crop, 1))
            zz, yy = z[a:a + crop], y[a:a + crop]
            if len(zz) < crop:
                zz = np.pad(zz, (0, crop - len(zz))); yy = np.pad(yy, (0, crop - len(yy)))
            Z.append(zz); Y.append(yy)
        Z = torch.tensor(np.array(Z), dtype=torch.float32).unsqueeze(1)
        Y = torch.tensor(np.array(Y), dtype=torch.float32)
        opt.zero_grad(); loss = lossf(model(Z), Y); loss.backward(); opt.step()
    return model


def predict(model, z):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(z, dtype=torch.float32)[None, None])).numpy()[0]


# --------------------------------------------------------------- experiment
def main():
    ref = build_reference()
    par = calibrated_params(ref)
    rows = []
    for dev in DEVICES_TEST:
        train_codes = [c for c, r in ref.items() if r["device"] != dev]
        test_codes = [c for c, r in ref.items() if r["device"] == dev and r["pfile"]]
        real = {}
        for c in test_codes:
            t, e = load_prototype(dev, ref[c]["pfile"])
            real[c] = normalise(to_frames(t, e))
        simtest = {c: (sim_frames(ref[c]["x"], HW[dev], par[dev], 99), ref[c]["y"]) for c in test_codes}
        # B0: threshold detector
        for c in test_codes:
            n, _ = postprocess(real[c], thr=0.25)
            zs, ys = simtest[c]; _, m = postprocess(zs, thr=0.25)
            m = m[:len(ys)]; ys = ys[:len(m)]
            rows.append(dict(cond="B0", device=dev, subject=c, seed=-1, n_det=n,
                             count_err=abs(n - N_EXPECTED), sim_f1=f1(m, ys)))
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            base = [(ref[c]["z"], ref[c]["y"]) for c in train_codes]
            sims = [(sim_frames(ref[c]["x"], HW[d], par[d], seed * 100 + k), ref[c]["y"])
                    for c in train_codes for k, d in enumerate(HW) if d != dev]
            rand = [(random_frontend(ref[c]["x"], rng), ref[c]["y"])
                    for c in train_codes for _ in range(6)]
            for cond, seqs in [("B1", base), ("B2", base + sims), ("B3", base + sims + rand)]:
                model = train(seqs, seed)
                for c in test_codes:
                    n, _ = postprocess(predict(model, real[c]))
                    zs, ys = simtest[c]; _, m = postprocess(predict(model, zs))
                    m = m[:len(ys)]; ys = ys[:len(m)]
                    rows.append(dict(cond=cond, device=dev, subject=c, seed=seed, n_det=n,
                                     count_err=abs(n - N_EXPECTED), sim_f1=f1(m, ys)))
            print(f"{dev} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table_detection.csv", index=False)
    # per device: mean over subjects, then mean +- sd over seeds
    per = df.groupby(["cond", "device", "seed"])[["count_err", "sim_f1"]].mean().reset_index()
    summ = per.groupby(["cond", "device"]).agg(count_err=("count_err", "mean"),
                                               count_err_sd=("count_err", "std"),
                                               sim_f1=("sim_f1", "mean"),
                                               sim_f1_sd=("sim_f1", "std")).reset_index()
    allm = per.groupby(["cond", "seed"])[["count_err", "sim_f1"]].mean().groupby("cond").agg(["mean", "std"])
    summ.round(3).to_csv(OUT / "table_detection_summary.csv", index=False)
    allm.round(3).to_csv(OUT / "table_detection_overall.csv")
    print(summ.round(2).to_string()); print(allm.round(3))
    # exact-count rate
    print((df.assign(exact=df.count_err == 0).groupby("cond").exact.mean()).round(3))


if __name__ == "__main__":
    main()
