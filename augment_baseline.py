"""Physics-informed vs generic augmentation (same models, same protocol as compare_models.py).

Training sets (per fold):
  RefOnly  : reference envelopes only
  Generic  : reference + 6 generic time-series augmentations per recording
             (additive Gaussian noise, amplitude scaling, magnitude warping; Um et al. 2017)
  Physics  : reference + 6 randomised physics-informed front-ends (paper method)
Evaluation: leave-one-device-out on real prototypes and the 3-fold stress test
(noise, compression).  Output: results/table_augment*.csv"""
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from emgsim import load_prototype
from experiments import (DEVICES_TEST, N_EXPECTED, OUT, build_reference, f1, normalise,
                         random_frontend, to_frames, train)
from compare_models import models, stack, run_detector
from stress_test import SWEEPS, degrade

LEARNERS = ["LogReg", "GradBoost", "MLP"]
SEEDS = [0, 1, 2, 3, 4]


def generic_aug(z, rng):
    n = len(z)
    knots = np.linspace(0, n - 1, 6)                       # magnitude warping
    warp = CubicSpline(knots, rng.normal(1, .2, 6))(np.arange(n))
    zz = z * rng.uniform(.5, 2) * warp
    zz = zz + 10 ** rng.uniform(-2, -0.3) * rng.standard_normal(n)
    return normalise(zz)


def trainset(cond, ref, trn, rng):
    seqs = [(ref[c]["z"], ref[c]["y"]) for c in trn]
    if cond == "Generic":
        seqs += [(generic_aug(ref[c]["z"], rng), ref[c]["y"]) for c in trn for _ in range(6)]
    if cond == "Physics":
        seqs += [(random_frontend(ref[c]["x"], rng), ref[c]["y"]) for c in trn for _ in range(6)]
    return seqs


def fit_all(seqs, seed, rng):
    X, y = stack(seqs, rng)
    ms = models(seed)
    fitted = {k: ms[k].fit(X, y) for k in LEARNERS}
    fitted["CNN"] = train(seqs, seed)
    return fitted


def run_seed(ref, seed):
    rng = np.random.default_rng(seed); real, stress = [], []
    for cond in ("RefOnly", "Generic", "Physics"):
        for dev in DEVICES_TEST:
            trn = [c for c, r in ref.items() if r["device"] != dev]
            fitted = fit_all(trainset(cond, ref, trn, rng), seed, rng)
            for c in [c for c, r in ref.items() if r["device"] == dev and r["pfile"]]:
                t, e = load_prototype(dev, ref[c]["pfile"]); z = normalise(to_frames(t, e))
                for name, m in fitted.items():
                    n, _ = run_detector(name, m, z)
                    real.append(dict(seed=seed, aug=cond, model=name, subject=c, count_err=abs(n - N_EXPECTED)))
        codes = sorted(ref, key=lambda c: int(c[1:])); folds = [codes[i::3] for i in range(3)]
        for fi, tst in enumerate(folds):
            fitted = fit_all(trainset(cond, ref, [c for c in codes if c not in tst], rng), seed, rng)
            for sweep in ("noise", "compression"):
                L = len(SWEEPS[sweep])
                for li in (L - 2, L - 1):                    # two most severe levels
                    for c in tst:
                        _, z = degrade(ref[c]["x"], SWEEPS[sweep][li], seed=1000 + li); yy = ref[c]["y"]
                        for name, m in fitted.items():
                            n, mask = run_detector(name, m, z); k = min(len(mask), len(yy))
                            stress.append(dict(seed=seed, aug=cond, model=name, sweep=sweep, level=li,
                                               subject=c, f1=f1(mask[:k], yy[:k]), count_err=abs(n - N_EXPECTED)))
        print(seed, cond, "done", flush=True)
    return pd.DataFrame(real), pd.DataFrame(stress)


if __name__ == "__main__":
    ref = build_reference(); R, S = [], []
    for s in SEEDS:
        r, st = run_seed(ref, s); R.append(r); S.append(st)
    R, S = pd.concat(R), pd.concat(S)
    R.to_csv(OUT / "table_augment_real.csv", index=False); S.to_csv(OUT / "table_augment_stress.csv", index=False)
    summ = pd.concat([R.groupby(["model", "aug"]).count_err.mean().rename("real_CE"),
                      S.groupby(["model", "aug", "sweep"])[["f1", "count_err"]].mean().unstack()], axis=1)
    summ.round(3).to_csv(OUT / "table_augment_summary.csv"); print(summ.round(2).to_string())
