"""Ablation of the physics-informed front-end randomisation.
Each condition removes one stage from experiments.random_frontend (fixed to a
neutral value instead of randomised). Feature learners only (LogReg, GradBoost,
MLP), same protocol as augment_baseline.py. Output: results/table_ablation*.csv"""
import numpy as np, pandas as pd
from emgsim import load_prototype, simulate, FS_REF
from experiments import DEVICES_TEST, N_EXPECTED, OUT, build_reference, f1, normalise, to_frames
from compare_models import models, stack, run_detector
from stress_test import SWEEPS, degrade

LEARNERS = ["LogReg", "GradBoost", "MLP"]; SEEDS = [0, 1, 2, 3, 4]
CONDS = ["Full", "-filter", "-quantisation", "-noise", "-offset", "-smoothing", "-compression"]


def frontend(x, rng, drop):
    hw = dict(order=int(rng.integers(2, 13)), lo=float(rng.uniform(15, 45)),
              hi=float(rng.uniform(300, 500)), notch=bool(rng.random() < .5),
              bits=int(rng.choice([10, 12, 14])), out="env_off" if rng.random() < .4 else "raw")
    if drop == "-filter": hw.update(order=8, lo=20., hi=450., notch=False)
    if drop == "-quantisation": hw.update(bits=16)
    sigma = 0.0 if drop == "-noise" else float(10 ** rng.uniform(-3, -0.7))
    offset = float(10 ** rng.uniform(-3, -0.7)) if hw["out"] == "env_off" and drop != "-offset" else 0.0
    if drop == "-offset": hw["out"] = "raw"
    e = simulate(x, hw, sigma=sigma, offset=offset, seed=int(rng.integers(1e9)))
    w = int(rng.uniform(0.1, 0.5) * FS_REF) if drop != "-smoothing" else int(0.25 * FS_REF)
    e = np.convolve(e, np.ones(w) / w, "same")
    if drop != "-compression" and rng.random() < .3:
        c = np.percentile(e, 90) * rng.uniform(.3, 3); e = c * np.tanh(e / c)
    return normalise(to_frames(np.arange(len(e)) / FS_REF, e))


def fit(ref, trn, cond, seed, rng):
    seqs = [(ref[c]["z"], ref[c]["y"]) for c in trn] + \
           [(frontend(ref[c]["x"], rng, cond), ref[c]["y"]) for c in trn for _ in range(6)]
    X, y = stack(seqs, rng); ms = models(seed)
    return {k: ms[k].fit(X, y) for k in LEARNERS}


def run_seed(ref, seed):
    rng = np.random.default_rng(seed); real, stress = [], []
    codes = sorted(ref, key=lambda c: int(c[1:])); folds = [codes[i::3] for i in range(3)]
    for cond in CONDS:
        for dev in DEVICES_TEST:
            fitted = fit(ref, [c for c, r in ref.items() if r["device"] != dev], cond, seed, rng)
            for c in [c for c, r in ref.items() if r["device"] == dev and r["pfile"]]:
                t, e = load_prototype(dev, ref[c]["pfile"]); z = normalise(to_frames(t, e))
                for name, m in fitted.items():
                    n, _ = run_detector(name, m, z)
                    real.append(dict(seed=seed, cond=cond, model=name, subject=c, count_err=abs(n - N_EXPECTED)))
        for tst in folds:
            fitted = fit(ref, [c for c in codes if c not in tst], cond, seed, rng)
            for sweep in ("noise", "compression"):
                L = len(SWEEPS[sweep])
                for li in (L - 2, L - 1):
                    for c in tst:
                        _, z = degrade(ref[c]["x"], SWEEPS[sweep][li], seed=1000 + li); yy = ref[c]["y"]
                        for name, m in fitted.items():
                            n, mask = run_detector(name, m, z); k = min(len(mask), len(yy))
                            stress.append(dict(seed=seed, cond=cond, model=name, sweep=sweep, subject=c,
                                               f1=f1(mask[:k], yy[:k]), count_err=abs(n - N_EXPECTED)))
        print(seed, cond, flush=True)
    return pd.DataFrame(real), pd.DataFrame(stress)


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    ref = build_reference(); R, S = [], []
    for s in SEEDS:
        r, st = run_seed(ref, s); R.append(r); S.append(st)
    R, S = pd.concat(R), pd.concat(S)
    R.to_csv(OUT / "table_ablation_real.csv", index=False); S.to_csv(OUT / "table_ablation_stress.csv", index=False)
    summ = pd.concat([R.groupby("cond").count_err.mean().rename("real_CE"),
                      S.groupby(["cond", "sweep"]).count_err.mean().unstack().add_prefix("CE_")], axis=1).reindex(CONDS)
    summ.round(3).to_csv(OUT / "table_ablation_summary.csv"); print(summ.round(2).to_string())
