"""Comparison of classical (non-deep) learners with the threshold and the CNN.

Each frame is described by multi-scale features of the normalised envelope
(moving averages over 0.25-2 s, local slope, local min/max, distance to the
recording median). Models are trained on reference + randomised front-ends
(the B3 training set) and evaluated
  (1) on real prototypes, leave-one-device-out (count error vs 5), and
  (2) on the simulated stress test (noise and compression), 3-fold by subject.

Usage:  python compare_models.py
Output: results/table_models_real.csv, results/table_models_stress.csv
"""
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from emgsim import HW, load_prototype
from experiments import (DEVICES_TEST, FR, N_EXPECTED, OUT, build_reference, calibrated_params,
                         f1, normalise, postprocess, predict, random_frontend, sim_frames,
                         to_frames, train)
from stress_test import SWEEPS, degrade

SCALES = [int(s * FR) for s in (0.25, 0.5, 1.0, 2.0)]


def features(z):
    f = [z]
    for w in SCALES:
        m = uniform_filter1d(z, w)
        f += [m, maximum_filter1d(z, w), minimum_filter1d(z, w), np.gradient(m)]
    f.append(z - np.median(z))
    return np.stack(f, 1)


def models(seed):
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", max_iter=20000)),
        "RandomForest": RandomForestClassifier(200, min_samples_leaf=5, n_jobs=2, random_state=seed),
        "GradBoost": HistGradientBoostingClassifier(random_state=seed),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((32, 16), max_iter=300, random_state=seed)),
    }


def stack(seqs, rng, max_frames=15000):
    Xs, ys = [], []
    for z, yy in seqs:                      # align features and labels per sequence
        k = min(len(z), len(yy))
        Xs.append(features(z)[:k]); ys.append(yy[:k])
    X, y = np.vstack(Xs), np.concatenate(ys)
    idx = rng.choice(len(y), min(max_frames, len(y)), replace=False)
    return X[idx], y[idx].astype(int)


def proba(m, z):
    X = features(z)
    return m.decision_function(X) > 0 if isinstance(m[-1] if hasattr(m, "__getitem__") else m, SVC) \
        else m.predict_proba(X)[:, 1]


def run_detector(name, m, z):
    if name == "Threshold":
        return postprocess(z, thr=0.25)
    if name == "CNN":
        return postprocess(predict(m, z))
    p = proba(m, z).astype(float)
    return postprocess(p)


SEEDS = [0, 1, 2, 3, 4]


def main():
    ref = build_reference()
    R, S = [], []
    for seed in SEEDS:
        r, s = run_seed(ref, seed)
        R.append(r); S.append(s)
    summarise(pd.concat(R), pd.concat(S))


def run_seed(ref, seed):
    rng = np.random.default_rng(seed)
    # ---------------- (1) real prototypes, leave-one-device-out
    rows = []
    for dev in DEVICES_TEST:
        trn = [c for c, r in ref.items() if r["device"] != dev]
        tst = [c for c, r in ref.items() if r["device"] == dev and r["pfile"]]
        seqs = [(ref[c]["z"], ref[c]["y"]) for c in trn] + \
               [(random_frontend(ref[c]["x"], rng), ref[c]["y"]) for c in trn for _ in range(6)]
        X, y = stack(seqs, rng)
        fitted = {k: v.fit(X, y) for k, v in models(seed).items()}
        fitted["CNN"] = train(seqs, seed)
        fitted["Threshold"] = None
        for c in tst:
            t, e = load_prototype(dev, ref[c]["pfile"])
            z = normalise(to_frames(t, e))
            for name, m in fitted.items():
                n, _ = run_detector(name, m, z)
                rows.append(dict(seed=seed, model=name, device=dev, subject=c, n_det=n, count_err=abs(n - N_EXPECTED)))
        print(seed, dev, "done", flush=True)
    real = pd.DataFrame(rows)
    # ---------------- (2) stress test, 3 folds by subject
    codes = sorted(ref, key=lambda c: int(c[1:]))
    folds = [codes[i::3] for i in range(3)]
    rows = []
    for fi, tst in enumerate(folds):
        trn = [c for c in codes if c not in tst]
        seqs = [(ref[c]["z"], ref[c]["y"]) for c in trn] + \
               [(random_frontend(ref[c]["x"], rng), ref[c]["y"]) for c in trn for _ in range(6)]
        X, y = stack(seqs, rng)
        fitted = {k: v.fit(X, y) for k, v in models(seed).items()}
        fitted["CNN"] = train(seqs, seed)
        fitted["Threshold"] = None
        for sweep in ("noise", "compression"):
            for li, p in enumerate(SWEEPS[sweep]):
                for c in tst:
                    cdb, z = degrade(ref[c]["x"], p, seed=1000 + li)
                    yy = ref[c]["y"]
                    for name, m in fitted.items():
                        n, mask = run_detector(name, m, z)
                        k = min(len(mask), len(yy))
                        rows.append(dict(seed=seed, model=name, sweep=sweep, level=li, fold=fi, subject=c,
                                         contrast_db=cdb, f1=f1(mask[:k], yy[:k]), count_err=abs(n - N_EXPECTED)))
        print(seed, "fold", fi, "done", flush=True)
    return real, pd.DataFrame(rows)


def summarise(real, stress):
    real.to_csv(OUT / "table_models_real.csv", index=False)
    stress.to_csv(OUT / "table_models_stress.csv", index=False)
    order = ["Threshold", "LogReg", "kNN", "SVM-RBF", "RandomForest", "GradBoost", "MLP", "CNN"]
    hard = stress[stress["level"] >= stress.groupby("sweep")["level"].transform("max") - 1]
    per = pd.concat([
        real.groupby(["model", "seed"]).agg(real_ce=("count_err", "mean"),
                                            real_exact=("count_err", lambda v: np.mean(v == 0))),
        hard.groupby(["model", "seed", "sweep"]).f1.mean().unstack().add_prefix("hardF1_"),
        hard.groupby(["model", "seed", "sweep"]).count_err.mean().unstack().add_prefix("hardCE_"),
    ], axis=1)
    summ = per.groupby("model").agg(["mean", "std"]).reindex(order)
    summ.round(3).to_csv(OUT / "table_models_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
