"""Effective dimension (participation ratio) of the 18 detector features.
PR = (sum l)^2 / sum l^2 on the feature correlation matrix (1 = one direction, 18 = isotropic).
Groups: reference (15 good BIOPAC), randomised front-ends (x6 each), real prototypes (9).
Uses exactly compare_models.features(). CI: bootstrap over recordings."""
import numpy as np
from compare_models import features
from emgsim import load_prototype
from experiments import DEVICES_TEST, build_reference, normalise, random_frontend, to_frames

def pr(X):
    X = X - X.mean(0); sd = X.std(0); X = X[:, sd > 1e-12] / sd[sd > 1e-12]
    l = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None)[::-1]
    return l.sum() ** 2 / (l ** 2).sum(), l

def report(name, zs, rng, nb=1000):
    F = [features(z) for z in zs]
    p, l = pr(np.vstack(F))
    b = [pr(np.vstack([F[i] for i in rng.integers(0, len(F), len(F))]))[0] for _ in range(nb)]
    per = [pr(f)[0] for f in F]
    v90 = int(np.searchsorted(np.cumsum(l) / l.sum(), .9) + 1)
    print(f"{name:12s} n={len(F):3d}  PR={p:.2f} [{np.percentile(b,2.5):.2f}-{np.percentile(b,97.5):.2f}]"
          f"  per-rec {np.mean(per):.2f}±{np.std(per):.2f}  90%var={v90}  top3={np.round(l[:3]/l.sum(),2)}")

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ref = build_reference()
    report("reference", [r["z"] for r in ref.values()], rng)
    report("randomised", [random_frontend(r["x"], rng) for r in ref.values() for _ in range(6)], rng)
    real = []
    for c, r in ref.items():
        if r["device"] in DEVICES_TEST and r["pfile"]:
            t, e = load_prototype(r["device"], r["pfile"]); real.append(normalise(to_frames(t, e)))
    report("real", real, rng)
