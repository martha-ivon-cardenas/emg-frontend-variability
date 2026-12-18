"""Stress test: detection under progressively degraded front-ends.

The validated simulator degrades the 15 good BIOPAC recordings with increasing
input-referred noise, DC offset (envelope devices) and output compression.
Subject-disjoint 3-fold CV; B0 threshold vs B1 (CNN, reference only) vs
B3 (CNN, reference + front-end randomisation). Metric: frame F1 against the
reference labels, as a function of the resulting activation contrast.

Usage:  python stress_test.py
Output: results/table_stress.csv, results/fig_stress.pdf/.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emgsim import FS_REF, contrast_db, simulate
from experiments import (OUT, N_EXPECTED, build_reference, f1, normalise, postprocess,
                         predict, random_frontend, to_frames, train)

GEN = dict(order=8, lo=20, hi=450, notch=False, bits=12, out="raw")
SWEEPS = {
    "noise":       [dict(sigma=s) for s in (0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15)],
    "offset":      [dict(sigma=0.002, offset=o, out="env_off") for o in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15)],
    "compression": [dict(sigma=0.005, comp=c) for c in (2.0, 1.0, 0.5, 0.25, 0.12, 0.06)],
}
SEEDS = [0, 1, 2]


def degrade(x, p, seed):
    hw = dict(GEN, out=p.get("out", "raw"))
    e = simulate(x, hw, sigma=p.get("sigma", 0), offset=p.get("offset", 0), seed=seed)
    if "comp" in p:
        c = np.percentile(e, 90) * p["comp"]
        e = c * np.tanh(e / c)
    return contrast_db(e), normalise(to_frames(np.arange(len(e)) / FS_REF, e))


def main():
    ref = build_reference()
    codes = sorted(ref, key=lambda c: int(c[1:]))
    folds = [codes[i::3] for i in range(3)]
    rows = []
    for fi, test in enumerate(folds):
        trn = [c for c in codes if c not in test]
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            base = [(ref[c]["z"], ref[c]["y"]) for c in trn]
            rand = [(random_frontend(ref[c]["x"], rng), ref[c]["y"]) for c in trn for _ in range(6)]
            models = {"B1": train(base, seed), "B3": train(base + rand, seed)}
            for sweep, levels in SWEEPS.items():
                for li, p in enumerate(levels):
                    for c in test:
                        cdb, z = degrade(ref[c]["x"], p, seed=1000 + li)
                        y = ref[c]["y"]
                        for cond in ("B0", "B1", "B3"):
                            if cond == "B0" and seed != SEEDS[0]:
                                continue
                            prob = z if cond == "B0" else predict(models[cond], z)
                            n, m = postprocess(prob, thr=0.25 if cond == "B0" else 0.5)
                            k = min(len(m), len(y))
                            rows.append(dict(sweep=sweep, level=li, cond=cond, fold=fi, seed=seed,
                                             subject=c, contrast_db=cdb, f1=f1(m[:k], y[:k]),
                                             count_err=abs(n - N_EXPECTED)))
            print(f"fold {fi} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table_stress.csv", index=False)
    g = df.groupby(["sweep", "level", "cond"]).agg(contrast_db=("contrast_db", "mean"),
                                                   f1=("f1", "mean"), count_err=("count_err", "mean")).reset_index()
    print(g.round(2).to_string())
    plot(g)


def plot(g):
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": .5})
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
    sty = {"B0": ("#7f7f7f", "Threshold (B0)", "--"), "B1": ("#1f4e79", "CNN, reference only (B1)", "-"),
           "B3": ("#c0504d", "CNN, randomised front-ends (B3)", "-")}
    titles = {"noise": "(a) Input noise", "offset": "(b) DC offset", "compression": "(c) Output compression"}
    for ax, sw in zip(axs, SWEEPS):
        for cond, (col, lab, ls) in sty.items():
            d = g[(g.sweep == sw) & (g.cond == cond)].sort_values("contrast_db")
            ax.plot(d.contrast_db, d.f1, ls, color=col, marker="o", ms=2.5, lw=1, label=lab)
        ax.set_title(titles[sw], loc="left", fontsize=7); ax.set_xlabel("Activation contrast (dB)")
        ax.invert_xaxis()
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Frame F1")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.08))
    fig.savefig(OUT / "fig_stress.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_stress.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
