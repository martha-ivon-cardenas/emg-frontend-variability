"""Reproduce every table and figure of the paper.

Usage:  python run_all.py
Output: results/table_reference.csv, results/table_paired.csv,
        results/table_simulator.csv, results/fig_taxonomy.pdf/.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from emgsim import (FS_REF, HW, SUBJECTS, contractions, contrast_db, fit_parameter,
                    load_biopac, load_prototype, reference_envelope)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def table_reference():
    """Quality of the 17 BIOPAC reference recordings."""
    rows = []
    for code, dev, bfile, _, good in SUBJECTS:
        e = reference_envelope(load_biopac(dev, bfile))
        seg = contractions(e, FS_REF)
        rows.append(dict(subject=code, device=dev, duration_s=len(e) / FS_REF,
                         n_contractions=len(seg),
                         mean_contraction_s=np.mean([b - a for a, b in seg]) if seg else np.nan,
                         contrast_db=contrast_db(e), good_quality=good))
    return pd.DataFrame(rows)


def table_paired():
    """Contrast of reference vs prototype for devices with numeric output."""
    rows = []
    for code, dev, bfile, pfile, good in SUBJECTS:
        if pfile is None or not good:
            continue
        cb = contrast_db(reference_envelope(load_biopac(dev, bfile)))
        cp = contrast_db(load_prototype(dev, pfile)[1])
        rows.append(dict(subject=code, device=dev, biopac_db=cb, prototype_db=cp, loss_db=cb - cp))
    return pd.DataFrame(rows)


def table_simulator(paired):
    """Leave-one-subject-out validation of the one-parameter simulator."""
    rows = []
    for dev, grp in paired.groupby("device", sort=False):
        subj = list(grp.itertuples())
        fits = {}
        for s in subj:
            bfile = next(b for c, d, b, _, _ in SUBJECTS if c == s.subject)
            x = load_biopac(dev, bfile)
            p, pred = fit_parameter(x, HW[dev], s.prototype_db)
            fits[s.subject] = (p, pred, s)
        for s in subj:
            others = [k for k in fits if k != s.subject]
            if not others:
                rows.append(dict(device=dev, test_subject=s.subject, calib_subject="-",
                                 parameter_mV=fits[s.subject][0], real_db=s.prototype_db,
                                 sim_db=np.nan, error_db=np.nan, naive_error_db=s.biopac_db - s.prototype_db))
                continue
            p = fits[others[0]][0]
            sim = fits[s.subject][1](p)
            rows.append(dict(device=dev, test_subject=s.subject, calib_subject=others[0],
                             parameter_mV=p, real_db=s.prototype_db, sim_db=sim,
                             error_db=sim - s.prototype_db,
                             naive_error_db=s.biopac_db - s.prototype_db))
    return pd.DataFrame(rows)


def fig_taxonomy(paired):
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": .5})
    cases = [("S4", "(a) MyoLink: close agreement", None),
             ("S2", "(b) BalanceChampion: noise floor", None),
             ("S7", "(c) MyoTurtle: DC offset", 55),
             ("S8", "(d) Squishup: contrast ceiling", None)]
    lut = {c: (d, b, p) for c, d, b, p, _ in SUBJECTS}
    fig = plt.figure(figsize=(7.16, 3.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, .9], wspace=.62, hspace=.55)
    for k, (code, title, xmax) in enumerate(cases):
        dev, bfile, pfile = lut[code]
        ax = fig.add_subplot(gs[k // 2, k % 2])
        eb = reference_envelope(load_biopac(dev, bfile))
        tb = np.arange(len(eb)) / FS_REF
        tp, ep = load_prototype(dev, pfile)
        ax.plot(tb, eb / np.percentile(eb, 20), color="#1f4e79", lw=.6, label="BIOPAC")
        ax.plot(tp, ep / np.percentile(ep, 20), color="#c0504d", lw=.6, label="Prototype")
        ax.set_yscale("log"); ax.set_ylim(.5, 150)
        ax.set_xlim(0, xmax or min(tb[-1], tp[-1]))
        ax.set_title(title, fontsize=7, loc="left")
        if k % 2 == 0:
            ax.set_ylabel("Envelope / rest")
        if k // 2 == 1:
            ax.set_xlabel("Time (s)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = fig.add_subplot(gs[:, 2])
    ba = pd.read_csv(OUT / "table_bland_altman.csv")
    cols = {"BalanceChampion": "#1f4e79", "MyoLink": "#4f9d69", "MyoTurtle": "#e8a33d", "Squishup": "#c0504d"}
    for dev, g in ba.groupby("device"):
        ax.scatter(g["mean"], g["diff"], s=9, color=cols[dev], label={"BalanceChampion": "BalanceCh."}.get(dev, dev),
                   edgecolor="none", alpha=.9)
    b, sd = ba["diff"].mean(), ba["diff"].std(ddof=1)
    for v, ls in [(b, "-"), (b + 1.96 * sd, "--"), (b - 1.96 * sd, "--")]:
        ax.axhline(v, color="#555555", lw=.6, ls=ls)
    for v, t in [(b + 1.96 * sd, "+1.96 SD"), (b, "bias"), (b - 1.96 * sd, "$-$1.96 SD")]:
        ax.text(1.355, v, t, fontsize=5.5, va="center", ha="left", color="#555555", clip_on=False)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlim(0.5, 1.35)
    ax.set_xlabel("Mean relative intensity")
    ax.set_ylabel("Prototype $-$ BIOPAC")
    ax.set_title("(e) Contraction-level agreement", fontsize=7, loc="left")
    ax.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, handletextpad=.2, columnspacing=.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(.36, 1.04))
    fig.savefig(OUT / "fig_taxonomy.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_taxonomy.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ref = table_reference();   ref.round(2).to_csv(OUT / "table_reference.csv", index=False)
    paired = table_paired();   paired.round(2).to_csv(OUT / "table_paired.csv", index=False)
    simv = table_simulator(paired); simv.round(4).to_csv(OUT / "table_simulator.csv", index=False)
    import bland_altman  # writes results/table_bland_altman.csv
    fig_taxonomy(paired)
    pd.set_option("display.width", 140)
    print(ref.round(1), "\n"); print(paired.round(1), "\n"); print(simv.round(3))
