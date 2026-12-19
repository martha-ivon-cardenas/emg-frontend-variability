"""Contraction-level Bland-Altman agreement, BIOPAC vs prototype.
Recordings are not simultaneous, so agreement is assessed per contraction:
for each recording, the mean envelope of each detected contraction (rest
baseline P20 removed) is divided by the mean over that recording's
contractions (relative intensity, unit-free). Contractions are paired by
order (1st with 1st, ...). Output: results/table_bland_altman.csv"""
import numpy as np, pandas as pd
from emgsim import FS_REF, SUBJECTS, contractions, load_biopac, load_prototype, reference_envelope
from run_all import OUT

def rel_intensity(t, e, fs):
    base = np.percentile(e, 20)
    seg = contractions(e, fs)
    a = np.array([e[(t >= s) & (t < f)].mean() - base for s, f in seg])
    return a / a.mean(), len(seg)

rows = []
for code, dev, bfile, pfile, good in SUBJECTS:
    if pfile is None or not good:
        continue
    er = reference_envelope(load_biopac(dev, bfile)); tr = np.arange(len(er)) / FS_REF
    ar, nr = rel_intensity(tr, er, FS_REF)
    tp, ep = load_prototype(dev, pfile); fsp = (len(tp) - 1) / (tp[-1] - tp[0])
    ap, n_p = rel_intensity(tp, ep, fsp)
    print(code, dev, "contractions ref/proto:", nr, n_p)
    if nr != 5 or n_p != 5:          # pairing by order requires the same 5 contractions
        continue
    for i in range(5):
        rows.append(dict(subject=code, device=dev, rep=i + 1, ref=ar[i], proto=ap[i]))
d = pd.DataFrame(rows); d["mean"] = (d.ref + d.proto) / 2; d["diff"] = d.proto - d.ref
d.to_csv(OUT / "table_bland_altman.csv", index=False)
b, s = d["diff"].mean(), d["diff"].std(ddof=1)
print(f"n={len(d)} bias={b:.3f} LoA=[{b-1.96*s:.3f}, {b+1.96*s:.3f}]")
print(d.groupby("device")["diff"].agg(["count", "mean", "std"]).round(3))
