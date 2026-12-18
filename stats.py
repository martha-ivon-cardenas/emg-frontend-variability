"""Subject-level uncertainty for the main results.
Bootstrap 95% CIs resample subjects (the independent unit); paired tests are
exact sign-flip permutation tests on per-subject differences (seeds and the two
most severe levels averaged within subject first).  Output: results/table_stats.csv"""
import itertools
import numpy as np, pandas as pd
R = "results/"; rng = np.random.default_rng(0); NB = 10000

def boot(d):
    d = np.asarray(d, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)]
    return d.mean(), *np.percentile(m, [2.5, 97.5])

def signflip(d):
    d = np.asarray(d, float); d = d[d != 0] if np.all(d == 0) else d
    obs = abs(d.mean()); n = len(d)
    if n <= 16:
        s = np.array(list(itertools.product([-1, 1], repeat=n)))
    else:
        s = rng.choice([-1, 1], (100000, n))
    return float(np.mean(np.abs((s * d).mean(1)) >= obs - 1e-12))

rows = []
def add(name, d, unit):
    m, lo, hi = boot(d); rows.append(dict(result=name, n=len(d), unit=unit, mean=m, ci_lo=lo, ci_hi=hi, p=signflip(d)))

# 1. paired contrast loss (BIOPAC - prototype), 9 subjects
p = pd.read_csv(R + "table_paired.csv")
add("contrast loss, all prototypes (dB)", p.loss_db, "subject")

# 2. simulator vs naive proxy, LOSO cases with a calibrated simulator
s = pd.read_csv(R + "table_simulator.csv").dropna(subset=["error_db"])
for dev, g in [("BalanceCh.+MyoTurtle", s[s.device.isin(["BalanceChampion", "MyoTurtle"])]),
               ("MyoLink", s[s.device == "MyoLink"]), ("Squishup", s[s.device == "Squishup"])]:
    add(f"|sim err| - |naive err|, {dev} (dB)", g.error_db.abs() - g.naive_error_db.abs(), "subject")

# 3. stress test: model - threshold, two most severe levels
st = pd.read_csv(R + "table_models_stress.csv")
for sw in ["compression", "noise"]:
    g = st[st.sweep == sw]; g = g[g.level >= g.level.max() - 1]
    per = g.groupby(["model", "subject"])[["count_err", "f1"]].mean()
    for m in ["LogReg", "kNN", "SVM-RBF", "RandomForest", "GradBoost", "MLP", "CNN"]:
        for met in ["count_err", "f1"]:
            add(f"{sw}: {m} - Threshold, {met}", per.loc[m][met] - per.loc["Threshold"][met], "subject")

# 4. real prototypes: model - threshold, count error
r = pd.read_csv(R + "table_models_real.csv")
per = r.groupby(["model", "subject"]).count_err.mean()
for m in ["LogReg", "kNN", "SVM-RBF", "RandomForest", "GradBoost", "MLP", "CNN"]:
    add(f"real: {m} - Threshold, count_err", per.loc[m] - per.loc["Threshold"], "recording")

t = pd.DataFrame(rows); t.to_csv(R + "table_stats.csv", index=False, float_format="%.3f")
pd.set_option("display.width", 200); print(t.round(3).to_string(index=False))
