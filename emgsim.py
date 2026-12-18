"""Shared functions: data loading, envelopes, metrics and front-end simulator.

IJCNN 2027 - Heterogeneous low-cost EMG prototypes (Tec de Monterrey x IDEAI-UPC).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

DATA = Path(__file__).resolve().parent / "data"
FS_REF = 1000          # BIOPAC sampling rate (Hz)
ENV_WIN = 0.25         # envelope window (s)
SEED = 0               # global seed for the simulator noise

# ---------------------------------------------------------------------------
# Study design. Subject codes S1..S17 anonymise the volunteers.
# good=False: reference recording of poor quality (excluded from simulation).
# real=None : the prototype only provides a PDF report.
# ---------------------------------------------------------------------------
SUBJECTS = [
    # code, device, has prototype file, good reference quality
    ("S1", "ASTRA", True, True), ("S10", "ASTRA", True, False),
    ("S2", "BalanceChampion", True, True), ("S3", "BalanceChampion", True, True),
    ("S4", "MyoLink", True, True), ("S5", "MyoLink", True, True),
    ("S6", "MyoTurtle", True, True), ("S7", "MyoTurtle", True, True),
    ("S8", "Squishup", True, True), ("S9", "Squishup", True, True), ("S11", "Squishup", True, False),
    ("S12", "CyberQuack", False, True), ("S13", "CyberQuack", False, True), ("S14", "CyberQuack", False, True),
    ("S15", "TorreBluey", False, True), ("S16", "TorreBluey", False, True), ("S17", "TorreBluey", False, True),
]
# backward-compatible tuple form used by the scripts: (code, device, bfile, pfile, good)
SUBJECTS = [(c, d, c, c if p else None, g) for c, d, p, g in SUBJECTS]

# Hardware as documented by the student teams (Table I). bits: ADC resolution
# (12 assumed where not reported). out: raw signal, envelope, or envelope with
# an uncorrected DC offset.
HW = {
    "ASTRA":           dict(order=12, lo=40, hi=453, notch=False, bits=14, out="raw"),
    "BalanceChampion": dict(order=4,  lo=20, hi=476, notch=True,  bits=12, out="raw"),
    "CyberQuack":      dict(order=8,  lo=20, hi=450, notch=True,  bits=12, out="raw"),
    "MyoLink":         dict(order=8,  lo=26, hi=433, notch=False, bits=10, out="env"),
    "MyoTurtle":       dict(order=8,  lo=20, hi=397, notch=True,  bits=12, out="env_off"),
    "Squishup":        dict(order=8,  lo=20, hi=450, notch=False, bits=10, out="env_off"),
    "TorreBluey":      dict(order=10, lo=20, hi=500, notch=True,  bits=12, out="raw"),
}


# --------------------------------------------------------------------------- I/O
def load_biopac(device, code, channel=0):
    """BIOPAC channel in mV, mean removed (data/<code>/reference_biopac.csv, 1 kHz)."""
    x = pd.read_csv(DATA / code / "reference_biopac.csv")[f"ch{channel + 1}_mV"].values.astype(float)
    return x - x.mean()


def load_prototype(device, code):
    """Return (time_s, envelope) of the prototype in its own units (data/<code>/prototype.csv)."""
    m = pd.read_csv(DATA / code / "prototype.csv")
    if device == "ASTRA":
        x = m["a0_V"].values
        e = envelope(bandpass(x - x.mean(), 1000, 4, 20, 450), 1000)
        return np.arange(len(e)) / 1000, e
    if device == "BalanceChampion":
        x = m["emg_uV"].values.astype(float)
        e = envelope(bandpass(x - x.mean(), 2000, 4, 20, 450), 2000)
        return np.arange(len(e)) / 2000, e
    if device == "MyoLink":
        return m["time_s"].values, m["rms_uV"].values
    if device == "MyoTurtle":
        return m["time_s"].values, m["envelope_au"].values
    if device == "Squishup":
        return m["time_s"].values, m["envelope_mV"].values
    raise ValueError(device)


# ------------------------------------------------------------------ processing
def bandpass(x, fs, order, lo, hi):
    """Zero-phase Butterworth band-pass (effective order = 2 * order)."""
    sos = butter(order, [lo, min(hi, 0.49 * fs)], "band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def envelope(x, fs, win=ENV_WIN):
    n = int(win * fs)
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, "same"))


def reference_envelope(x):
    return envelope(bandpass(x, FS_REF, 4, 20, 450), FS_REF)


def contrast_db(e):
    """Activation contrast: 20 log10(P95 / P20) of the envelope."""
    return 20 * np.log10(np.percentile(e, 95) / np.percentile(e, 20))


def contractions(e, fs, min_dur=0.3, merge_gap=1.0):
    """Threshold segmentation; returns list of (start_s, end_s)."""
    base = np.percentile(e, 20)
    on = e > base + 0.25 * (np.percentile(e, 98) - base)
    d = np.diff(np.r_[0, on.astype(int), 0])
    seg = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if seg and (a - seg[-1][1]) / fs < merge_gap:
            seg[-1] = (seg[-1][0], b)
        else:
            seg.append((a, b))
    return [(a / fs, b / fs) for a, b in seg if (b - a) / fs >= min_dur]


# -------------------------------------------------------------------- simulator
def simulate(x, hw, sigma=0.0, offset=0.0, seed=SEED):
    """Map a BIOPAC recording (mV) onto a low-cost front-end.

    y = E( Q_b( N( H(x + n) ) ) ) + o
    sigma: input-referred white noise (mV); offset: DC offset of the envelope (mV).
    """
    rng = np.random.default_rng(seed)
    y = x + rng.normal(0.0, sigma, len(x))
    # sosfiltfilt doubles the order, so half the documented order is used
    y = bandpass(y, FS_REF, max(hw["order"] // 2, 1), hw["lo"], hw["hi"])
    if hw["notch"]:
        b, a = iirnotch(60, 30, FS_REF)
        y = filtfilt(b, a, y)
    q = 2 * np.percentile(np.abs(y), 99.9) / 2 ** hw["bits"]
    y = np.round(y / q) * q
    e = envelope(y, FS_REF)
    return e + offset if hw["out"] == "env_off" else e


def fit_parameter(x, hw, target_db, grid=np.logspace(-4, 0.5, 60)):
    """One-parameter grid search so that the simulated contrast matches target."""
    def pred(p):
        if hw["out"] == "env_off":
            return contrast_db(simulate(x, hw, sigma=0.002, offset=p))
        return contrast_db(simulate(x, hw, sigma=p))
    best = min(grid, key=lambda p: abs(pred(p) - target_db))
    return best, pred
