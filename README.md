# EMG front-end variability: paired dataset and physics-informed simulator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25372675.svg)](https://doi.org/10.5281/zenodo.25372675)

Code and data for the paper

> A.-L. Vera-Tizatl and M.-I. Cardenas, "Physics-Informed Simulation of EMG
> Front-End Variability for Robust Neural Contraction Detection," submitted to
> IJCNN 2027.

The dataset contains surface-EMG recordings of 17 healthy volunteers acquired
with a commercial reference system (BIOPAC) and, for the same subject and
muscle, with one of seven independently designed low-cost EMG prototypes.

## Dataset

```
data/
  metadata.csv        subject, device, muscle, sampling rate, quality flag
  devices.csv         hardware specification of each prototype (filter order,
                      band, notch, ADC bits, output type)
  S1/ ... S17/
    reference_biopac.csv   time_s, ch1_mV[, ch2_mV]   (1 kHz, BIOPAC)
    prototype.csv          time and signal of the prototype (when available)
```

| Device | Muscle | Subjects | Prototype signal (`prototype.csv`) |
|---|---|---|---|
| ASTRA | cervical (2 ch.) | S1, S10 | raw, `a0_V`, `a1_V` (1 kHz) |
| BalanceChampion | quadriceps | S2, S3 | raw, `emg_uV` (2 kHz), `cue` |
| MyoLink | quadriceps | S4, S5 | on-board RMS, `rms_uV` (5 Hz) |
| MyoTurtle | forearm | S6, S7 | on-board envelope, `envelope_au` (~16 Hz) |
| Squishup | forearm | S8, S9, S11 | on-board envelope, `envelope_mV` (~10 Hz) |
| CyberQuack | hamstrings | S12–S14 | report only (no signal) |
| Torre Bluey | forearm | S15–S17 | report only (no signal) |

Protocol: five isometric contractions of 5 s separated by 5 s of rest. The
BIOPAC recording was acquired first and the prototype recording after 10 min
of rest, so the two recordings are **not simultaneous**. S10 and S11 have
poor-quality reference recordings (`reference_quality = poor`).

Anonymisation: subjects are identified only by codes S1–S17; names, dates,
absolute timestamps and free-text header fields of the original files were
removed. All participants gave informed consent.

## Code

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

| Script | Output | Time |
|---|---|---|
| `run_all.py` | reference quality, paired contrast, simulator validation, Fig. taxonomy | ~10 s |
| `experiments.py` | CNN sim-to-real, leave-one-device-out | ~7 min |
| `stress_test.py` | stress test, Fig. stress | ~3 min |
| `compare_models.py` | threshold vs 6 classical learners vs CNN (5 seeds) | ~45 min |
| `stats.py` | subject-level bootstrap CIs and permutation tests | ~1 min |
| `effective_dimension.py` | participation ratio of the 18 features | ~35 s |
| `augment_baseline.py` | physics-informed vs generic augmentation | ~25 min |
| `ablation.py` | ablation of the simulator stages | ~50 min |
| `fig_overview.py`, `fig_nn.py` | Figs. 1–2 | seconds |

`stats.py` reads the tables written by `run_all.py` and `compare_models.py`.
All results are written to `results/` and use fixed seeds (deterministic on CPU).

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`data/LICENSE`). Please cite the paper
and the dataset DOI ([10.5281/zenodo.25372675](https://doi.org/10.5281/zenodo.25372675)) when using them.
