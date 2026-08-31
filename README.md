# Preliminary EEG Analysis — ADHD vs. Control (Female Subgroup)

## Overview

This README documents a preliminary analysis of resting-state EEG data comparing
adult females with ADHD against healthy female controls, using the "EEG Signals
from Adults with ADHD and Healthy Controls" dataset (Mendeley Data,
DOI: 10.17632/6k4g25fhzg.1).

Two files from that dataset were analyzed:

| File | Group | Subjects |
|---|---|---|
| `FC.mat` | Female Control | 13 |
| `FADHD.mat` | Female ADHD | 11 (10 used — subject 7 excluded, see below) |

Only **Condition/Cell 1 — "Eyes-Open Baseline"** was analyzed (channels Cz and F4,
30 seconds, 256 Hz sampling rate). This is one of 11 recorded conditions in the
full dataset; results here should not be generalized to eyes-closed, cognitive
challenge, or auditory conditions without separate analysis.

---

## Data Quality Notes

- No missing values (NaNs) or flatlined channels were found in either file.
- **Subject 7 in `FADHD.mat`** was excluded from analysis. This subject was
  flagged as corrupted in the dataset's own documentation, and independently
  confirmed here: their signal had a notably higher DC offset (mean ≈ 0.78 vs.
  ≈0.0 for other subjects) and unusually low variance (std ≈ 6.6 vs. 10–30 for
  others), consistent with a hardware/recording fault rather than genuine
  neural signal.
- Final analyzed sample: **13 controls vs. 10 ADHD subjects**.

---

## Methods

1. **Filtering**: Each channel's signal was bandpass filtered (1–40 Hz,
   4th-order Butterworth) and notch filtered at 50 Hz to remove line noise.
2. **Power Spectral Density (PSD)**: Computed via Welch's method
   (`nperseg=256`, i.e. 1-second windows) per subject, per channel.
3. **Band power**: Integrated PSD within standard EEG bands:
   - Delta: 1–4 Hz
   - Theta: 4–8 Hz
   - Alpha: 8–13 Hz
   - Beta: 13–30 Hz
4. **Theta/Beta Ratio (TBR)**: Computed as theta power ÷ beta power per
   subject, per channel. TBR is one of the most widely studied candidate EEG
   biomarkers for ADHD, historically associated with cortical under-arousal
   in ADHD populations.
5. **Group comparison**: Welch's two-sample t-test (unequal variance) on TBR
   at channel Cz between groups.

Full analysis code: `eeg_analysis.py` (included alongside this README).

---

## Results

### Summary statistics (mean ± SD, µV²)

| Group | Channel | Delta | Theta | Alpha | Beta | Theta/Beta Ratio |
|---|---|---|---|---|---|---|
| Control | Cz | 49.6 ± 62.6 | 16.3 ± 8.5 | 7.6 ± 4.9 | 24.5 ± 25.4 | 0.83 ± 0.55 |
| Control | F4 | 19.3 ± 12.8 | 13.7 ± 6.9 | 11.1 ± 8.4 | 24.9 ± 21.6 | 0.73 ± 0.65 |
| ADHD | Cz | 121.5 ± 139.6 | 48.9 ± 20.0 | 14.0 ± 8.5 | 20.4 ± 16.4 | 2.35 ± 0.76 |
| ADHD | F4 | 67.8 ± 43.2 | 49.6 ± 22.4 | 22.4 ± 15.5 | 13.8 ± 8.1 | 3.99 ± 2.02 |

### Statistical test (Cz, Theta/Beta Ratio)

- Control mean: **0.83**
- ADHD mean: **2.35**
- Welch's t-test: **t = -5.32, p = 0.0001**

This is a large, statistically significant difference, with the ADHD group
showing roughly **2.8× higher** theta/beta ratio than controls at this
channel and condition.

---

## Figures

### 1. Theta/Beta Ratio by Group (`02_theta_beta_boxplot.png`)

A boxplot with individual subject values overlaid, comparing TBR at Cz
between Control (blue, left) and ADHD (red, right).

**What it shows:**
- Control group range: ~0.1–1.7, median ≈ 0.6
- ADHD group range: ~1.3–3.2, median ≈ 2.7
- Minimal overlap between groups — only one ADHD subject (≈1.3) falls near
  the top of the control distribution; otherwise the two groups are cleanly
  separated.

### 2. Group-Averaged Power Spectral Density (`03_psd_comparison.png`)

Overlaid PSD curves (0–40 Hz) for each group at channel Cz, with theta
(4–8 Hz, green shading) and beta (13–30 Hz, orange shading) bands marked.

**What it shows:**
- The ADHD group's PSD peak near 2 Hz is roughly **double the amplitude**
  of the control group's peak at the same frequency.
- Both curves converge in the beta range (13–30 Hz) — beta power itself is
  similar between groups.
- This indicates the theta/beta ratio difference seen in the boxplot is
  driven primarily by **elevated low-frequency (delta/theta) power in the
  ADHD group**, not by suppressed beta activity.

### 3. Raw Signal Snapshots (`01_raw_signals.png`)

Time-domain traces (Subject 1 from each group, channel Cz, full 30-second
eyes-open baseline) — included for visual quality-control purposes, not for
group inference (n=1 per group).



