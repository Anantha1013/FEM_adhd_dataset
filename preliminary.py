"""
Preliminary EEG analysis: FC (Female Control) vs FADHD (Female ADHD)
Cell 1 = Eyes-open baseline, channels [Cz, F4], 30s @ 256 Hz
"""
import scipy.io as sio
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ttest_ind

FS = 256

def bandpass_filter(sig, low=1, high=40, fs=FS, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, sig)

def notch_filter(sig, freq=50, fs=FS, q=30):
    b, a = iirnotch(freq/(fs/2), q)
    return filtfilt(b, a, sig)

def preprocess(sig):
    return notch_filter(bandpass_filter(sig))

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}

def band_power(freqs, psd, band):
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return np.trapezoid(psd[idx], freqs[idx])

# ---- Load ----
fc = sio.loadmat('FC.mat')['FC']
fadhd = sio.loadmat('FADHD.mat')['FADHD']

CHANNELS = ['Cz', 'F4']  # cell 1 channel labels per dataset docs

# ---- 1. Raw signal quality plot (subject 1, both groups, channel Cz) ----
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
t = np.arange(7680) / FS
axes[0].plot(t, fc[0, 0][0, :, 0], color='tab:blue', linewidth=0.7)
axes[0].set_title('FC (Control) — Subject 1, Cz, Eyes-Open Baseline')
axes[0].set_ylabel('uV')
axes[1].plot(t, fadhd[0, 0][0, :, 0], color='tab:red', linewidth=0.7)
axes[1].set_title('FADHD — Subject 1, Cz, Eyes-Open Baseline')
axes[1].set_ylabel('uV')
axes[1].set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig('01_raw_signals.png', dpi=130)
plt.close()

# ---- 2. Flag corrupted / outlier subjects by std ----
print("=== Subject-level std check (Cell 1, Channel Cz) ===")
for name, arr in [('FC', fc), ('FADHD', fadhd)]:
    cell = arr[0, 0]
    stds = cell[:, :, 0].std(axis=1)
    print(f"{name}: stds = {np.round(stds, 2)}")

# Known corrupted subject: FADHD subject index 6 (subject #7, 0-indexed)
FADHD_EXCLUDE = [6]

# ---- 3. Compute band power + theta/beta ratio for Cell 1 (eyes-open baseline) across all subjects ----
records = []
for name, arr, exclude in [('Control', fc, []), ('ADHD', fadhd, FADHD_EXCLUDE)]:
    cell = arr[0, 0]  # eyes-open baseline
    n_subj = cell.shape[0]
    for s in range(n_subj):
        if s in exclude:
            continue
        for ch_idx, ch_name in enumerate(CHANNELS):
            sig = cell[s, :, ch_idx]
            clean = preprocess(sig)
            freqs, psd = welch(clean, fs=FS, nperseg=256)
            powers = {b: band_power(freqs, psd, r) for b, r in BANDS.items()}
            tb_ratio = powers['theta'] / powers['beta']
            records.append({
                'group': name, 'subject': s+1, 'channel': ch_name,
                **powers, 'theta_beta_ratio': tb_ratio
            })

df = pd.DataFrame(records)
df.to_csv('band_power_results.csv', index=False)
print("\n=== Band power summary (mean by group & channel) ===")
print(df.groupby(['group', 'channel'])[['delta','theta','alpha','beta','theta_beta_ratio']].mean().round(3))

# ---- 4. Group comparison: theta/beta ratio (Cz channel, most-studied ADHD marker) ----
cz_df = df[df.channel == 'Cz']
ctrl = cz_df[cz_df.group == 'Control']['theta_beta_ratio']
adhd = cz_df[cz_df.group == 'ADHD']['theta_beta_ratio']
t_stat, p_val = ttest_ind(ctrl, adhd, equal_var=False)
print(f"\nTheta/Beta ratio (Cz) — Control: mean={ctrl.mean():.3f}, ADHD: mean={adhd.mean():.3f}")
print(f"Welch t-test: t={t_stat:.3f}, p={p_val:.4f}")

# ---- 5. Boxplot comparison ----
fig, ax = plt.subplots(figsize=(6, 5))
data_to_plot = [ctrl.values, adhd.values]
bp = ax.boxplot(data_to_plot, label=['Control', 'ADHD'], patch_artist=True)
for patch, color in zip(bp['boxes'], ['tab:blue', 'tab:red']):
    patch.set_facecolor(color)
    patch.set_alpha(0.5)
ax.scatter(np.ones(len(ctrl)) + np.random.uniform(-0.05,0.05,len(ctrl)), ctrl, color='tab:blue', zorder=3)
ax.scatter(np.ones(len(adhd))*2 + np.random.uniform(-0.05,0.05,len(adhd)), adhd, color='tab:red', zorder=3)
ax.set_ylabel('Theta/Beta Ratio')
ax.set_title(f'Theta/Beta Ratio (Cz, Eyes-Open) — p={p_val:.3f}')
plt.tight_layout()
plt.savefig('02_theta_beta_boxplot.png', dpi=130)
plt.close()

# ---- 6. PSD overlay plot (group-averaged) ----
fig, ax = plt.subplots(figsize=(8, 5))
for name, arr, exclude, color in [('Control', fc, [], 'tab:blue'), ('ADHD', fadhd, FADHD_EXCLUDE, 'tab:red')]:
    cell = arr[0, 0]
    psds = []
    for s in range(cell.shape[0]):
        if s in exclude:
            continue
        clean = preprocess(cell[s, :, 0])  # Cz
        freqs, psd = welch(clean, fs=FS, nperseg=256)
        psds.append(psd)
    mean_psd = np.mean(psds, axis=0)
    ax.plot(freqs, mean_psd, label=name, color=color)
ax.set_xlim(0, 40)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Power Spectral Density')
ax.set_title('Group-Averaged PSD (Cz, Eyes-Open Baseline)')
ax.legend()
ax.axvspan(4, 8, alpha=0.1, color='green', label='theta')
ax.axvspan(13, 30, alpha=0.1, color='orange', label='beta')
plt.tight_layout()
plt.savefig('03_psd_comparison.png', dpi=130)
plt.close()

print("\nDone. Plots saved to /home/claude/plots/, band power data saved to band_power_results.csv")