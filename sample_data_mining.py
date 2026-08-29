import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, hilbert
from collections import defaultdict

# =============================================================================
# 0. METADATA & CONFIGURATION
# =============================================================================

# Define all 11 cells with their specific channels and durations
CELL_METADATA = {
    0:  {"name": "Cell_01_EyesOpen_Baseline", "channels": ["Cz", "F4"], "duration_s": 30},
    1:  {"name": "Cell_02_EyesClosed",          "channels": ["Cz", "F4"], "duration_s": 20},
    2:  {"name": "Cell_03_EyesOpen",            "channels": ["Cz", "F4"], "duration_s": 20},
    3:  {"name": "Cell_04_CognitiveChallenge",  "channels": ["Cz", "F4"], "duration_s": 45},
    4:  {"name": "Cell_05_PreOmniHarmonic",     "channels": ["Cz", "F4"], "duration_s": 15},
    5:  {"name": "Cell_06_OmniHarmonic",        "channels": ["Cz", "F4"], "duration_s": 30},
    6:  {"name": "Cell_07_EyesOpen_Baseline", "channels": ["O1", "F4"], "duration_s": 30},
    7:  {"name": "Cell_08_EyesClosed",          "channels": ["O1", "F4"], "duration_s": 30},
    8:  {"name": "Cell_09_EyesOpen",            "channels": ["O1", "F4"], "duration_s": 30},
    9:  {"name": "Cell_10_EyesClosed",          "channels": ["F3", "F4"], "duration_s": 45},
    10: {"name": "Cell_11_EyesClosed",          "channels": ["Fz", "F4"], "duration_s": 45},
}

DATASET_FILES = {
    "MADHD": "./ADHD_dataset/MADHD.mat", # Update paths if needed
    "MC":    "./ADHD_dataset/MC.mat"
}

FS = 256  # Sampling rate
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 45)
}

FILTER_ORDER = 4
THRESHOLD_K = 2.0
OUTPUT_DIR = "./FEM_male_result"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1. SIGNAL PROCESSING FUNCTIONS
# =============================================================================

def bandpass_filter(signal, low_hz, high_hz, fs=FS, order=FILTER_ORDER):
    nyquist = fs / 2.0
    b, a = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band")
    return filtfilt(b, a, signal)

def get_envelope(band_signal):
    return np.abs(hilbert(band_signal))

def detect_burst_events(envelope, fs=FS, k=THRESHOLD_K):
    threshold = np.mean(envelope) + k * np.std(envelope)
    above = envelope > threshold
    rising_edges = np.where((above[1:]) & (~above[:-1]))[0] + 1
    return (rising_edges / fs) * 1000.0  # Time in ms

def channel_to_events(raw_signal, channel_name):
    events = []
    for band_name, (lo, hi) in BANDS.items():
        filtered = bandpass_filter(raw_signal, lo, hi)
        envelope = get_envelope(filtered)
        event_times = detect_burst_events(envelope)
        event_type = f"{channel_name}_{band_name}"
        events.extend([(event_type, round(t, 2)) for t in event_times])
    return events

# =============================================================================
# 2. EVENT EXTRACTION PIPELINE (ONE CONSOLIDATED CSV PER CELL)
# =============================================================================

def process_all_cells(mat_path, mat_var):
    raw = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    cell_array = raw[mat_var]  # Shape: (11,) cell array
    
    group_cell_sequences = {}  # {cell_idx: {subject_idx: [events]}}

    for cell_idx, meta in CELL_METADATA.items():
        cell_data = np.array(cell_array[cell_idx])  # Shape: (n_subjects, samples, 2)
        n_subjects, n_samples, n_channels = cell_data.shape
        channel_names = meta["channels"]
        
        all_cell_rows = []
        cell_subject_dict = {}

        for subj_idx in range(n_subjects):
            subj_events = []
            for ch_idx, ch_name in enumerate(channel_names):
                raw_signal = cell_data[subj_idx, :, ch_idx]
                subj_events.extend(channel_to_events(raw_signal, ch_name))

            # Sort events strictly by timestamp
            subj_events.sort(key=lambda x: x[1])
            cell_subject_dict[subj_idx] = [ev[0] for ev in subj_events]

            # Flatten to table rows for CSV export
            for ev_type, t_ms in subj_events:
                all_cell_rows.append({
                    "subject_id": subj_idx + 1,
                    "event_type": ev_type,
                    "time_ms": t_ms
                })

        # Save single CSV per cell per group
        cell_df = pd.DataFrame(all_cell_rows)
        csv_filename = os.path.join(OUTPUT_DIR, f"{mat_var}_{meta['name']}.csv")
        cell_df.to_csv(csv_filename, index=False)
        
        group_cell_sequences[cell_idx] = cell_subject_dict

    return group_cell_sequences

# =============================================================================
# 3. FREQUENT EPISODE MINING (2-EVENT SEQUENCES)
# =============================================================================

def mine_frequent_episodes(subject_sequences, min_support=0.3):
    """
    Mines frequent 2-event serial episodes: <A -> B>
    Support = percentage of subjects in group where event A is followed by event B.
    """
    n_subjects = len(subject_sequences)
    pair_counts = defaultdict(int)

    for subj_idx, seq in subject_sequences.items():
        # Find unique ordered pairs within each subject sequence
        seen_pairs = set()
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i+1])
            if pair[0] != pair[1]: # Ignore self-repeats
                seen_pairs.add(pair)
        
        for pair in seen_pairs:
            pair_counts[pair] += 1

    # Calculate support ratio
    frequent_episodes = {
        f"<{p[0]} -> {p[1]}>": count / n_subjects
        for p, count in pair_counts.items()
        if (count / n_subjects) >= min_support
    }
    
    return sorted(frequent_episodes.items(), key=lambda x: x[1], reverse=True)

# =============================================================================
# 4. EXECUTION & COMPARATIVE INFERENCE
# =============================================================================

if __name__ == "__main__":
    print("🚀 Extracting events for 11 Cells across FADHD and FC...")
    
    # Process both groups
    fadhd_data = process_all_cells(DATASET_FILES["MADHD"], "MADHD")
    fc_data = process_all_cells(DATASET_FILES["MC"], "MC")
    
    print("\n✅ Events extracted and saved into consolidated CSV files per cell.")
    print("🔍 Mining Frequent Episodes (Min Support threshold = 40% of subjects)...\n")

    print("=" * 80)
    print("COMPARATIVE EPISODE MINING RESULTS (FADHD vs FC)")
    print("=" * 80)

    for cell_idx, meta in CELL_METADATA.items():
        cell_name = meta["name"]
        
        # Mine episodes for both groups
        adhd_episodes = dict(mine_frequent_episodes(fadhd_data[cell_idx], min_support=0.4))
        fc_episodes = dict(mine_frequent_episodes(fc_data[cell_idx], min_support=0.4))
        
        all_patterns = set(adhd_episodes.keys()).union(set(fc_episodes.keys()))
        
        print(f"\n--- {cell_name} (Channels: {meta['channels']}) ---")
        print(f"{'Episode Pattern':<35} | {'FADHD Support':<15} | {'FC Support':<15} | Difference")
        print("-" * 78)
        
        for pattern in list(all_patterns)[:5]: # Show top 5 distinct patterns per cell
            adhd_sup = adhd_episodes.get(pattern, 0.0)
            fc_sup = fc_episodes.get(pattern, 0.0)
            diff = adhd_sup - fc_sup
            
            flag = ""
            if diff > 0.2:
                flag = "⚠️ Higher in ADHD"
            elif diff < -0.2:
                flag = "🔹 Higher in Controls"
                
            print(f"{pattern:<35} | {adhd_sup*100:6.1f}%          | {fc_sup*100:6.1f}%          | {flag}")