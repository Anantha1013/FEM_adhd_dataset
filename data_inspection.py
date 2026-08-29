import scipy.io as sio
import numpy as np

# Load your MAT file
data_mat = sio.loadmat('ADHD_dataset/fadhd.mat') # Replace with 'madhd.mat', 'fc.mat', or 'mc.mat'

# Extract the key holding the array (e.g., 'fadhd' or similar key name)
# Assuming 'data' contains the 3D array of shape (13, 7680, 2)
key_name = [k for k in data_mat.keys() if not k.startswith('__')][0]
all_subjects = data_mat[key_name]

# If nested in an extra MATLAB cell/object layer, unwrap it:
if all_subjects.dtype == object:
    all_subjects = all_subjects[0, 0]

# Extract Subject 0 (1st person)
# Shape will be (7680, 2) -> (Time Samples, Channels)
subject_1 = all_subjects[0] 

print(f"Subject 1 Shape: {subject_1.shape}")
print(f"Data type: {subject_1.dtype}\n")

# Configure numpy to print the full 7680 rows without truncating (...)
np.set_printoptions(threshold=np.inf, linewidth=150)

print("--- FULL EEG DATA FOR SUBJECT 1 (7680 time samples x 2 channels) ---")
print(" Sample Index | Channel 1 (uV) | Channel 2 (uV)")
print("-" * 50)

for idx in range(subject_1.shape[0]):
    ch1_val = subject_1[idx, 0]
    ch2_val = subject_1[idx, 1]
    print(f"{idx:12d} | {ch1_val:14.4f} | {ch2_val:14.4f}")