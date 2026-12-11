# Dataset
bids_root = "working_memory_dataset"
subject = "33"  # For now, we only analyze a single subject
task = "STERNBERG"
session = "01"

# Step: prep
resample_rate = 250

# Step: correction_with_ica
ica_n_components = 15

# Step: filter_interpolate_average
filter_l_freq = 1
filter_h_freq = 40.0

# Step: time_frequency
tfr_freqs = (1, 40)  # Hz, in 1 Hz steps (paper: linearly spaced from 1 to 40 Hz)
tfr_baseline = (-0.4, -0.1)  # s, for ERD/ERS as percent change
tfr_padding = 0.5  # s of mirror padding on each side of the epochs
tfr_decim = 5  # output sampling: 250 Hz / 5 = 50 Hz
tfr_bootstrap_samples = 2000  # resamples of trials for the 95 % confidence intervals
