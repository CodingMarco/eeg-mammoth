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
filter_l_freq = 0.1
filter_h_freq = 40.0
