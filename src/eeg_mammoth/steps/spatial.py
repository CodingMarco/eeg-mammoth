import mne


def spatial(epochs: mne.BaseEpochs) -> mne.BaseEpochs:
    epochs_csd = epochs.copy()
    epochs_csd.set_eeg_reference(ref_channels="average")
    mne.preprocessing.compute_current_source_density(epochs_csd, copy=False)
    return epochs_csd
