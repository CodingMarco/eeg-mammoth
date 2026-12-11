import mne


def spatial(raw: mne.io.Raw) -> mne.io.Raw:
    raw_average = raw.copy().set_eeg_reference(ref_channels="average")
    raw_csd = mne.preprocessing.compute_current_source_density(raw_average)
    return raw_csd  # type: ignore
