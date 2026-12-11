import mne
import numpy as np
import pyprep


def prep(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    sfreq = raw.info["sfreq"]
    lfreq = raw.info["line_freq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(
            lfreq, sfreq / 2, lfreq
        ),  # 50 Hz line noise + harmonics
    }

    prep = pyprep.PrepPipeline(raw, prep_params, raw.get_montage())

    # this filters line noise, indentifies bad channels, then interpolates them.
    prep.remove_line_noise()

    # bad channels will are saved in prep.raw["bads"]
    prep.robust_reference(interpolate_bads=False)

    # raw = prep.raw  #maybe?
    return prep.raw
