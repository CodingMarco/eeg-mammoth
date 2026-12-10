import numpy as np
import pyprep

def prep(raw) -> any:
    sfreq = raw.info["sfreq"]
    lfreq = raw.info["line_freq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(lfreq, sfreq / 2, lfreq),  # 50 Hz line noise + harmonics
    }

    prep = pyprep.PrepPipeline(raw, prep_params, raw.get_montage())
    prep.remove_line_noise() # this filters line noise, indentifies bad channels, then interpolates them.
    prep.robust_reference(interpolate_bads=False)     #bad channels will are saved in prep.raw["bads"]

    #raw = prep.raw  #maybe?
    return prep.raw