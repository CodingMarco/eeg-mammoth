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
    prep.fit() # this filters line noise, indentifies bad channels, then interpolates them.

    #instead of prep.fit() you can run it step by step:
    #
    #prep.remove_line_noise()
    #prep.robust_reference(interpolate_bads=True/False) #interpolate_bads is True as default


    #raw = prep.raw  #maybe?

    return prep.raw