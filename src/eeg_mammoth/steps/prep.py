import numpy as np
from mne_bids import BIDSPath, read_raw_bids, print_dir_tree, get_entity_vals
import pyprep
from eeg_mammoth.config import bids_root, subject, session, task


def prep() -> any:

    bids_path = BIDSPath(root=bids_root, subject=subject, session=session, task=task, datatype="eeg")
    raw, event_id = read_raw_bids(bids_path=bids_path, return_event_dict=True)
    raw.load_data()

    raw.resample(250) # this makes the processing a lot faster. The original sample rate is 1000Hz 

    sfreq = raw.info["sfreq"]
    lfreq = raw.info["line_freq"]
    prep_params = {
        "ref_chs": "eeg",
        "reref_chs": "eeg",
        "line_freqs": np.arange(lfreq, sfreq / 2, lfreq),  # 50 Hz line noise + harmonics
    }

    prep = pyprep.PrepPipeline(raw, prep_params, raw.get_montage())
    prep.fit() # this filters line noise, indentifies bad channels, then interpolates them.

    #raw = prep.raw  #maybe?

    return prep.raw