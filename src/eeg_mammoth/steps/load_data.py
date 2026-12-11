import mne
from mne_bids import BIDSPath, read_raw_bids

from eeg_mammoth.config import bids_root, resample_rate, session, subject, task


def load_data() -> mne.io.BaseRaw:
    bids_path = BIDSPath(
        root=bids_root, subject=subject, session=session, task=task, datatype="eeg"
    )
    raw = read_raw_bids(bids_path=bids_path)
    raw.load_data()

    # this makes the processing a lot faster. The original sample rate is 1000Hz
    raw.resample(resample_rate)
    return raw
