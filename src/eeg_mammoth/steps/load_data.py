import mne
from mne_bids import BIDSPath, read_raw_bids

from eeg_mammoth.config import bids_root, resampleRate, session, subject, task


def load_data() -> mne.io.Raw:
    bids_path = BIDSPath(
        root=bids_root, subject=subject, session=session, task=task, datatype="eeg"
    )
    raw = read_raw_bids(bids_path=bids_path, return_event_dict=True)
    raw.load_data()

    # this makes the processing a lot faster. The original sample rate is 1000Hz
    raw.resample(resampleRate)
    return raw
