from eeg_mammoth.config import bids_root, subject, session, task, resampleRate
from mne_bids import BIDSPath, read_raw_bids    

def loadData() -> any:
    bids_path = BIDSPath(root=bids_root, subject=subject, session=session, task=task, datatype="eeg")
    raw, event_id = read_raw_bids(bids_path=bids_path, return_event_dict=True)
    raw.load_data()

    raw.resample(resampleRate) # this makes the processing a lot faster. The original sample rate is 1000Hz 
    return raw