import json
import warnings

import mne
from mne_bids import BIDSPath, read_raw_bids

from eeg_mammoth.config import bids_root, resample_rate, session, subject, task

POSITION_TEMPLATE = "easycap-M1"


def _online_reference(bids_path: BIDSPath) -> str:
    sidecar = bids_path.copy().update(suffix="eeg", extension=".json").fpath
    return json.loads(sidecar.read_text(encoding="utf-8-sig"))["EEGReference"]


def _restore_online_reference(raw: mne.io.BaseRaw, reference: str) -> None:
    if reference in raw.ch_names:
        return

    positions = raw.get_montage().get_positions()
    template = mne.channels.make_standard_montage(POSITION_TEMPLATE)
    reference_position = template.get_positions()["ch_pos"][reference]

    with warnings.catch_warnings():
        # MNE warns that the position is unknown: it is set right below
        warnings.filterwarnings("ignore", "Location for this channel is unknown")
        mne.add_reference_channels(raw, reference, copy=False)
    # A montage only sets positions of existing channels, so set it after adding
    raw.set_montage(
        mne.channels.make_dig_montage(
            ch_pos=positions["ch_pos"] | {reference: reference_position},
            nasion=positions["nasion"],
            lpa=positions["lpa"],
            rpa=positions["rpa"],
            coord_frame=positions["coord_frame"],
        )
    )
    raw.set_eeg_reference("average")


def load_data() -> mne.io.BaseRaw:
    bids_path = BIDSPath(
        root=bids_root, subject=subject, session=session, task=task, datatype="eeg"
    )
    raw = read_raw_bids(bids_path=bids_path)
    raw.load_data()

    # this makes the processing a lot faster. The original sample rate is 1000Hz
    raw.resample(resample_rate)

    _restore_online_reference(raw, _online_reference(bids_path))
    return raw
