import openneuro

from eeg_mammoth.config import bids_root, subject


def download_dataset() -> None:
    openneuro.download(
        dataset="ds005095",
        tag="1.0.2",
        target_dir=bids_root,
        include=[f"sub-{subject}"],
    )
