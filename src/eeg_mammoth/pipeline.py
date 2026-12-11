from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import mne

from .config import subject

CHECKPOINT_DIR = Path("checkpoints") / f"sub-{subject}"


def load_raw(step: str) -> mne.io.Raw | None:
    checkpoint = CHECKPOINT_DIR / f"{step}_raw.fif"
    if not checkpoint.is_file():
        return None

    print(f"Using checkpoint: {checkpoint}")
    return mne.io.read_raw_fif(checkpoint, preload=True)


def save_raw(step: str, raw: mne.io.BaseRaw) -> None:
    _save_checkpoint(CHECKPOINT_DIR / f"{step}_raw.fif", raw)


def _save_checkpoint(checkpoint: Path, data: mne.io.BaseRaw | mne.BaseEpochs) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as temp_dir:
        files = data.save(Path(temp_dir) / checkpoint.name, fmt="double")
        if len(files) != 1:
            raise ValueError(f"Data is too large for one FIF checkpoint: {checkpoint}")
        files[0].replace(checkpoint)

    print(f"Saved checkpoint: {checkpoint}")


def reuse_or_build_raw(
    step: str,
    build: Callable[[], mne.io.BaseRaw],
    *,
    force: bool = False,
) -> mne.io.BaseRaw:
    if not force:
        cached = load_raw(step)
        if cached is not None:
            return cached

    raw = build()
    save_raw(step, raw)
    return raw


def reuse_or_build_epochs(
    step: str,
    build: Callable[[], mne.BaseEpochs],
    *,
    force: bool = False,
) -> mne.BaseEpochs:
    checkpoint = CHECKPOINT_DIR / f"{step}_epo.fif"
    if not force and checkpoint.is_file():
        print(f"Using checkpoint: {checkpoint}")
        return mne.read_epochs(checkpoint, preload=True)

    epochs = build()
    _save_checkpoint(checkpoint, epochs)
    return epochs
