import argparse
from collections.abc import Sequence

from mne import BaseEpochs
from mne.io import BaseRaw

from .config import bids_root
from .pipeline import reuse_or_build_epochs, reuse_or_build_raw


def _add_run_command(commands: argparse._SubParsersAction) -> None:
    commands.add_parser(
        "run",
        help="Run the pipeline through the latest implemented step",
    )


def _add_step_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("step", help="Run an individual pipeline step")
    steps = parser.add_subparsers(dest="step", required=True)

    download = steps.add_parser(
        "download",
        help="Download the OpenNeuro dataset",
        description=f"Download the OpenNeuro dataset to '{bids_root}'.",
    )
    download.set_defaults(handler=_run_download)

    prep = steps.add_parser(
        "prep",
        help="Prepare EEG data and save its checkpoint",
    )
    prep.set_defaults(handler=_run_prep)

    ica = steps.add_parser("ica", help="Run ICA on the prepared EEG data")
    ica.set_defaults(handler=_run_ica)

    filter_interpolate_average = steps.add_parser(
        "filter_interpolate_average",
        help="Apply final band-pass filter, "
        "interpolate bad channels, and re-reference the "
        "ICA-corrected EEG data to common average reference.",
    )
    filter_interpolate_average.set_defaults(handler=_run_filter_interpolate_average)

    epoch = steps.add_parser(
        "epoch", help="Extract correct Sternberg trials and clean them with AutoReject"
    )
    epoch.set_defaults(handler=_run_epoch)

    spatial = steps.add_parser(
        "spatial", help="Apply average reference and current source density to epochs"
    )
    spatial.set_defaults(handler=_run_spatial)

    time_frequency = steps.add_parser(
        "time_frequency",
        help="Compute ERD/ERS per subjective difficulty and save figures and values",
    )
    time_frequency.set_defaults(handler=_run_time_frequency)

    for step_parser in set(steps.choices.values()):
        step_parser.add_argument(
            "--debug",
            action="store_true",
            help="Debug this step (show plots, print more debug info, etc.)",
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eeg-mammoth", description="Run the Mammoth EEG analysis pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _add_run_command(commands)
    _add_step_command(commands)

    return parser.parse_args(argv)


def _run_download(*, force: bool = False, debug: bool = False) -> BaseRaw:
    from .steps.download import download_dataset
    from .steps.load_data import load_data

    # download_dataset() is idempotent: it fixes/continues broken/interrupted downloads,
    # but doesn't re-download correct data.
    download_dataset()
    return load_data()


def _run_prep(*, force: bool = False, debug: bool = False) -> BaseRaw:
    from .steps.prep import prep

    return reuse_or_build_raw("prep", lambda: prep(_run_download()), force=force)


def _run_ica(*, force: bool = False, debug: bool = False) -> BaseRaw:
    from .steps.correction_with_ica import run_correction_with_ica

    return reuse_or_build_raw(
        "ica",
        lambda: run_correction_with_ica(_run_prep(), debug=debug),
        force=force,
    )


def _run_filter_interpolate_average(
    *, force: bool = False, debug: bool = False
) -> BaseRaw:
    from .steps.filter_interpolate_average import run_filter_interpolate_average

    return reuse_or_build_raw(
        "filter_interpolate_average",
        lambda: run_filter_interpolate_average(_run_ica(), debug=debug),
        force=force,
    )


def _run_epoch(*, force: bool = False, debug: bool = False) -> BaseEpochs:
    from .steps.epoch import run_epoch

    return reuse_or_build_epochs(
        "epoch",
        lambda: run_epoch(_run_filter_interpolate_average(), debug=debug),
        force=force,
    )


def _run_spatial(*, force: bool = False, debug: bool = False) -> BaseEpochs:
    from .steps.spatial import spatial

    return reuse_or_build_epochs(
        "spatial",
        lambda: spatial(_run_epoch()),
        force=force,
    )


def _run_time_frequency(*, force: bool = False, debug: bool = False) -> None:
    from .steps.time_frequency import run_time_frequency

    run_time_frequency(_run_spatial(), _run_filter_interpolate_average(), debug=debug)


def _run() -> None:
    # Just run the latest implemented step with no force
    _run_time_frequency()


def main() -> None:
    args = _parse_args()
    if args.command == "run":
        _run()
    else:  # command == "step"
        args.handler(force=True, debug=args.debug)
