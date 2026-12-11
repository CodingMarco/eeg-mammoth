import argparse
from collections.abc import Sequence
from pathlib import Path

from .config import bids_root


def _add_run_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "run",
        help="Run the full pipeline",
        description=f"Run the full pipeline on the BIDS dataset at '{bids_root}'.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")


def _add_download_step(steps: argparse._SubParsersAction) -> None:
    steps.add_parser(
        "download",
        help="Download the OpenNeuro dataset",
        description=f"Download the OpenNeuro dataset to '{bids_root}'.",
    )


def _add_prep_step(steps: argparse._SubParsersAction) -> None:
    steps.add_parser(
        "prep",
        help="Filters the data and interpolates bad channels",
        description="Filters the data and interpolates bad channels",
    )


def _add_ica_step(steps: argparse._SubParsersAction) -> None:
    steps.add_parser("ica", help="Run ICA on EEG data")


def _add_interpolate_step(steps: argparse._SubParsersAction) -> None:
    parser = steps.add_parser("interpolate", help="Interpolate bad EEG channels")
    parser.add_argument(
        "--input", type=Path, required=True, help="Prepared input recording (Raw FIF)"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output recording (Raw FIF)"
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eeg-mammoth", description="Run the Mammoth EEG analysis pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _add_run_command(commands)

    step_parser = commands.add_parser("step", help="Run an individual pipeline step")
    steps = step_parser.add_subparsers(dest="step", required=True)
    _add_download_step(steps)
    _add_prep_step(steps)
    _add_ica_step(steps)
    _add_interpolate_step(steps)

    return parser.parse_args(argv)


def _run_step(step: str, args: argparse.Namespace) -> None:
    if step == "download":
        from .steps.download import download_dataset

        download_dataset()
    elif step == "prep":
        from .steps.load_data import load_data
        from .steps.prep import prep

        raw = load_data()
        raw = prep(raw)
    elif step == "ica":
        from .steps.correction_with_ica import run_correction_with_ica

        raw = None  # How to get raw from previous step?
        run_correction_with_ica(raw)
    else:
        raise SystemExit(f"The '{step}' step is not implemented yet.")


def main() -> None:
    args = _parse_args()
    if args.command == "run":
        raise SystemExit("The full pipeline is not implemented yet.")
    elif args.command == "step":
        _run_step(args.step, args)
    else:
        raise SystemExit(f"The '{args.command}' command is not implemented yet.")
