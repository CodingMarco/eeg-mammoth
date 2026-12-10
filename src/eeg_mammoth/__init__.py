import argparse
from pathlib import Path

from .config import bids_root


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="eeg-mammoth", description="Run the Mammoth EEG analysis pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser(
        "run",
        help="Run the full pipeline",
        description=f"Run the full pipeline on the BIDS dataset at {bids_root}.",
    )
    run_parser.add_argument("--out", type=Path, required=True, help="Output directory")

    step_parser = commands.add_parser("step", help="Run an individual pipeline step")
    steps = step_parser.add_subparsers(dest="step", required=True)
    steps.add_parser(
        "download",
        help="Download the OpenNeuro dataset",
        description=f"Download the OpenNeuro dataset to {bids_root}.",
    )
    interpolate_parser = steps.add_parser(
        "interpolate", help="Interpolate bad EEG channels"
    )
    interpolate_parser.add_argument(
        "--input", type=Path, required=True, help="Prepared input recording (Raw FIF)"
    )
    interpolate_parser.add_argument(
        "--output", type=Path, required=True, help="Output recording (Raw FIF)"
    )

    args = parser.parse_args()
    if args.command == "run":
        parser.exit(1, "The full pipeline is not implemented yet.\n")
    if args.step == "download":
        from .download import download_dataset

        download_dataset()
        return
    parser.exit(1, f"The {args.step} step is not implemented yet.\n")
