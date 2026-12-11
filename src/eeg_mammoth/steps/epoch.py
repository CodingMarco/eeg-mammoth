import multiprocessing

import matplotlib.pyplot as plt
import mne
import numpy as np
from autoreject import AutoReject, RejectLog

SET_SIZES = (3, 6, 9, 12, 15)
CORRECT_RESPONSE = 11
INCORRECT_RESPONSE = 10
STIMULUS_CODES = {
    set_size * 10 + probe: set_size for set_size in SET_SIZES for probe in (1, 2)
}
EVENT_CODES = {
    f"Stimulus/S{code:3d}": code
    for code in (*STIMULUS_CODES, INCORRECT_RESPONSE, CORRECT_RESPONSE)
}


def _correct_trial_events(raw: mne.io.BaseRaw) -> np.ndarray:
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_CODES)  # type: ignore
    # BIDS contains duplicate markers with the same onset and code.
    events = np.unique(events, axis=0)
    starts = np.flatnonzero(np.isin(events[:, 2], list(STIMULUS_CODES)))
    correct = []
    for stimulus, *responses in np.split(events, starts)[1:]:
        if (
            len(responses) == 1
            and responses[0][2] == CORRECT_RESPONSE
            and responses[0][0] > stimulus[0]
        ):
            correct.append((stimulus[0], 0, STIMULUS_CODES[stimulus[2]]))

    if not correct:
        raise ValueError("No Sternberg trials with a correct response were found.")
    return np.array(correct, dtype=int)


def _plot_epoch_examples(
    epochs: mne.BaseEpochs, cleaned: mne.BaseEpochs, reject_log: RejectLog
) -> None:
    rejected = reject_log.bad_epochs
    interpolated = reject_log.labels == 2
    repaired = interpolated.any(axis=1)
    groups = {
        "Kept unchanged": np.flatnonzero(~rejected & ~repaired),
        "Rejected": np.flatnonzero(rejected),
        "Interpolated": np.flatnonzero(~rejected & repaired),
    }
    summary = ", ".join(f"{name}: {len(indices)}" for name, indices in groups.items())
    print(f"AutoReject debug: {summary}")

    eeg_picks = mne.pick_types(epochs.info, eeg=True)
    cleaned_rows = {
        int(selection): index for index, selection in enumerate(cleaned.selection)
    }
    for name, indices in groups.items():
        if not indices.size:
            continue

        index = indices[0]
        repairs = eeg_picks[interpolated[index, eeg_picks] & ~rejected[index]]
        picks = repairs if repairs.size else eeg_picks
        before = epochs.get_data(picks=picks, item=[index], units={"eeg": "µV"})[0]
        strongest = np.argsort(-np.ptp(before, axis=1), kind="stable")[:2]
        picks = picks[strongest]
        before = before[strongest]

        views = [(name, before)]
        if repairs.size:
            after = cleaned.get_data(
                picks=picks,
                item=[cleaned_rows[int(epochs.selection[index])]],
                units={"eeg": "µV"},
            )[0]
            views = [("Before interpolation", before), ("After interpolation", after)]

        for label, traces in views:
            title = f"{label}: epoch #{index} ({epochs.events[index, 2]} letters)"
            fig, axes = plt.subplots(
                len(picks),
                squeeze=False,
                sharex=True,
                num=title,
                figsize=(9, 1 + 2 * len(picks)),
                layout="constrained",
            )
            fig.suptitle(title)
            for ax, pick, trace in zip(axes[:, 0], picks, traces, strict=True):
                ax.plot(epochs.times, trace)
                ax.set_ylabel(f"{epochs.ch_names[pick]} (µV)")
            axes[-1, 0].set_xlabel("Time from stimulus onset (s)")


def run_epoch(raw: mne.io.BaseRaw, *, debug: bool = False) -> mne.BaseEpochs:
    events = _correct_trial_events(raw)
    event_id = {f"{size}_letters": size for size in SET_SIZES}
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=-0.4,
        tmax=6.0,
        baseline=None,
        on_missing="ignore",
        preload=True,
    )

    cv = 10
    if len(epochs) < cv:
        raise ValueError(
            f"AutoReject requires at least {cv} usable epochs for {cv}-fold CV."
        )
    reject = AutoReject(
        cv=cv, random_state=0, verbose=debug, n_jobs=multiprocessing.cpu_count()
    )
    cleaned, reject_log = reject.fit_transform(epochs, return_log=True)

    stimulus_onsets = cleaned.events[:, 0] / raw.info["sfreq"]
    for phase, offset in (("retention", 1.5), ("retrieval", 3.5)):
        cleaned.annotations.append(stimulus_onsets + offset, 0, phase)

    print(f"AutoReject kept {len(cleaned)} of {len(epochs)} correct-response epochs:")
    for size in SET_SIZES:
        before = np.count_nonzero(epochs.events[:, 2] == size)
        after = np.count_nonzero(cleaned.events[:, 2] == size)
        print(f"  {size} letters: {after}/{before}")

    if debug:
        reject_log.plot(show=False)
        _plot_epoch_examples(epochs, cleaned, reject_log)
        plt.show(block=True)

    return cleaned
