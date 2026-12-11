import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mne.stats import fdr_correction
from mne.time_frequency import AverageTFR, EpochsTFR
from scipy import stats

from eeg_mammoth.config import (
    subject,
    tfr_baseline,
    tfr_bootstrap_samples,
    tfr_decim,
    tfr_freqs,
    tfr_padding,
)
from eeg_mammoth.steps.epoch import (
    CORRECT_RESPONSE,
    EVENT_CODES,
    SET_SIZES,
    STIMULUS_CODES,
)

RESULTS_DIR = Path("results") / f"sub-{subject}"
FREQS = np.arange(tfr_freqs[0], tfr_freqs[1] + 1, 1.0)
BOOTSTRAP_SEED = 0

# Subjective difficulty: group-level accuracy tertiles from the paper
EASY_MIN_ACCURACY = 0.85
DIFFICULT_MIN_ACCURACY = 0.675
DIFFICULTY_LEVELS = ("easy", "difficult", "very difficult")

PHASE_ONSETS = {"encoding": 0.0, "retention": 1.5, "retrieval": 3.5}
THETA_BAND = (4.0, 7.0)
ALPHA_RANGE = (8.0, 13.0)  # range searched for the individual alpha frequency
ALPHA_CHANNELS = ("PO3", "PO4", "PO7", "PO8")


@dataclass(frozen=True)
class Effect:
    rhythm: str
    phase: str
    channels: tuple[str, ...]
    window: tuple[float, float]  # s, from the paper's FDR-corrected t-tests


EFFECTS = (
    Effect("theta", "encoding", ("FCz",), (0.045, 0.360)),
    Effect("theta", "retention", ("FCz",), (1.470, 2.205)),
    Effect("theta", "retrieval", ("FCz",), (3.435, 4.995)),
    Effect("alpha", "encoding", ("PO3", "PO4"), (0.195, 1.845)),
    Effect("alpha", "retention", ("PO7", "PO8"), (2.100, 3.090)),
    Effect("alpha", "retrieval", ("PO3", "PO4"), (3.750, 4.200)),
)
EFFECT_CHANNELS = sorted({channel for e in EFFECTS for channel in e.channels})

# Time courses (name, rhythm, channels), as in the paper's Fig. 3
PANELS = (
    ("Theta 4-7 Hz at FCz", "theta", ("FCz",)),
    ("Alpha (IAF) at PO3/PO4", "alpha", ("PO3", "PO4")),
    ("Alpha (IAF) at PO7/PO8", "alpha", ("PO7", "PO8")),
)
SIGNIFICANCE_LEVEL = 0.01  # FDR-corrected, as in the paper's Fig. 3

# Ordinal blues for the difficulty levels, diverging blue (ERD) - gray - red (ERS)
DIFFICULTY_COLORS = dict(zip(DIFFICULTY_LEVELS, ("#84b9f3", "#257de0", "#0f4a96")))
ERDS_CMAP = LinearSegmentedColormap.from_list(
    "erds", ["#0e3d7e", "#519ced", "#efefef", "#f08a8a", "#a61e1f"]
)


@dataclass(frozen=True)
class Condition:
    level: str
    set_size: int
    accuracy: float
    power: AverageTFR  # not baseline-corrected
    erds: AverageTFR  # percent change from baseline
    trial_power: EpochsTFR  # single trials at EFFECT_CHANNELS, for the bootstrap
    alpha_frequency: float


def _accuracy_per_set_size(raw: mne.io.BaseRaw) -> dict[int, float]:
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_CODES, verbose=False)  # type: ignore
    # BIDS contains duplicate markers with the same onset and code.
    events = np.unique(events, axis=0)
    starts = np.flatnonzero(np.isin(events[:, 2], list(STIMULUS_CODES)))
    outcomes: dict[int, list[bool]] = {size: [] for size in SET_SIZES}
    for start, end in zip(starts, [*starts[1:], len(events)], strict=True):
        responses = events[start + 1 : end, 2]
        correct = len(responses) == 1 and responses[0] == CORRECT_RESPONSE
        outcomes[STIMULUS_CODES[events[start, 2]]].append(correct)
    return {size: float(np.mean(trials)) for size, trials in outcomes.items() if trials}


def _difficulty(accuracy: float) -> str:
    if accuracy > EASY_MIN_ACCURACY:
        return "easy"
    if accuracy >= DIFFICULT_MIN_ACCURACY:
        return "difficult"
    return "very difficult"


def _select_set_sizes(accuracy: dict[int, float]) -> dict[str, int]:
    """For each difficulty level, select the smallest set size with that level."""
    selected: dict[str, int] = {}
    for size in sorted(accuracy):
        selected.setdefault(_difficulty(accuracy[size]), size)
    return {level: selected[level] for level in DIFFICULTY_LEVELS if level in selected}


def _power(
    epochs: mne.BaseEpochs, *, picks: list[str] | None = None, average: bool = True
) -> AverageTFR | EpochsTFR:
    """
    Compute multitaper power, averaged over epochs or for single epochs
    """
    if picks is not None:
        epochs = epochs.copy().pick(picks)
    sfreq = epochs.info["sfreq"]
    pad = round(tfr_padding * sfreq)
    data = np.pad(epochs.get_data(), ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    padded = mne.EpochsArray(
        data,
        epochs.info,
        events=epochs.events,
        tmin=epochs.tmin - pad / sfreq,
        event_id=epochs.event_id,
        verbose=False,
    )
    power = padded.compute_tfr(
        "multitaper",
        freqs=FREQS,
        n_cycles=FREQS / 2,
        decim=tfr_decim,
        average=average,
        verbose=False,
    )
    return power.crop(epochs.tmin, epochs.tmax)


def _percent_change(power: AverageTFR) -> AverageTFR:
    erds = power.copy().apply_baseline(tfr_baseline, mode="percent", verbose=False)
    erds.data *= 100
    return erds


def _alpha_frequency(epochs: mne.BaseEpochs) -> float:
    """
    Compute the individual alpha frequency: power peak in 8-13 Hz during the trial (0-5 s)
    """
    n_fft = round(2 * epochs.info["sfreq"])
    spectrum = epochs.compute_psd(
        "welch",
        fmin=ALPHA_RANGE[0],
        fmax=ALPHA_RANGE[1],
        tmin=0.0,
        tmax=5.0,
        picks=list(ALPHA_CHANNELS),
        n_fft=n_fft,
        n_overlap=n_fft // 2,
        verbose=False,
    )
    power = spectrum.get_data().mean(axis=(0, 1))
    return float(spectrum.freqs[np.argmax(power)])


def _band(rhythm: str, alpha_frequency: float) -> tuple[float, float]:
    """
    Frequency range of a rhythm; for alpha, the analysis bins enclosing the IAF
    """
    if rhythm == "theta":
        return THETA_BAND
    return (
        float(FREQS[FREQS <= alpha_frequency].max()),
        float(FREQS[FREQS >= alpha_frequency].min()),
    )


def _erds_with_ci(
    window: np.ndarray, baseline: np.ndarray, rng: np.random.Generator
) -> tuple[float, float, float]:
    """
    Compute ERD/ERS in percent and its 95 % bootstrap confidence interval
    """

    def erds(window: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        ratio = window.mean(axis=-3) / baseline.mean(axis=-3)
        return 100 * (ratio - 1).mean(axis=(-2, -1))

    n_trials = len(window)
    resamples = rng.integers(n_trials, size=(tfr_bootstrap_samples, n_trials))
    low, high = np.percentile(erds(window[resamples], baseline[resamples]), [2.5, 97.5])
    return float(erds(window, baseline)), float(low), float(high)


def _effect_rows(
    effect: Effect, condition: Condition, rng: np.random.Generator
) -> list[dict]:
    """
    Rows for each channel of an effect and, for two channels, their mean
    """
    fmin, fmax = _band(effect.rhythm, condition.alpha_frequency)

    def mean_power(channels: tuple[str, ...], times: tuple[float, float]):
        return condition.trial_power.get_data(
            picks=list(channels), fmin=fmin, fmax=fmax, tmin=times[0], tmax=times[1]
        ).mean(axis=-1)

    groups = [(channel,) for channel in effect.channels]
    if len(effect.channels) > 1:
        groups.append(effect.channels)

    rows = []
    for channels in groups:
        value, low, high = _erds_with_ci(
            mean_power(channels, effect.window), mean_power(channels, tfr_baseline), rng
        )
        rows.append(
            {
                "subject": subject,
                "difficulty": condition.level,
                "set_size": condition.set_size,
                "accuracy": round(condition.accuracy, 4),
                "n_epochs": condition.power.nave,
                "alpha_peak_hz": condition.alpha_frequency,
                "rhythm": effect.rhythm,
                "phase": effect.phase,
                "channel": "+".join(channels),
                "fmin": fmin,
                "fmax": fmax,
                "tmin": effect.window[0],
                "tmax": effect.window[1],
                "erds_percent": round(value, 3),
                "ci_low": round(low, 3),
                "ci_high": round(high, 3),
            }
        )
    return rows


def _single_trial_erds(
    trial_power: EpochsTFR, channels: tuple[str, ...], band: tuple[float, float]
) -> np.ndarray:
    """
    ERD/ERS in percent per trial and time point, averaged over channels and band
    """
    power = trial_power.get_data(picks=list(channels), fmin=band[0], fmax=band[1])
    times = trial_power.times
    in_baseline = (times >= tfr_baseline[0]) & (times <= tfr_baseline[1])
    baseline = power[..., in_baseline].mean(axis=(0, -1))
    return 100 * (power / baseline[..., None] - 1).mean(axis=(1, 2))


def _significant_intervals(
    erds: np.ndarray, times: np.ndarray
) -> list[tuple[float, float]]:
    """
    Time intervals where ERD/ERS differs from 0 across trials
    """
    after_onset = times >= 0
    _, p_values = stats.ttest_1samp(erds[:, after_onset], 0.0, axis=0)
    significant = np.zeros(len(times), dtype=bool)
    significant[after_onset], _ = fdr_correction(p_values, alpha=SIGNIFICANCE_LEVEL)

    padded = np.concatenate(([False], significant, [False]))
    starts, ends = np.flatnonzero(np.diff(padded.astype(int))).reshape(-1, 2).T
    return [
        (float(times[start]), float(times[end - 1]))
        for start, end in zip(starts, ends, strict=True)
    ]


def _band_course(erds: AverageTFR, channels: tuple[str, ...], band) -> np.ndarray:
    return erds.get_data(picks=list(channels), fmin=band[0], fmax=band[1]).mean(
        axis=(0, 1)
    )


def _mark_phases(ax: plt.Axes) -> None:
    for onset in PHASE_ONSETS.values():
        ax.axvline(onset, color="#666666", linewidth=0.8, linestyle="--")


def _plot_tfr_maps(erds: AverageTFR, title: str) -> plt.Figure:
    regions = {
        "FCz (theta)": ("FCz",),
        "PO3/PO4 (alpha ERD)": ("PO3", "PO4"),
        "PO7/PO8 (alpha ERS)": ("PO7", "PO8"),
    }
    maps = {
        name: erds.get_data(picks=list(channels)).mean(axis=0)
        for name, channels in regions.items()
    }
    vmax = np.percentile(np.abs(np.stack(list(maps.values()))), 99)
    fig, axes = plt.subplots(
        1, len(maps), figsize=(15, 4), sharey=True, layout="constrained"
    )
    for ax, (name, data) in zip(axes, maps.items(), strict=True):
        mesh = ax.pcolormesh(
            erds.times,
            erds.freqs,
            data,
            cmap=ERDS_CMAP,
            vmin=-vmax,
            vmax=vmax,
            shading="nearest",
            rasterized=True,
        )
        _mark_phases(ax)
        ax.set_title(name)
        ax.set_xlabel("Time from letter-set onset (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=axes, label="ERD/ERS (% change from baseline)")
    fig.suptitle(title)
    return fig


def _mark_paper_windows(ax: plt.Axes, rhythm: str, channels: tuple[str, ...]) -> None:
    for effect in EFFECTS:
        if effect.rhythm == rhythm and effect.channels == channels:
            ax.axvspan(*effect.window, color="#efefef", zorder=0)


def _plot_band_courses(conditions: list[Condition], title: str) -> plt.Figure:
    fig, axes = plt.subplots(
        1, len(PANELS), figsize=(15, 4), sharex=True, layout="constrained"
    )
    for ax, (name, rhythm, channels) in zip(axes, PANELS, strict=True):
        _mark_paper_windows(ax, rhythm, channels)
        for c in conditions:
            ax.plot(
                c.erds.times,
                _band_course(c.erds, channels, _band(rhythm, c.alpha_frequency)),
                color=DIFFICULTY_COLORS[c.level],
                linewidth=2,
                label=f"{c.level} ({c.set_size} letters, {c.accuracy:.0%} correct, "
                f"IAF {c.alpha_frequency:g} Hz)",
            )
        ax.axhline(0, color="#999999", linewidth=0.8)
        _mark_phases(ax)
        ax.set_title(name)
        ax.set_xlabel("Time from letter-set onset (s)")
    axes[0].set_ylabel("ERD/ERS (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=len(conditions),
        frameon=False,
    )
    fig.suptitle(f"{title}; gray: analysis windows from the paper")
    return fig


def _plot_significance(
    courses: dict[str, np.ndarray],
    intervals: dict[str, list[tuple[float, float]]],
    times: np.ndarray,
    title: str,
) -> plt.Figure:
    step = times[1] - times[0]
    fig, axes = plt.subplots(
        1, len(PANELS), figsize=(15, 4), sharex=True, layout="constrained"
    )
    for ax, (name, rhythm, channels) in zip(axes, PANELS, strict=True):
        _mark_paper_windows(ax, rhythm, channels)
        for start, end in intervals[name]:
            ax.axvspan(
                start - step / 2, end + step / 2, ymax=0.04, color="#f47230", lw=0
            )
        ax.plot(times, courses[name].mean(axis=0), color="#257de0", linewidth=2)
        ax.axhline(0, color="#999999", linewidth=0.8)
        _mark_phases(ax)
        ax.set_title(name)
        ax.set_xlabel("Time from letter-set onset (s)")
    axes[0].set_ylabel("ERD/ERS (%)")
    fig.suptitle(
        f"{title}\norange: differs from baseline (t-tests across trials, "
        f"p < {SIGNIFICANCE_LEVEL} FDR-corrected); gray: windows from the paper"
    )
    return fig


def _plot_topomaps(erds: AverageTFR, alpha_frequency: float, title: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), layout="constrained")
    info = erds.info
    for effect in EFFECTS:
        row = 0 if effect.rhythm == "theta" else 1
        ax = axes[row, list(PHASE_ONSETS).index(effect.phase)]
        fmin, fmax = _band(effect.rhythm, alpha_frequency)
        values = erds.get_data(
            fmin=fmin, fmax=fmax, tmin=effect.window[0], tmax=effect.window[1]
        ).mean(axis=(1, 2))
        vmax = np.abs(values).max()
        image, _ = mne.viz.plot_topomap(
            values,
            info,
            axes=ax,
            cmap=ERDS_CMAP,
            vlim=(-vmax, vmax),
            mask=np.isin(info.ch_names, effect.channels),
            mask_params={"markersize": 8, "markerfacecolor": "white"},
            show=False,
        )
        band = "4-7 Hz" if row == 0 else f"IAF {alpha_frequency:g} Hz"
        ax.set_title(
            f"{effect.rhythm} {band}, {effect.phase}\n"
            f"{effect.window[0]:.2f}-{effect.window[1]:.2f} s",
            fontsize="small",
        )
        fig.colorbar(image, ax=ax, shrink=0.7, label="%")
    fig.suptitle(f"{title}; white: electrodes analyzed")
    return fig


def _plot_effects(rows: list[dict], title: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for effect in EFFECTS:
        row = 0 if effect.rhythm == "theta" else 1
        ax = axes[row, list(PHASE_ONSETS).index(effect.phase)]
        channel = "+".join(effect.channels)
        matching = [
            r
            for r in rows
            if r["rhythm"] == effect.rhythm
            and r["phase"] == effect.phase
            and r["channel"] == channel
        ]
        values = np.array([r["erds_percent"] for r in matching])
        errors = np.abs(
            np.array([[r["ci_low"], r["ci_high"]] for r in matching]).T - values
        )
        ax.errorbar(
            [r["difficulty"] for r in matching],
            values,
            yerr=errors,
            color="#257de0",
            linewidth=2,
            marker="o",
            markersize=8,
            capsize=4,
        )
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_title(
            f"{effect.rhythm}, {effect.phase} ({'/'.join(effect.channels)})",
            fontsize="small",
        )
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("ERD/ERS (%)")
    fig.suptitle(
        f"{title}: ERD/ERS by subjective difficulty\n"
        "error bars: 95 % bootstrap confidence intervals across trials"
    )
    return fig


def _write_csv(
    rows: list[dict], path: Path, fieldnames: list[str] | None = None
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_time_frequency(
    epochs: mne.BaseEpochs, raw: mne.io.BaseRaw, *, debug: bool = False
) -> list[Condition]:
    accuracy = _accuracy_per_set_size(raw)
    print("Accuracy per set size (all trials):")
    for size, value in accuracy.items():
        print(f"  {size:2d} letters: {value:.1%} -> {_difficulty(value)}")

    conditions = []
    for level, size in _select_set_sizes(accuracy).items():
        condition_epochs = epochs[f"{size}_letters"]
        power = _power(condition_epochs)
        power.comment = level
        conditions.append(
            Condition(
                level=level,
                set_size=size,
                accuracy=accuracy[size],
                power=power,
                erds=_percent_change(power),
                trial_power=_power(
                    condition_epochs, picks=EFFECT_CHANNELS, average=False
                ),
                alpha_frequency=_alpha_frequency(condition_epochs),
            )
        )
        print(
            f"{level}: {size} letters, {len(condition_epochs)} epochs, "
            f"IAF {conditions[-1].alpha_frequency:g} Hz"
        )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = [
        row
        for c in conditions
        for effect in EFFECTS
        for row in _effect_rows(effect, c, rng)
    ]

    # ERD/ERS of all selected trials, for the overview plots
    selected = epochs[[f"{c.set_size}_letters" for c in conditions]]
    overview = _percent_change(_power(selected))
    overview_iaf = _alpha_frequency(selected)
    title = f"sub-{subject}, {overview.nave} correct trials"

    # Single-subject version of the paper's t-tests against baseline (Fig. 3)
    overview_trials = _power(selected, picks=EFFECT_CHANNELS, average=False)
    times = overview_trials.times
    courses, intervals, interval_rows = {}, {}, []
    for name, rhythm, channels in PANELS:
        band = _band(rhythm, overview_iaf)
        courses[name] = _single_trial_erds(overview_trials, channels, band)
        intervals[name] = _significant_intervals(courses[name], times)
        mean_course = courses[name].mean(axis=0)
        for start, end in intervals[name]:
            value = mean_course[(times >= start) & (times <= end)].mean()
            interval_rows.append(
                {
                    "subject": subject,
                    "rhythm": rhythm,
                    "channel": "+".join(channels),
                    "fmin": band[0],
                    "fmax": band[1],
                    "start": start,
                    "end": end,
                    "direction": "ERS" if value > 0 else "ERD",
                    "erds_percent": round(float(value), 3),
                }
            )
            print(f"{name}: {interval_rows[-1]['direction']} {start:.2f}-{end:.2f} s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, RESULTS_DIR / "erds_effects.csv")
    _write_csv(
        interval_rows,
        RESULTS_DIR / "significant_intervals.csv",
        [
            "subject",
            "rhythm",
            "channel",
            "fmin",
            "fmax",
            "start",
            "end",
            "direction",
            "erds_percent",
        ],
    )
    mne.time_frequency.write_tfrs(
        RESULTS_DIR / "power-tfr.h5", [c.power for c in conditions], overwrite=True
    )
    figures = {
        "tfr_maps.png": _plot_tfr_maps(overview, title),
        "band_courses.png": _plot_band_courses(conditions, f"sub-{subject}"),
        "significance.png": _plot_significance(
            courses, intervals, overview_trials.times, title
        ),
        "topomaps.png": _plot_topomaps(overview, overview_iaf, title),
        "effects_by_difficulty.png": _plot_effects(rows, f"sub-{subject}"),
    }
    for name, fig in figures.items():
        fig.savefig(RESULTS_DIR / name, dpi=200)
    print(f"Saved results to {RESULTS_DIR}")

    if debug:
        plt.show(block=True)
    plt.close("all")
    return conditions
