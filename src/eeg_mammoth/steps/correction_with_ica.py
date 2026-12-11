import matplotlib.pyplot as plt
import mne
from matplotlib.figure import Figure
from mne.preprocessing import ICA
from mne_icalabel import label_components


def run_correction_with_ica(
    raw: mne.io.BaseRaw, *, debug: bool = False
) -> mne.io.BaseRaw:
    raw.filter(l_freq=1, h_freq=40)
    if debug:
        plt.ion()
        raw.plot(
            use_opengl=True, theme="light", block=False, title="Raw EEG data before ICA"
        )

    # ICLabel expects the signal to be filtered from 1-100 Hz
    # See: https://mne.tools/mne-icalabel/stable/generated/examples/00_iclabel.html
    filt_raw = raw.copy().filter(l_freq=1.0, h_freq=100.0)
    filt_raw = filt_raw.set_eeg_reference("average")

    # The extended infomax ICA algorithm is required for ICLabel
    ica = ICA(
        n_components=15,
        max_iter="auto",
        method="infomax",
        rng=830834217,
        fit_params={"extended": True},
    )
    ica.fit(filt_raw)
    print(ica)

    explained_var_ratio = ica.get_explained_variance_ratio(filt_raw)["eeg"]
    print(f"Fraction of variance explained by all components: {explained_var_ratio}")

    ic_labels = label_components(filt_raw, ica, method="iclabel")
    labels = ic_labels["labels"]
    for i, label in enumerate(labels):
        print(f"Component {i}: {label}")

    if debug:
        # Add add labels from ICLabel to component names so that they show up in the plots
        ica._ica_names = [
            f"{name} {label}"
            for name, label in zip(ica._ica_names, labels, strict=True)
        ]
        ica.plot_components()
        ica.plot_sources(raw, theme="light", block=False)
        ica.plot_properties(raw, picks=[0, 1, 2, 3, 4], verbose=False)

    exclude_idx = [
        idx for idx, label in enumerate(labels) if label not in ["brain", "other"]
    ]
    print(f"Excluding these ICA components: {exclude_idx}")

    ica.apply(raw, exclude=exclude_idx)

    if debug:
        raw.plot(
            use_opengl=True,
            theme="light",
            block=False,
            title="Raw EEG data after ICA-based artifact correction",
        )
        plt.show(block=True)

    return raw
