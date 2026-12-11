import mne

from eeg_mammoth.config import filter_h_freq, filter_l_freq


def run_filter_interpolate_average(
    raw: mne.io.BaseRaw, *, debug: bool = False
) -> mne.io.BaseRaw:
    if debug:
        raw.plot(
            block=False,
            title="EEG after ICA correction, before filtering and interpolation",
        )

    # Final band-pass filter
    raw.filter(l_freq=filter_l_freq, h_freq=filter_h_freq)

    # Spherical interpolation of bad channels (if any)
    if raw.info["bads"]:
        raw.interpolate_bads(reset_bads=True)

    # Re-reference to common average reference
    raw.set_eeg_reference(ref_channels="average")

    if debug:
        raw.plot(
            block=True, title="EEG after filtering, interpolation, and rereferencing"
        )

    return raw
