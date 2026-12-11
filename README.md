# EEG pipeline of team "Mammoth"

Context: https://www.s-ccs.de/course_EEG/course.html

## Paper & Dataset

- Paper: Zhozhikashvili et al. 2024, "Working memory processes and intrinsic motivation: An EEG study" – DOI: 10.1016/j.ijpsycho.2024.112355
- Dataset: https://openneuro.org/datasets/ds005095/versions/1.0.2

## Analysis Pipeline

| Step | Authors | Mammoth |
|---|---|---|
| Filter | Band-pass filter 1–40 Hz | 0.1–40 Hz (but keep separate copy for ICA with 1 Hz high-pass) |
| Bad Channels | Identify by visual inspection | Automate this using PyPREP |
| 50 Hz | Already filtered out | Same (none for ICA) |
| Artefacts | After ICA, ocular components identified and removed by hand | IC-Label |
| Interpolate missing/removed/invalid channels | Spherical interpolation | Same (or leave out if possible?) |
| Averaging | Probably mean (never specified) | Same |
| Spatial transformations | Re-reference to common average; apply CSD | Same |
| Epoch creation & trial selection | Add calculated event labels; epoching; retain correct responses; remove contaminated epochs | Subsep 1,2: Same, autoreject contaminated epochs |
| Baseline correction | −400 to −100 | BSL regression |
| Statistic | One-sample t-tests against zero, then FDR correction | Same |

## Running the project

```bash
# Clone the repository
git clone git@github.com:CodingMarco/eeg-mammoth.git

# Inside it, install the dependencies using uv
uv sync

# Show the available commands
uv run eeg-mammoth --help

# Run just the "download" step
uv run eeg-mammoth step download

# Run the "prep" step (or reuse its checkpoint if it exists)
# and save the result as a new checkpoint
uv run eeg-mammoth step prep

# Use cached prep checkpoint as input but force re-running the "ica" step,
# even if its checkpoint already exists
uv run eeg-mammoth step ica --force
```

## Adding a step

- Add the actual step in `src/eeg_mammoth/steps/`.
- Add a CLI handler in `src/eeg_mammoth/__init__.py` (copy & modify an existing one)
