# EEG pipeline of team "Mammoth"

Context: https://www.s-ccs.de/course_EEG/course.html

## Paper & Dataset

- Paper: Zhozhikashvili et al. 2024, "Working memory processes and intrinsic motivation: An EEG study" – DOI: 10.1016/j.ijpsycho.2024.112355
- Dataset: https://openneuro.org/datasets/ds005095/versions/1.0.2

## Analysis Pipeline

| Step | Authors | Mammoth |
|---|---|---|
| Bad Channels | Identify by visual inspection | Automate this using PyPREP |
| 50 Hz | Already filtered out | Filter out for ICA using PyPREP |
| Artefacts | After ICA, ocular components identified and removed by hand | IC-Label, also remove muscle artefacts |
| Filter | Band-pass filter 1–40 Hz (before ICA) | Same, but after ICA (0.1 Hz as lower edge leaves too much baseline drift for AutoReject) |
| Interpolate missing/removed/invalid channels | Spherical interpolation | Same |
| Averaging | Average of all channels | Same |
| Epoch creation & trial selection | Extract stimulus-locked epochs; retain correct responses; visually reject contaminated epochs | Epoch from -0.4 to 6.0 s, label retention (1.5 s) and retrieval (3.5 s), select correct responses, and use AutoReject to repair channels and drop contaminated epochs |
| Spatial transformations | Re-reference to common average; apply CSD | Same |
| Time–frequency | Multitaper, 1–40 Hz, cycles = frequency / 2, 10 s epochs | Same, but 6.4 s epochs with 0.5 s mirror padding |
| Baseline correction | Percent change from −400 to −100 ms | Same for now; BSL regression planned |
| Statistic | One-sample t-tests against zero with FDR correction (to select time windows) and linear mixed models for the hypotheses | Same |

## Running the project

```bash
# Clone the repository
git clone git@github.com:CodingMarco/eeg-mammoth.git

# Inside it, install the dependencies using uv
uv sync

# Show the available commands
uv run eeg-mammoth --help

# Run the whole pipeline
uv run eeg-mammoth run

# Run just the "download" step
uv run eeg-mammoth step download

# Re-run the "prep" step and save its checkpoint
uv run eeg-mammoth step prep

# Re-run the "ica" step, reusing the prep checkpoint if it exists
uv run eeg-mammoth step ica

# Re-run ICA with interactive debug plots
uv run eeg-mammoth step ica --debug
```

## Adding a step

- Add the actual step in `src/eeg_mammoth/steps/`.
- Add a CLI handler in `src/eeg_mammoth/__init__.py` (copy & modify an existing one)
    - Implement a `_run_<step_name>` function taking the same `force` and `debug` arguments as the existing ones
        - Give the step a string to use for the checkpoint name
        - In the lambda passed, call the actual step function and pass the output of the previous step as argument (use `_run_<prevoius_step_name>` here as this uses the cached checkpoint if available and further calls its previous step)
    - Add a step parser in `_add_step_command()` and wire your `_run_<step_name>` function as handler


## Explantion how the pipeline with caching works
The "top-level" (=last) step to execute is given via CLI (or, when the `run` command is used, the last step of the pipeline implemented is used).
If the step is given via CLI, we assume that it should be re-run, no matter if it was cached before.
Starting with the top-level step, each step runs its processing function and passes the output of the previous step as input.
All steps below the top-level step either return their cached checkpoint or run their processing if it doesn't exist.
This happens kind of recursively until we either reach the download step or a step returns its cached checkpoint.
