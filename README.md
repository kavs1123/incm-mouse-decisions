# Bridging Sensation to Action

Recurrent attractor and evidence-accumulation models of visual decision-making in mouse cortex.
INCM 2026 course project. The full specification is in
[docs/proposal/v2_revised/project_proposal_revised.pdf](docs/proposal/v2_revised/project_proposal_revised.pdf).

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

## Running

Every step is a subcommand of `run.py`. Run them from the project root with the venv active.

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Get data | `python run.py download` | ~1 min | `data/raw/*.npz` (222 MB, checksums verified) |
| 2. Preprocess | `python run.py preprocess` | ~30 s | `data/processed/`, `results/figures/part1_*.png` |
| Redraw data figures | `python run.py figures` | ~5 s | `results/figures/part1_*.png` |
| Tests | `python -m pytest -q` | ~5 s | |

`python run.py --help` lists every command.

## Data

Steinmetz et al. (2019), *Distributed coding of choice, action and engagement across the mouse
brain*, Nature 576:266–273, as repackaged by Neuromatch Academy (OSF project `hygbm`, 3 files,
39 sessions, 10 mice). `run.py download` fetches the files and checks each SHA-256 before use,
because the files contain pickled objects.

Preprocessing choices (all set in [decision/config.py](decision/config.py)):

- **Trials:** active task trials only. Choice `+1` = left turn, `-1` = right, `0` = no-go.
- **Reaction time:** wheel-movement onset after the stimulus (`reaction_time[:, 0]`, ms). For the
  model fits, an RT is valid if the mouse moved, RT is 100–1500 ms, and the movement direction
  (`reaction_time[:, 1]`) matches the recorded choice.
- **Units:** kept if their pre-stimulus rate is at least 0.5 Hz. A session's VISp or MOs units are
  used if at least 20 pass.
- **Sensory drive:** only the left hemisphere was recorded. Left VISp tracks right-screen
  (contralateral) contrast and is nearly flat for the left (ipsilateral) screen
  (`results/figures/part1_visp_drive.png`). We therefore build one contrast-dependent drive
  `d(c, t)` from the contralateral response and mirror it: `I_L(t)` uses `d(c_L, t)` and
  `I_R(t)` uses `d(c_R, t)`. The drive is the square root of each unit's smoothed PSTH
  (20 ms Gaussian), averaged over units, minus the pre-stimulus baseline.

## Layout

```
decision/        project package (config, data, models, plotting)
tests/           pytest checks
run.py           command-line entry point for every step
data/            raw and processed data (not in git; recreate with run.py)
results/         figures and tables
docs/            proposal, presentation and notes
```

## Acknowledgements

Data: Steinmetz et al. 2019 via Neuromatch Academy. Libraries: NumPy, SciPy, pandas, Matplotlib,
scikit-learn, Numba, PyDDM. AI assistance is disclosed in [AI_USAGE.md](AI_USAGE.md).
