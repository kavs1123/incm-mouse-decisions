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
| 3. Simulators | `python run.py models` | ~30 s | `results/figures/part2_*.png` |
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

## Models

All three simulators use Euler-Maruyama with dt = 1 ms ([decision/models.py](decision/models.py),
compiled with Numba). Choices are +1 left, -1 right; a trial that reaches no bound by 1.5 s is a
no-go.

- **DDM:** `dy = v dt + dW`, bounds at ±a, start `z·a`, drift `v = v_max tanh(γ (c_L − c_R))`.
  Noise is fixed at 1 to set the scale. Checked against PyDDM's Fokker-Planck solution
  (`part2_ddm_check.png`) and the closed-form choice probability and mean decision time (tests).
- **LCA:** two accumulators with leak `k`, mutual inhibition `β`, floor at 0, noise 1. Input
  `I_i(t) = i0 + gain · d(c_i, t)` uses the VISp drive.
- **Attractor:** two rate pools on a normalised scale `u = r / r_max` (r_max = 60 Hz, so the 30 Hz
  threshold is u = 0.5), with sigmoid `F(x) = 1 / (1 + exp(−(x − θ)/β))`.
  `τ du_L/dt = −u_L + F(w_rec u_L − w_inh u_R + I_L(t) + i0 + η_L)`, where
  `I_L(t) = J_sens (c_L + α d(c_L, t))`. The proposal's weights are only meaningful on this
  normalised scale. Noise `η` is an Ornstein-Uhlenbeck current (τ_noise = 20 ms): white noise
  inside the sigmoid has no well-defined limit as dt → 0, and with Wong & Wang's 2 ms the
  80 ms membrane filter removes almost all of it.

[decision/dynamics.py](decision/dynamics.py) finds the noise-free fixed points and the
difference-mode rate `λ = (1 − F′(x*)(w_rec + w_inh)) / τ`. With the default parameters, λ > 0
(leaky, stable rest) at low input and λ < 0 (winner-take-all) above an input of about 0.62
(`part2_bifurcation.png`, `part2_phase_planes.png`). Default parameters are hand-set starting
points; Part 3 fits them to the data.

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
