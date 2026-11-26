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
| 4. Fit models | `python run.py fit` | ~1 h (6 cores) | `results/tables/fits.csv` |
| 5. Model comparison | `python run.py evaluate` | ~3 min | `part3_*.png`, `model_comparison.csv`, `ks_tests.csv`, `fitted_params.csv` |
| 6. Neural benchmark | `python run.py neural` | ~2 min | `part4_*.png`, `choice_latency.csv`, `trajectory_dtw.csv`, `bridge.csv` |
| 7. Lesions + decoders | `python run.py lesions` | ~5 min | `part5_*.png`, `lesion_*.csv`, `zero_contrast.csv`, `decoders.csv` |
| Everything after fitting | `python run.py all` | ~10 min | all figures and tables |
| Tests | `python -m pytest -q` | ~5 s | |

`python run.py --help` lists every command. `fit` takes `--mice Cori,Hench` to fit a subset and
`--workers N` to set parallelism (each worker needs ~200 MB of RAM).

**For a live demo**, skip the hour-long fit: the fitted parameters are committed in
`results/tables/fits.csv`, so `python run.py all` regenerates every result from them.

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

## Fitting and evaluation (Part 3)

[decision/fitting.py](decision/fitting.py). Every model is fitted to each mouse separately (10 mice)
with the same objective, so log-likelihoods, AIC and BIC are directly comparable:

- **Likelihood:** for each of the 16 (c_L, c_R) pairs, each trial falls into one of 21 cells:
  left/right choice × the mouse's own RT deciles, or "no decision by 1.5 s" (a no-go, or a move
  after 1.5 s in the direction of the recorded choice). Early (< 100 ms), direction-mismatched and
  unmeasured moves are dropped (813 of 10,050 trials). Model cell probabilities come from 1,500
  simulated trials per pair, with +0.5 per cell so empty cells don't give log 0.
- **Why the no-decision cell:** a first version conditioned on the model deciding. Four fits then
  found a loophole: a model that almost never decides gets near-uniform cell probabilities and
  scores like a uniform guess, which beat some real fits. Counting no-decision trials closes this,
  and makes every model account for how often mice don't respond (about 35% of fitted trials).
  The DDM has no built-in way to stay at rest, so this part of the data favours models that do.
- **Optimiser:** differential evolution (SciPy), fixed seeds (common random numbers), 40
  generations. Simulated likelihoods are not smooth, so gradient methods are unreliable.
- **Scoring:** the best parameters are re-scored with 20,000 fresh simulated trials per pair.
  BIC = k ln n − 2 LL with n = the mouse's valid trials.
- **Refinement:** every DE result is refined twice with Nelder-Mead (`python run.py polish`, then
  `--step 0.2`), at 3,000 simulated trials per pair, and kept only if its re-scored likelihood
  improves.
- **Checks:** two-sample KS tests on correct and error RT distributions (data vs 10× simulated
  trials).

## Neural benchmark and bridge (Part 4)

[decision/neural.py](decision/neural.py), [decision/bridge.py](decision/bridge.py).

- **MOs trajectories:** 11–12 sessions with ≥ 20 MOs units form a pseudo-population. Correct
  trials are averaged by choice (L/R) × evidence (weak |Δc| ≤ 0.25, strong ≥ 0.5), smoothed
  (20 ms), soft-normalised (rate / (range + 5)) and reduced with PCA. The choice axis is the
  L − R mean difference over 100–300 ms.
- **Model trajectories:** each session's valid trials are re-run through its mouse's fitted
  attractor, and (u_L, u_R) is averaged the same way. Procrustes alignment gives a disparity
  (0 = identical shape); the split-half disparity of the data itself is the noise ceiling.
  DTW measures per-condition distances after alignment.
- **Choice latency:** the first time the L-vs-R population distance beats a shuffled-label null
  (p < 0.01, 500 shuffles, 3 consecutive 10 ms bins), using all valid trials including errors.
  The model gets the same test on Poisson spikes from as many simulated units as the session had,
  so both have comparable noise.
- **Bridge:** the reduction's λ is checked against λ measured from small perturbations of the
  full nonlinear network, then evaluated at each mouse's fitted operating point and compared
  with the LCA's leak − inhibition.

## Lesions and decoders (Part 5)

[decision/lesions.py](decision/lesions.py), [decision/decoders.py](decision/decoders.py).
Each mouse's fitted attractor is perturbed: w_inh × (1 … 0), w_rec × (0.7 … 1.3),
σ × (0.25 … 2), plus the zero-contrast (0, 0) condition, whose no-go rate and side bias were not
fitted. Sliding-window logistic-regression decoders (50 ms windows, 5-fold CV) predict choice
from real MOs spikes and from model spikes. They are used only to compare model and data.

## Changes from the proposal

| Proposal | Implemented | Why |
|---|---|---|
| Rates in Hz with w_rec ≈ 1.2–1.8 | Normalised rates u = r / 60 Hz; 30 Hz threshold = 0.5 | The proposed weights only make sense on a normalised scale |
| White noise ξ inside Φ | Ornstein-Uhlenbeck noise, τ = 20 ms | White noise inside a nonlinearity has no proper dt → 0 limit; at 2 ms it is filtered out |
| Left- and right-preferring VISp ensembles | One contralateral drive, mirrored | Only the left hemisphere was recorded |
| `I = J (c + α r_VISp(t))` from t = 0 | Whole input switched on at the VISp half-max latency (45 ms) | Otherwise the model reacts 0 ms after the stimulus |
| PyDDM maximum likelihood | Same binned simulated likelihood for all models; PyDDM used to validate the DDM simulator | BIC is only comparable if every model uses the same likelihood |
| PCA and dPCA | PCA plus a targeted choice axis | Simpler, and enough for 4 conditions |
| Spike window −0.5 to 1.0 s | Data run to 2.0 s; analyses use −0.1 to 0.4 s (neural) and RT ≤ 1.5 s | Window covers the decision |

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
