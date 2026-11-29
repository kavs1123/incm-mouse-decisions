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
| 4. Fit models | `python run.py fit --lapse --workers 10` | ~4–5 h | `results/tables/fits.csv` |
| 5. Refine fits | `python run.py polish`, then `python run.py polish --step 0.2` | ~40 min each | updates `fits.csv` |
| 6. Model comparison | `python run.py evaluate` | ~3 min | `part3_*.png`, `model_comparison.csv`, `ks_tests.csv`, `fitted_params.csv` |
| 7. Neural benchmark | `python run.py neural` | ~2 min | `part4_*.png`, `choice_latency.csv`, `trajectory_dtw.csv`, `bridge.csv` |
| 8. Lesions + decoders | `python run.py lesions` | ~5 min | `part5_*.png`, `lesion_*.csv`, `zero_contrast.csv`, `decoders.csv` |
| 9. Follow-up analyses | `python run.py extras` | ~15 min | `extra_*.png`, `group_stats_*.csv`, `likelihood_noise*.csv`, `slow_errors.csv`, `trajectory_speed.csv`, `decoding_*.csv`, `neural_models.csv`, `bridge_reduced.csv`, `param_correlations.csv`, `profiles.csv`, `extras_summary.json` |
| 10. Model recovery | `python run.py recover` | ~3–4 h | `extra_model_recovery.png`, `recovery_*.csv` |
| Steps 6–8 together | `python run.py all` | ~10 min | Part 1–5 figures and tables |
| Tests | `python -m pytest -q` | ~30 s | |

`python run.py --help` lists every command. Useful options:

- `fit`: `--lapse` adds the lapse parameter (used for the main results), `--mice Cori,Hench` fits a
  subset, `--table name.csv` writes to another file, `--refit` starts over. Fits are saved as they
  finish, so rerunning `fit` resumes after a crash.
- `polish`: `--table name.csv`, `--step` (first Nelder-Mead step as a fraction of each range).
- `extras`: `--only group,noise,errors,speed,decoding,neural,bridge,identifiability` runs a subset.
- `--workers N` sets parallelism for `fit`, `polish`, `extras` and `recover` (each worker needs
  ~200 MB of RAM).

**For a live demo**, skip the fitting: the fitted parameters are committed in
`results/tables/fits.csv`, so `python run.py all` (~10 min) or `python run.py extras --only errors`
(~2 min) regenerates results from them.

**Result variants:** `results/` holds the main results (models with a lapse parameter).
`results/nolapse/` holds the same analyses without a lapse parameter, fitted from
`results/tables/fits_nolapse.csv`. `results/tables/fits_conditional_likelihood.csv` keeps the first,
flawed fits (decided-trials-only likelihood) for reference.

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
- **Lapse parameter (main results):** mice skip ~20% of trials even at full contrast, which looks
  like disengagement rather than weak evidence. Every model therefore gets one extra parameter,
  the lapse probability λ: with probability λ a trial is a no-decision, otherwise the model runs as
  normal. It is mixed into the cell probabilities analytically (`P' = (1 − λ) P + λ·[no-decision]`).
  Results without it are kept in `results/nolapse/`: there, omissions can only come from each
  model's own dynamics, which the attractor and LCA can produce and the DDM cannot.
- **Optimiser:** differential evolution (SciPy), fixed seeds (common random numbers), 40
  generations. Simulated likelihoods are not smooth, so gradient methods are unreliable.
- **Scoring:** the best parameters are re-scored with 20,000 fresh simulated trials per pair.
  BIC = k ln n − 2 LL with n = the mouse's valid trials.
- **Refinement:** every DE result is refined twice with Nelder-Mead (`python run.py polish`, then
  `--step 0.2`), at 3,000 simulated trials per pair, and kept only if its re-scored likelihood
  improves.
- **Checks:** two-sample KS tests on correct and error RT distributions (data vs 10× simulated
  trials).
- **Group statistics** (`extras`): Wilcoxon signed-rank tests on per-mouse ΔBIC, and random-effects
  Bayesian model selection (Stephan et al. 2009; Rigoux et al. 2014) with log evidence ≈ −BIC/2,
  reporting expected model frequencies and (protected) exceedance probabilities.
- **Simulation noise** (`extras`): each final fit is re-scored with 5 independent simulation seeds
  (no refitting); the spread gives standard deviations for every log-likelihood and ΔBIC.
- **Model recovery** (`recover`): for the 3 mice with most trials, each fitted model simulates a
  synthetic dataset with the mouse's own trials; all three models are fitted to every dataset
  (DE with 30 generations, then one Nelder-Mead round) and BIC picks a winner. The confusion
  matrix shows whether the pipeline can tell the models apart at this data size. Datasets were
  generated from the lapse fits as they became available (attractor data from the DE fits, the rest
  after the first refinement round); they are saved in `results/recovery/`. Result: 9/9 datasets
  recovered their generating model (BIC margins 38–598).
- **Slow errors** (`extras`): per mouse, median error RT minus median correct RT, data vs each
  model's simulated trials.
- **Parameter trade-offs** (`extras`): Spearman correlations of attractor parameters across mice,
  a profile over α (with J_sens re-fitted) and over the fixed τ, for the two largest mice.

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
- **Bridge test** (`extras`): the reduced 1-D model (time-varying λ(t), drift and threshold from
  the linearisation, same noise) is simulated for every mouse and contrast pair and compared with
  the full network's choices, RTs and decision rates; its drift is compared with the fitted DDM's.
- **LCA vs MOs** (`extras`): the same trajectory (Procrustes, DTW) and latency tests are run on the
  fitted LCA, whose two accumulators are scaled so its threshold sits at 0.5 like the attractor's.
- **Trajectory speed** (`extras`): per session, the peak rate at which L and R trials separate on
  the choice axis, for strong vs weak evidence, in MOs and in both models.

## Lesions and decoders (Part 5)

[decision/lesions.py](decision/lesions.py), [decision/decoders.py](decision/decoders.py).
Each mouse's fitted attractor is perturbed: w_inh × (1 … 0), w_rec × (0.7 … 1.3),
σ × (0.25 … 2), plus the zero-contrast (0, 0) condition, whose no-go rate and side bias were not
fitted. Sliding-window logistic-regression decoders (50 ms windows, 5-fold CV, balanced accuracy
so chance is 0.5) predict choice, stimulus side and evidence strength from real MOs spikes and from
attractor and LCA spikes. They are used only to compare models with data.

## Modelling checklist: Wilson & Collins (2019)

We checked the pipeline against Wilson & Collins, "Ten simple rules for the computational modeling
of behavioral data" (eLife 8:e49547), the methods paper linked in the course project list.
`python run.py rigor` (~20 s) runs the checks that were not already part of the pipeline;
`--only multistart` and `--only ddmrecovery` add the two slower ones (~30–40 min each).
Results are in `results/tables/rigor_summary.json` and `results/figures/rigor_*.png`.

| Rule | What we do | Where |
|---|---|---|
| 1, 7. Model-independent analyses first | Psychometric, chronometric, slow errors, MOs latency | Part 1, `extras` |
| 2. Simple and competing models, not strawmen | DDM, LCA, attractor fitted with equal effort; stimulus-blind, uniform and saturated baselines | `rigor` (absolute fit) |
| 3. Simulate across parameters | Default simulations, phase planes, lesion sweeps | Parts 2, 5 |
| 4. Fitting pitfalls | +0.5 smoothing (no log 0); parameters at bounds audited; 10 random Nelder-Mead starts per model on one mouse | `rigor` |
| 5. Parameter recovery | True vs recovered for the 9 model-recovery fits; 20 known DDM parameter sets | `rigor` |
| 6. Model recovery | Confusion and inversion matrices under BIC and AIC | `recover`, `rigor` |
| 7. "Unimportant" parameters | Side bias and lapse in every model | `fitting.py` |
| 8. Validate the winner | Simulated behaviour vs data (Parts 3–5); average per-trial likelihood | `evaluate`, `rigor` |
| 9. Analyse the winner | Latent (u_L, u_R) trajectories vs MOs; fitted parameters vs individual behaviour | `neural`, `extras`, `rigor` |
| Reporting | Mice best fit per model, exceedance probabilities, parameter distributions and pairwise correlations, recovery, shared code | all |

Not done: cross-validation on held-out trials (would need every model refitted) and full
parameter recovery for the LCA and attractor (each fit takes 1–2 h).

Key outcomes:

- **Parameters at bounds:** non-decision time sits at its 50 ms floor in 5/10 DDM, 3/10 LCA and
  2/10 attractor fits. Report as a limitation: the models want shorter non-decision times.
- **Parameter recovery:** lapse, bias, non-decision time, gain/threshold and all DDM parameters
  recover within ~1–4% of their range. The attractor's `i0`, `w_rec`, `w_inh`, `alpha` and the
  LCA's `i0`, `leak`, `inhibition` do not (14–33% error), so values of these, and the bridge's λ
  which depends on `w_rec` and `w_inh`, should be interpreted with caution. Trade-offs among fitted
  values: LCA `i0`–`threshold` ρ = 0.93, attractor `alpha`–`j_sens` −0.84, `j_sens`–`lapse` −0.82.
- **DDM parameter recovery** (20 known sets in the fitted range, Hench's trials): true vs
  recovered r = 0.99 (lapse), 0.98 (z), 0.97 (a), 0.85 (ter), 0.83 (v_max, γ); recovered values are
  no more correlated with each other than the true ones (max |ρ| 0.35 vs 0.49).
- **Local optima** (10 random Nelder-Mead starts per model, Theiler): no start beat our
  DE + refinement fits (best random start 1.2, 6.4 and 12.8 LL worse for DDM, LCA and attractor;
  median starts 250–300 LL worse), so single local searches would have been unreliable.
- **Model recovery:** perfect confusion matrix under both BIC and AIC.
- **Absolute fit:** average per-trial likelihood 0.109 (attractor), 0.101 (LCA), 0.095 (DDM), vs
  0.087 for a stimulus-blind model and 0.155 for the saturated ceiling. The models capture 40%,
  29% and 23% of the structure a perfect description could.
- **Individual differences:** the attractor's lapse tracks how often each mouse skips easy trials
  (ρ = 0.93, p < 0.001; DDM 0.79; LCA 0.32, n.s.); bias parameters track side bias (ρ = 0.72–0.84).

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
| τ, θ_act, β_act listed as parameters | Fixed (τ = 80 ms, θ = 1.5, β = 0.25); 8 attractor parameters fitted | Keeps the attractor's parameter count close to the others; τ profile in `extras` |
| No disengagement mechanism | Lapse probability for every model | Mice skip ~20% of easy trials; see "Lapse parameter" |
| 10,000 trials per condition | 1,500 (fitting), 3,000 (refinement), 20,000 (scoring) | Fitting cost; scoring noise is measured explicitly |

## Layout

```
decision/
  config.py        paths, constants, preprocessing choices
  data.py          download, preprocessing, VISp drive, behavioural summaries
  models.py        DDM, LCA and attractor simulators (Numba)
  dynamics.py      attractor fixed points and linearisation
  bridge.py        slow-manifold reduction (lambda, effective drift)
  fitting.py       likelihood, differential evolution, Nelder-Mead refinement
  evaluation.py    synthetic datasets, KS tests, behavioural curves
  neural.py        MOs pseudo-population, PCA, latency, model trajectories
  decoders.py      sliding-window decoders
  lesions.py       in-silico perturbations
  recovery.py      model recovery
  extras.py        follow-up analyses (group stats, noise, slow errors, speed, bridge test, ...)
  results.py       Part 3-5 tables and figures
  figures_*.py, plotting.py, system.py
tests/             pytest checks
run.py             command-line entry point for every step
data/              raw and processed data (not in git; recreate with run.py)
results/           main figures, tables and logs; results/nolapse/ = no-lapse variant
docs/              proposal, presentation and notes
CHECKLIST.md       progress on the final improvement round
```

## Acknowledgements

Data: Steinmetz et al. 2019 via Neuromatch Academy. Libraries: NumPy, SciPy, pandas, Matplotlib,
scikit-learn, Numba, PyDDM. AI assistance is disclosed in [AI_USAGE.md](AI_USAGE.md).
