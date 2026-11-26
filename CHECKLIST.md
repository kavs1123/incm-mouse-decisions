# Improvement checklist (started 27 Nov, ~04:00)

Status: `[x]` done · `[~]` in progress · `[ ]` to do. Times are when each item finished.

## Compute jobs (background)
- [~] No-lapse fits with the full likelihood (overnight chain: fit, 2 polish rounds, all figures)
- [ ] Save no-lapse results as a variant (`results/nolapse/`)
- [ ] **2.1** Lapse refit: all 3 models get a lapse parameter, 30 fits plus 2 polish rounds
      — code done 04:10 (`python run.py fit --refit --lapse`)
- [ ] **2.4** Model recovery: simulate from each fitted model (3 mice), refit all 3, confusion matrix
      — code done 04:15 (`python run.py recover`), runs after the lapse fits

## Analyses (`python run.py extras`; tested on no-lapse fits, final run on lapse fits)
- [~] **1.1** Trajectory speed vs evidence strength — code tested 04:13
- [~] **1.2** Slow errors: error-minus-correct RT per mouse, data vs each model — code tested 04:15
- [~] **1.3** Decode stimulus side and contrast strength, not only choice — testing
- [~] **1.4** Bridge test: reduced 1-D model vs full attractor; drift vs fitted DDM — code tested 04:15
- [~] **2.2** Group statistics: Wilcoxon on per-mouse ΔBIC, random-effects model selection — testing
- [ ] **2.3** Likelihood error bars: rescore each fit with 5 seeds (no refitting) — code written
- [~] **2.5** LCA vs MOs: trajectory, latency and decoder tests for the LCA too — testing
- [ ] **2.6** Parameter trade-offs: j_sens vs alpha profile, correlations, tau profile — code written
- [ ] **2.7** Correct the study notes and speech script against the final results

## Wrap-up
- [ ] Rerun every figure and table on the final (lapse) fits
- [ ] README: lapse, recovery, new analyses, updated run commands
- [ ] Commit

## Early findings (no-lapse fits; to confirm on the final fits)
- Mice errors are slower than correct choices in 9/10 mice (p = 0.004). DDM: ~0 ms; LCA and attractor
  reproduce slow errors.
- MOs choice signal does not rise faster with stronger evidence (ratio 0.89, p = 0.054); the attractor
  predicts it should (half-rise 95 vs 175 ms).
- Fitted attractors sit in the leaky regime (λ ≈ +7 to +10 /s; Lederberg ≈ 1). The linear 1-D
  reduction gets the choice direction right (r = 0.93) and its drift matches the fitted DDM's shape
  (ρ = 0.95), but it almost never decides: commitment is a nonlinear noise-driven escape, so the
  DDM equivalence only holds near λ ≈ 0.

## Not in this round (for later)
- Report (~8 pages) and slides
- Fast `run.py demo` for the live demo
- Zip package named with roll numbers
- README section separating reproduced results from our own work
