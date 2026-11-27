# Improvement checklist (started 27 Nov, ~04:00)

Status: `[x]` done · `[~]` in progress · `[ ]` to do. Times are when each item finished.

## Compute jobs (background)
- [x] No-lapse fits with the full likelihood — done 05:50 (fits, 2 polish rounds, all figures)
- [x] Save no-lapse results as a variant (`results/nolapse/`, incl. all follow-up analyses) — 06:05
- [~] **2.1** Lapse refit → `results/tables/fits_lapse.csv`: all 30 DE fits done 08:09; polish rounds
      running (ETA ~09:30). Before refinement: attractor best in 8/10 mice, LCA 2, DDM 0
      (total BIC 42,601 / 43,501 / 43,870). Lapse rates: DDM 0.24–0.41, attractor 0.11–0.30.
- [x] README: lapse, recovery, follow-up analyses, variants, layout — 06:07
- [~] **2.4** Model recovery (Lederberg, Hench, Richards × 3 generators × 3 fitted models = 27 fits),
      started early on idle cores from DE lapse fits (before refinement):
      - batch 1 done 07:22: attractor data → attractor wins for Lederberg (BIC 8017 vs LCA 8615,
        DDM 8954) and Hench (5710 vs 5871, 5995)
      - batch 2 done 08:42: Richards attractor data → attractor (4605 vs LCA 4651, DDM 4727);
        LCA data → LCA wins for Lederberg (8862 vs 8930, 9493) and Hench (6013 vs 6081, 6288)
      - 5/5 datasets so far recover their true model
      - batch 3 running (08:42): DDM data (3 mice) + Richards LCA data, generated from round-1-refined fits

## Analyses (`python run.py extras`) — all tested on the no-lapse fits; final run on lapse fits
- [~] **1.1** Trajectory speed vs evidence strength — tested 04:13
- [~] **1.2** Slow errors, data vs each model — tested 04:15
- [~] **1.3** Decode stimulus side and contrast strength — tested 04:18 (fixed: balanced accuracy)
- [~] **1.4** Bridge test: reduced 1-D model vs full attractor; drift vs fitted DDM — tested 04:15
- [~] **2.2** Group statistics: Wilcoxon + random-effects model selection — tested 04:18
- [~] **2.3** Likelihood error bars (5 seeds, no refitting) — tested 04:29
- [~] **2.5** LCA vs MOs (trajectory shape, latency, decoders) — tested 04:18
- [~] **2.6** Parameter trade-offs (correlations, alpha and tau profiles) — tested 04:29
- [ ] **2.7** Correct the study notes and speech script against the final results

## Wrap-up
- [ ] Rerun every figure and table on the final (lapse) fits
- [ ] README: lapse, recovery, new analyses, updated run commands
- [ ] Commit

## No-lapse variant: model comparison (results/nolapse/)
- LCA best in 8/10 mice (LCA vs attractor Wilcoxon p = 0.037; protected exceedance p = 0.93);
  DDM worst in all 10 (p = 0.002); simulation-noise SD of summed ΔBIC ≈ 25–30.

## Early findings (no-lapse fits; to confirm on the final fits)
- Slow errors: mice errors are slower than correct choices in 9/10 mice (p = 0.004). DDM ~0 ms;
  LCA and attractor reproduce slow errors.
- Trajectory speed: the MOs choice signal does not rise faster with stronger evidence (ratio 0.89,
  p = 0.054); the attractor predicts it should (half-rise 95 vs 175 ms).
- Bridge: fitted attractors sit in the leaky regime (λ ≈ +7 to +10 /s; Lederberg ≈ 1). The linear
  1-D reduction gets the choice direction right (r = 0.93) and its drift matches the fitted DDM's
  shape (ρ = 0.95), but almost never decides: commitment is a nonlinear noise-driven escape, so the
  DDM equivalence only holds near λ ≈ 0.
- Decoding: choice and stimulus side decodable from ~110 ms in MOs, 90–110 ms in both models;
  evidence strength is not decodable in data or models.
- LCA vs MOs: the attractor's trajectories match MOs better (Procrustes 0.19 vs 0.28; split-half
  ceiling 0.04). Both models' choice signals start ~20 ms early (65 vs 85 ms, p < 0.05).
- Likelihood noise: total ΔBIC SD ≈ 26 against differences of 900–7000; no mouse's ranking is in doubt.
- Trade-offs: across mice j_sens correlates with alpha (−0.71) and bias (−0.78). Within a mouse alpha
  is identifiable (profiles differ by 100+ LL); Lederberg prefers α ≈ 0, Hench α ≈ 1.5.

## Not in this round (for later)
- Report (~8 pages) and slides
- Fast `run.py demo` for the live demo
- Zip package named with roll numbers
- README section separating reproduced results from our own work
