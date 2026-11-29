# Improvement checklist (started 27 Nov, ~04:00)

Status: `[x]` done · `[~]` in progress · `[ ]` to do. Times are when each item finished.

## Compute jobs
- [x] No-lapse fits with the full likelihood (fit + 2 polish rounds + all figures) — 05:50
- [x] No-lapse variant saved with all follow-up analyses (`results/nolapse/`) — 06:05
- [x] **2.1** Lapse refit: 30 fits + 2 polish rounds — 09:02; now the main `fits.csv`
- [x] **2.4** Model recovery (Lederberg, Hench, Richards × 3 generators × 3 fitted models = 27 fits)
      — 09:59: 9/9 datasets recover their generating model (BIC margins 38–598)

## Analyses (`python run.py extras`) — final run on the lapse fits 09:12
- [x] **1.1** Trajectory speed vs evidence strength
- [x] **1.2** Slow errors, data vs each model
- [x] **1.3** Decode stimulus side and evidence strength (balanced accuracy)
- [x] **1.4** Bridge test: reduced 1-D model vs full attractor; drift vs fitted DDM
- [x] **2.2** Group statistics: Wilcoxon + random-effects model selection
- [x] **2.3** Likelihood error bars (5 seeds, no refitting)
- [x] **2.5** LCA vs MOs (trajectory shape, latency, decoders)
- [x] **2.6** Parameter trade-offs (correlations, alpha and tau profiles)
- [x] **2.7** Study notes and speech script corrected — 09:20; recovery answer (Q9) added 10:02

## Wrap-up
- [x] All Part 1–5 figures and tables rebuilt on the lapse fits — 09:12
- [x] README: lapse, recovery, follow-up analyses, variants, layout — 06:07
- [x] Commit — main results 09:22, recovery results 10:03

## Main results (lapse fits)
- **Model comparison:** attractor best in 8/10 mice. Attractor vs DDM: 10/10 mice, Wilcoxon
  p = 0.002, ΔBIC −1300 (noise SD 16). Attractor vs LCA: 8/10, p = 0.027, ΔBIC −923 (SD 17).
  LCA vs DDM: 7/10, p = 0.19 (not significant). Protected exceedance probability: attractor 0.94.
- **Without lapse** (`results/nolapse/`): LCA best in 8/10 (p = 0.037 vs attractor), DDM worst in all 10.
- **Slow errors:** mice 202 ms; LCA 172 ms (matches, p = 0.32); attractor 42 ms (p = 0.02); DDM 6 ms.
- **MOs:** choice divergence 85 ms (decoders 110 ms); models ~65 ms (too early, p < 0.03).
  Trajectory shape: attractor 0.21 vs LCA 0.27 Procrustes (split-half ceiling 0.04).
- **Trajectory speed:** MOs shows no speed-up with stronger evidence (ratio 0.89, p = 0.054);
  attractor trends the other way (1.31, p = 0.054); LCA 0.92.
- **Bridge:** 9/10 fitted circuits are leaky at 0.5 vs 0.5 contrast (λ = +4.5 to +10 /s), Lederberg
  unstable (−6). Reduced model: choices r = 0.98, RT r = 0.69, decision rate off by 0.68; drift vs
  fitted DDM ρ = 0.96. LCA leak − inhibition does not track attractor λ.
- **Lesions:** inhibition knockdown → co-activation 0.2% → 26%, easy-trial errors 4.9% → 9.3%,
  no-go 34% → 28% (down), RTs faster. More noise → accuracy 100% → 67%.
- **Decoding:** choice and stimulus side from ~110 ms in MOs and attractor (LCA 90 ms); evidence
  strength not decodable from MOs.
- **Trade-offs:** across mice j_sens correlates with alpha (−0.71) and bias (−0.78); within a mouse
  alpha is identifiable (profiles differ by 100+ LL).
- **Likelihood noise:** no mouse's attractor-vs-DDM or attractor-vs-LCA ranking is within noise.
- **Model recovery:** perfect 3 × 3 confusion matrix on 9 datasets; LCA hardest to identify (margins 38–68).

## Not in this round (for later)
- Report (~8 pages) and slides
- Fast `run.py demo` for the live demo
- Zip package named with roll numbers
- README section separating reproduced results from our own work

## Wilson & Collins (2019) round — 29 Nov
- [x] Parameter audit (bounds, distributions, pairwise correlations), parameter recovery from recovery fits,
      AIC confusion + inversion matrix, absolute fit vs baselines, individual differences — 20:15
- [x] Multi-start local-optima check (10 starts × 3 models, Theiler): no start beats our fits — 20:49
- [x] DDM parameter recovery (20 known sets): r = 0.83–0.99 — 21:01
- [x] README section and study-guide Q13
