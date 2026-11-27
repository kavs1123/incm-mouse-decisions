# Complete Intuitive Guide: All Models & Metrics Explained Simply

**Project:** Bridging Sensation to Action: Recurrent Attractor and Evidence Accumulation Models of Visual Decision-Making in Mouse Cortex  
**Author:** Kavish Kapoor (Roll Number: 2022101074)  
**Target:** INCM 2026 Presentation & Defense  

> **Updated after implementation (27 Nov 2026).** Claims that the results did not support are
> corrected in place (marked *Updated*). Final numbers are summarised at the top of
> `COMPLETE_STUDY_GUIDE.md`, and every method change is in the project `README.md`.

---

## The Master Blueprint: How Everything Fits Together

Before looking at equations, here is the whole project in one simple picture:

```
                  REAL WORLD (Steinmetz 2019 Dataset)
                 ======================================
               Left Screen (c_L)       Right Screen (c_R)
                       \                      /
                        ▼                    ▼
                    Primary Visual Cortex (VISp)
                     [Extract real spike rates]
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
                 ▼                               ▼
    [NEURAL CIRCUIT LEVEL]              [COGNITIVE PSYCHOLOGY LEVEL]
   Recurrent Attractor Network              Evidence Accumulators
   (Secondary Motor Cortex: MOs)        (Classic DDM  vs.  2D LCA)
   Two competing neural pools           One drifting      Two leaky
   with self-excitation and             particle          competing buckets
   cross-inhibition                     toward a bound    toward a bound
                 │                               │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                     [THE MATHEMATICAL BRIDGE]
                  Slow-Manifold Reduction Formula
           Maps circuit weights (w_rec, w_inh, tau) directly
           onto cognitive diffusion parameters (drift, leak, lambda)
                                 │
                                 ▼
                    [VALIDATION & METRICS]
   ─────────────────────────────────────────────────────────────
   Neural Metric:         Cognitive Metric:      Model Selection:
   Dynamic Time Warping   KS-Test on Reaction    BIC & AIC
   (DTW) against MOs      Time histograms        (Which model fits
   PCA trajectories       (Simulated vs. Real)   best without overfitting?)
                                 │
                                 ▼
                    [IN-SILICO PERTURBATIONS]
            Knock down inhibition (w_inh -> 0) in code to
            see if it reproduces mouse mistakes, lapses, & timeouts
```

*Updated:* knockdown reproduced mistakes (easy-trial errors doubled), not timeouts (no-go trials went down).

---

## Part 1: The Models (Explained from Scratch)

---

### Model 1: The Biophysical Recurrent Attractor Network (Neural Level)

#### 1. What is it in plain English?
Imagine **two sumo wrestlers** in a ring:
* **Wrestler L** wants the mouse to steer Left.
* **Wrestler R** wants the mouse to steer Right.
* Each wrestler has energy boosters (they cheer themselves on: **recurrent self-excitation** $w_{\text{rec}}$).
* Each wrestler actively pushes the other wrestler down (**mutual cross-inhibition** $w_{\text{inh}}$).
* Because they push each other down harder than they cheer themselves on ($w_{\text{inh}} > w_{\text{rec}}$), **both wrestlers cannot stand upright at the same time**. 
* Eventually, one wrestler knocks the other down and stands alone in victory. That moment of victory is the **decision commitment**.

#### 2. The Equations & What Each Symbol Means
$$\tau \frac{dr_L(t)}{dt} = -r_L(t) + \Phi\left( w_{\text{rec}} r_L(t) - w_{\text{inh}} r_R(t) + I_L^{\text{sensory}}(t) + I_0 + \xi_L(t) \right)$$

$$\tau \frac{dr_R(t)}{dt} = -r_R(t) + \Phi\left( w_{\text{rec}} r_R(t) - w_{\text{inh}} r_L(t) + I_R^{\text{sensory}}(t) + I_0 + \xi_R(t) \right)$$

| Symbol | Name | Everyday Meaning |
| :--- | :--- | :--- |
| $r_L(t), r_R(t)$ | Firing Rates (Hz) | How fast Pool $L$ and Pool $R$ are firing spikes right now. |
| $\tau$ ($50\text{--}100\text{ ms}$) | Time Constant | How sluggish the network is. Governed by slow NMDA synapses. |
| $-r_L(t)$ | Leak / Decay | If you turn off all inputs, the activity fades away to zero. |
| $w_{\text{rec}}$ ($1.2\text{--}1.8$) | Self-Excitation | "Memory". Pool $L$ excites itself so it doesn't forget evidence. |
| $w_{\text{inh}}$ ($1.6\text{--}2.4$) | Mutual Inhibition | "Competition". Pool $L$ suppresses Pool $R$ via GABA interneurons. |
| $I_0$ ($0.2\text{--}0.5$) | Spontaneous Drive | Ambient brain chatter keeping the neurons awake and ready. |
| $\xi(t)$ | Gaussian Noise | Random thermal jitter in synapses. Causes trial-to-trial variability. |
| $I_L^{\text{sensory}}(t)$ | Visual Drive | The kick from visual cortex: $J_{\text{sens}}[c_L + \alpha \bar{r}_{\text{VISp}}(t)]$. |
| $\Phi(x)$ | Activation Function | S-shaped curve (sigmoid) converting synaptic input current into firing rate (0 to 60 Hz). |

#### 3. How does it make a decision?
* When either $r_L(t)$ or $r_R(t)$ crosses **$30\text{ Hz}$** ($R_{\text{thresh}}$), a motor command is triggered!
* The total reaction time is:
  $$T_{\text{reaction}} = t_{\text{thresh}} + T_{\text{nd}}$$
  ($T_{\text{nd}} \approx 130\text{ ms}$ is "non-decision time" for the physical arm muscles to turn the wheel).

#### 4. Why is it useful & Where it integrates?
* **Why useful:** It is a **biophysically realistic mechanism**. It shows one way biological synapses could create a choice, and makes predictions we can test against MOs recordings.
* **Where it integrates:** It models the **Secondary Motor Cortex ($\texttt{MOs}$)** and produces synthetic neural firing rates that we test against real Neuropixels recordings.

---

### Model 2A: The Classic Drift Diffusion Model (DDM - Cognitive Level)

#### 1. What is it in plain English?
Imagine a **drunk walker on a narrow bridge between two cliffs**:
* Cliff on the Left ($+a$): "Choose Left".
* Cliff on the Right ($-a$): "Choose Right".
* If visual contrast on the left is higher ($c_L > c_R$), a strong wind blows the walker toward the left cliff.
* The walker stumbles randomly (noise), but the wind carries them toward the edge.
* The moment the walker steps off the cliff, the choice is made! The time taken to reach the edge is the **reaction time**.

#### 2. The Equation
$$dy(t) = v(\Delta c) \, dt + \sigma_{\text{diff}} \, dW(t)$$

* $y(t)$: The 1-dimensional decision variable ($y = \text{Evidence for Left} - \text{Evidence for Right}$).
* $v(\Delta c)$: The **drift rate** (wind speed). If contrast difference $\Delta c = c_L - c_R$ is large, $v$ is huge and the choice is fast and accurate.
* $dW(t)$: Brownian motion (random white noise).
* Boundaries: $+a$ (choose Left) and $-a$ (choose Right).

#### 3. Why is it useful & Where it integrates?
* **Why useful:** The DDM has been the gold standard in cognitive psychology since 1978. It gives clean, closed-form mathematical equations for reaction times.
* **Where it integrates:** It acts as the **classical baseline model** that we fit to mouse behavior. *Updated:* it is fitted with the same simulated likelihood as the other two models; `PyDDM` is only used to check that our DDM simulator is correct.

---

### Model 2B: The Leaky Competing Accumulator (LCA - Cognitive Level)

#### 1. What is it in plain English?
Imagine **two buckets being filled with water**:
* **Bucket L** gets water at rate $I_L$ (left visual contrast).
* **Bucket R** gets water at rate $I_R$ (right visual contrast).
* But these are **not** ordinary buckets:
  1. **They have holes in the bottom (Leak $k$):** Water continuously leaks out. If input stops, they empty.
  2. **They have pipes connecting them (Mutual Competition $\beta$):** As Bucket L fills up, it squirts water out of Bucket R!
* Whichever bucket overflows first ($x \ge z_{\text{thresh}}$) wins the decision!

#### 2. The Equations
$$dx_L = \left( I_L(t) - \underbrace{k \, x_L}_{\text{leak}} - \underbrace{\beta \, x_R}_{\text{inhibition}} \right) dt + \sigma \, dW_L, \quad x_L \ge 0$$
$$dx_R = \left( I_R(t) - \underbrace{k \, x_R}_{\text{leak}} - \underbrace{\beta \, x_L}_{\text{inhibition}} \right) dt + \sigma \, dW_R, \quad x_R \ge 0$$

#### 3. Why is it useful & Where it integrates?
* **Why useful:** The classic DDM assumes infinite memory (zero leak) and collapses everything into 1 dimension. Real biology has separate channels that leak and compete. The LCA is a **2D bridge between pure psychology and neural circuits**.
* **Where it integrates:** We formally compare LCA against DDM using BIC (Bayesian Information Criterion) to see if leak and competition statistically improve fits to mouse behavior.

---

### Model 3: The Mathematical Bridge (Slow Manifold Reduction)

#### 1. What is it in plain English?
This is the theoretical heart of the project.
You have a complex, 2-dimensional biological neural network with non-linear equations ($r_L, r_R$).
And you have a simple 1-dimensional cognitive drift-diffusion equation ($y$).

**Question:** Are these two totally different models, or is one a hidden version of the other?
**Answer:** They are the same thing! When you mathematically "zoom out" of the 2-pool attractor network, the 2D network **collapses into the 1D Drift Diffusion Model!**

*Updated answer:* only near the symmetric fixed point and only when λ ≈ 0. Our fitted circuits are leaky (λ ≈ +4.5 to +10 /s), so decisions happen by noise pushing the state over a barrier into a choice attractor, which a linear 1-D model cannot do. The reduced model still predicts *which* way each circuit chooses (r = 0.98) and the shape of the DDM's drift (ρ = 0.96), but not *when* it decides.

#### 2. How the Math Works (In 3 Simple Steps)
1. **Change Coordinates:**
   * Total Network Activity (Fast Sum): $s(t) = r_L(t) + r_R(t)$
   * Decision Variable (Slow Difference): $y(t) = r_L(t) - r_R(t)$
2. **Fast vs. Slow:**
   Total excitation and total inhibition quickly cancel each other out. So $s(t)$ stabilizes in a few milliseconds to a steady value $s^*$. It freezes.
3. **The 1D Equation on the Slow Manifold:**
   Since $s(t)$ is frozen, only $y(t)$ moves. The equations simplify into:
   $$\frac{dy}{dt} \approx -\lambda y + v_{\text{eff}}(\Delta c) + \sqrt{2}\sigma \xi(t)$$

#### 3. The Master Bridge Formula
$$\lambda = \frac{1}{\tau} \left[ 1 - \Phi'(s^*) (w_{\text{rec}} + w_{\text{inh}}) \right]$$

Look at how circuit hardware controls cognitive behavior through $\lambda$:
* **If $w_{\text{rec}} + w_{\text{inh}} = \frac{1}{\Phi'(s^*)} \implies \lambda = 0$:**
  Decay is zero! $\frac{dy}{dt} = v_{\text{eff}} + \text{noise}$. **The biological brain becomes the perfect, lossless Drift Diffusion Model (DDM)!**
* **If $\lambda > 0$:** The network is leaky. It forgets early evidence (LCA regime).
* **If $\lambda < 0$:** The network is bistable. It snaps rapidly into one choice attractor.

---

## Part 2: The Empirical Targets (What are we trying to match?)

To know if our models are right, we compare them against three real-world targets from the Steinmetz mouse data:

### Target 1: The Psychometric Curve
* **What it is:** A graph with Contrast Difference ($\Delta c = c_L - c_R$) on the X-axis, and Probability of Choosing Left $P(\text{Left})$ on the Y-axis.
* **Shape:** A smooth S-curve (sigmoid).
  * When $c_L \gg c_R$: Mouse chooses Left nearly 100% of the time.
  * When $c_R \gg c_L$: Mouse chooses Left nearly 0% of the time.
  * When $c_L = c_R$: Mouse chooses Left 50% of the time (random guess).
* **Use in project:** Both our attractor model and cognitive models must produce synthetic choice probabilities that match this curve.

### Target 2: The Chronometric Curve & Reaction Time (RT) Distributions
* **What it is:** A histogram of how long the mouse took to move the steering wheel.
* **Shape:** It is **not** a bell curve (Gaussian)! It is **right-skewed** (fast rise with a long heavy tail of slow trials).
* **Key feature:** Easy trials ($|\Delta c| = 1$) have fast, sharp RTs ($\sim 250\text{ ms}$). Difficult trials ($\Delta c = 0$) have much slower, widely dispersed RTs ($\sim 450\text{--}700\text{ ms}$).
* **Use in project:** Models must replicate both the mean reaction times and the right-skewed shape.

### Target 3: Neural Population Trajectories in $\texttt{MOs}$ (PCA State Space)
* **What it is:** Steinmetz recorded hundreds of neurons in $\texttt{MOs}$. If you plot their firing rates, it's a 300-dimensional mess.
* Using **PCA (Principal Component Analysis)**, we compress those 300 neurons into the top 3 axes (like finding the best camera angle).
* **What it looks like:** 
  * At $t = 0\text{ ms}$ (stimulus onset), the neural trajectory sits at the center.
  * Around $t \approx 100\text{ ms}$, the trajectory **bifurcates** (splits into two branches: one curving left for Left choices, one curving right for Right choices).
* **Use in project:** The simulated attractor model trajectories must diverge at the same time ($\sim 100\text{ ms}$) and follow the same geometric curvature.
* *Updated result:* MOs choice activity diverges at ~85 ms; the fitted models diverge at ~65 ms, about 20 ms too early. The attractor's trajectory shape matches MOs better than the LCA's (Procrustes disparity 0.21 vs 0.27, where the data's own split-half value is 0.04).

---

## Part 3: The Metrics & Analysis Tools (Explained Simply)

---

### Metric 1: Kolmogorov-Smirnov (KS) Test

#### What is it in plain English?
Imagine you have two piles of sand:
* Pile A: Real mouse reaction times.
* Pile B: Simulated reaction times from our computer model.

You want to know: **Did these two piles come from the exact same mountain?**
The **KS test** plots the cumulative distribution function (CDF) of both piles and measures the **maximum vertical distance ($D$)** between the two curves:
* If $D$ is tiny and $p > 0.05$: The simulated RTs are statistically indistinguishable from real mouse behavior!
* If $D$ is large and $p < 0.01$: The model failed to capture the true shape of reaction times.

#### Where it integrates:
We run two-sample KS tests on reaction time distributions for both **correct trials** and **error trials** to check whether our models generate realistic timing. *Updated:* with ~300–1,000 trials per mouse, KS rejects most fits (17/20 per model), so it is used to compare models, not to "prove" any of them right. The clearest timing difference is slow errors: mice make errors ~200 ms slower than correct choices; the LCA reproduces this (172 ms), the attractor partly (42 ms) and the DDM not at all (6 ms).

---

### Metric 2: Bayesian Information Criterion (BIC) & AIC

#### What is it in plain English?
Imagine two students submitting a project:
* Student 1 builds a model using **3 parameters** and gets 90% accuracy.
* Student 2 builds a model using **25 parameters** and gets 92% accuracy.

Who did a better job? Student 1! Student 2 is just "overfitting" by adding unnecessary knobs and levers.

**BIC is a mathematical referee (Occam's Razor):**
$$\text{BIC} = \underbrace{k \ln(N)}_{\text{Penalty for extra parameters}} - \underbrace{2 \ln(\hat{L})}_{\text{Reward for good fit}}$$

* **Lower BIC is better!**
* **LCA** has more parameters ($k, \beta$) than **DDM**.
* BIC tests whether adding leak and competition provides a *genuine* improvement in explaining mouse decisions, or if it is just unnecessary complexity.

#### Where it integrates:
In **Simulation Experiment 1**, we compare DDM vs. LCA vs. Attractor model using BIC to formally determine the winning cognitive model.

---

### Metric 3: Dynamic Time Warping (DTW)

#### What is it in plain English?
Imagine two singers singing the exact same melody, but Singer A holds the first note a little longer, while Singer B speeds up in the chorus.
If you compare them point-by-point in time, they won't line up.
**Dynamic Time Warping (DTW)** flexibly stretches and compresses the time axis to match up the peaks and valleys, measuring the true **geometric similarity** between two temporal trajectories.

#### Where it integrates:
* Real mouse brains might take $110\text{ ms}$ to initiate a turn, while our simulated circuit might take $95\text{ ms}$.
* We project both real $\texttt{MOs}$ neural spikes and simulated $(r_L, r_R)$ rates into PCA space.
* **DTW computes the trajectory error distance** between empirical and synthetic neural trajectories, proving our circuit reproduces real cortical dynamics.

---

### Metric 4: In-Silico Circuit Lesions (The Virtual Experiments)

#### What is it in plain English?
In a wet lab, a neuroscientist might inject a drug to disable GABAergic inhibitory interneurons in a living mouse. That is difficult, expensive, and invasive.
In our project, we can do this **in software ("in-silico")**:

1. **Inhibition Knockdown ($w_{\text{inh}} \to 0$):**
   * We turn down the cross-inhibition slider in our Python code.
   * **What happens:** The two pools stop fighting. Both Pool $L$ and Pool $R$ fire at the same time. The network experiences **indecision / co-activation**.
   * ~~**Biological match:** This perfectly explains mouse **"timeout" and "lapse" trials** where the mouse stares at the screen and fails to turn the steering wheel!~~
   * *Updated result:* co-activation does rise (0.2% → 26%), but no-go trials *fall* (34% → 28%) and easy-trial errors double (4.9% → 9.3%). Without competition, both pools climb and one still crosses threshold, so the mouse would make fast mistakes, not freeze.
2. **Excitation Titration ($w_{\text{rec}} \downarrow$):**
   * We weaken self-excitation.
   * **What happens:** The network becomes forgetful (leaky). It cannot sustain activity, leading to poor accuracy on faint contrast trials.
3. **Noise Titration ($\sigma$):**
   * We change the noise amplitude to test how internal synaptic fluctuations cause the mouse to occasionally make a mistake even on easy 100% contrast trials.

---

### Metric 5: Sliding-Window Statistical Decoders (The Validation Tool)

#### Why this is here (Professor's specific feedback!):
In an earlier version, the professor noted: *"SVM and Logistic Regression are classifiers, not neural models."*
So we repositioned them!
* We do **not** use decoders as the model.
* Instead, we train a linear classifier on our **synthetic simulated spikes** across sliding $50\text{ ms}$ windows to predict the mouse's choice.
* If the synthetic decoder reaches 85% accuracy at the exact same latency ($\sim 100\text{ ms}$) as an SVM trained on real mouse Neuropixels data, it proves our generative model possesses the **exact same information flow as the biological brain!**
* *Updated result:* matching decoders is consistent with the model, not proof. Choice and stimulus side become decodable from MOs at ~110 ms, and from attractor spikes also at ~110 ms (LCA ~90 ms). Evidence strength is not decodable from MOs. We used logistic regression with balanced accuracy, so chance is 50% even when one class dominates.

---

## Summary Table: Quick Reference for Tomorrow

| Component | Level | What it does | Key Formula / Metric | Role in Project |
| :--- | :--- | :--- | :--- | :--- |
| **Recurrent Attractor** | Neural ($\texttt{MOs}$) | Winner-take-all rate network | $\tau \frac{dr_i}{dt} = -r_i + \Phi(\dots)$ | Generates synthetic neural firing rates |
| **Drift Diffusion (DDM)** | Cognitive | 1D evidence accumulation | $dy = v\,dt + \sigma\,dW$ | Baseline cognitive benchmark |
| **Leaky Competing (LCA)** | Cognitive | 2D race with leak & inhibition | $dx_i = (I_i - k x_i - \beta x_j)dt$ | Evaluates biological leak & competition |
| **Slow Manifold Bridge** | Theoretical | Reduces 2D circuit to 1D DDM | $\lambda = \frac{1}{\tau}[1 - \Phi'(w_{\text{rec}}+w_{\text{inh}})]$ | Mathematically unifies neural & cognitive |
| **Euler-Maruyama** | Numerical | Integrates SDEs with noise | $r(t+\Delta t) = r(t) + \dots + \sigma\sqrt{\Delta t}\mathcal{N}$ | Simulation algorithm in Python |
| **KS Test** | Metric | Compares RT distribution shapes | Maximum distance $D$ between CDFs | Validates reaction time histograms |
| **BIC / AIC** | Metric | Compares models with penalty | $\text{BIC} = k\ln(N) - 2\ln(\hat{L})$ | Selects best cognitive model |
| **DTW** | Metric | Compares neural trajectory geometry | Dynamic Time Warping distance | Validates $\texttt{MOs}$ PCA state-space paths |
| **In-Silico Lesions** | Experiment | Virtual pharmacology ($w_{\text{inh}} \to 0$) | Knockdown mutual inhibition | *Updated:* predicts more errors and co-activation, fewer timeouts |
| **Lapse parameter** *(added)* | Model component | Disengaged trials | Probability λ of no decision | Separates disengagement from accumulation |
| **Model recovery** *(added)* | Validation | Can BIC tell the models apart? | Fit all models to data simulated by each | Confusion matrix |

---
*Keep this document open during your preparation. Everything connects in a straight line from visual sensory input to motor attractor commitment!*
