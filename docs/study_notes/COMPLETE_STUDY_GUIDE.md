# Comprehensive Study & Presentation Defense Guide
## Bridging Sensation to Action: Recurrent Attractor and Evidence Accumulation Models of Visual Decision-Making in Mouse Cortex

**Course:** Introduction to Neural and Cognitive Modelling (INCM 2026)  
**Author:** Kavish Kapoor (Roll Number: 2022101074)  
**Target:** Project Proposal Presentation & Proposal Defense  

---

> **Updated after implementation (27 Nov 2026).** This guide was written for the proposal. The
> project was then built and run, and some claims below turned out wrong or needed changing. They
> are corrected in place (marked *Updated*), and new viva questions are at the end (Q6–Q12).
> Full methods and every change from the proposal are in the project `README.md`.
>
> **Main results (10 mice, every model with a lapse parameter):**
> * **Behaviour:** the attractor fits best: better than the DDM in 10/10 mice (Wilcoxon p = 0.002)
>   and than the LCA in 8/10 (p = 0.027); protected exceedance probability 0.94. Total ΔBIC vs DDM:
>   attractor −1300, LCA −378 (simulation-noise SD ≈ 15). LCA vs DDM is not significant (p = 0.19).
> * **Without a lapse parameter** the LCA wins instead (8/10 mice), because omissions must then
>   come from each model's own dynamics. Both versions are reported.
> * **Model recovery:** 9/9 simulated datasets (3 mice × 3 generating models) were won by the
>   model that generated them, with margins of 38–598 BIC (see Q9).
> * **Slow errors:** mice errors are ~200 ms slower than correct choices. Only the LCA reproduces
>   this (172 ms); attractor 42 ms, DDM 6 ms.
> * **MOs:** choice activity diverges at ~85 ms (decoders ~110 ms), ~185 ms before movement. Model
>   choice signals start ~20 ms early (65 ms). The attractor's trajectory shape is closer to MOs than
>   the LCA's (Procrustes 0.21 vs 0.27; data split-half 0.04).
> * **Bridge:** fitted circuits sit in the leaky regime (λ ≈ +4.5 to +10 /s at 0.5 vs 0.5
>   contrast; one mouse unstable at −6). The 1-D reduction predicts choices (r = 0.98) and the
>   DDM drift shape (ρ = 0.96) but not decision timing: commitment is a nonlinear, noise-driven
>   escape, so "the attractor is a DDM" only holds near λ ≈ 0.
> * **Lesions:** inhibition knockdown raises co-activation (0.2% → 26%) and easy-trial errors
>   (4.9% → 9.3%) but *reduces* no-go trials (34% → 28%). It does not explain timeouts.

---

## Table of Contents
1. [From LIF and Hodgkin-Huxley to Rate-Coded Models](#1-from-lif-and-hodgkin-huxley-to-rate-coded-models)
2. [The Biological Experiment & Dataset (Steinmetz et al., 2019)](#2-the-biological-experiment--dataset-steinmetz-et-al-2019)
3. [Model 1: The Biophysical Recurrent Attractor Network (Neural Level)](#3-model-1-the-biophysical-recurrent-attractor-network-neural-level)
4. [Model 2: Cognitive Evidence Accumulation Models (DDM & LCA)](#4-model-2-cognitive-evidence-accumulation-models-ddm--lca)
5. [Model 3: The Mathematical Bridge (Slow Manifold Reduction)](#5-model-3-the-mathematical-bridge-slow-manifold-reduction)
6. [Simulation Protocols, Metrics & In-Silico Lesions](#6-simulation-protocols-metrics--in-silico-lesions)
7. [Slide-by-Slide Presentation Script (Word-for-Word Guide)](#7-slide-by-slide-presentation-script-word-for-word-guide)
8. [Anticipated Professor Defense Questions & Bulletproof Answers](#8-anticipated-professor-defense-questions--bulletproof-answers)

---

## 1. From LIF and Hodgkin-Huxley to Rate-Coded Models

### 1.1 The Conceptual Bridge
In class, you studied two fundamental single-neuron models:
1. **Hodgkin-Huxley (HH) Model:** Uses 4 coupled non-linear differential equations ($V, m, h, n$) to simulate the exact biophysical conductance changes of $Na^+$ and $K^+$ ion channels during a single action potential.
2. **Leaky Integrate-and-Fire (LIF) Model:** Treats the cell membrane as an RC circuit. Input current charges membrane potential $V(t)$ according to:
   $$\tau_m \frac{dV(t)}{dt} = -(V(t) - V_{\text{rest}}) + R \, I(t)$$
   When $V(t) \ge V_{\text{thresh}}$, a discrete spike is fired and $V$ resets to $V_{\text{reset}}$.

### 1.2 Why can't we use HH or LIF for whole-brain decision-making?
* In decision-making, we are not interested in the millisecond-level spike waveform of a single ion channel.
* A single perceptual decision in the mouse involves **tens of thousands of interconnected neurons** across primary visual cortex ($\texttt{VISp}$) and secondary motor cortex ($\texttt{MOs}$).
* Simulating thousands of coupled LIF/HH differential equations with stochastic spike resets is computationally expensive and mathematically intractable to analyze dynamically.

### 1.3 The Rate-Coded Abstraction (Wilson-Cowan / Wong-Wang)
Instead of tracking individual voltage spikes, we zoom out to track the **mean firing rate** $r(t)$ of an entire neural population (measured in spikes per second, or Hertz).

The fundamental population rate equation is:
$$\tau \frac{dr(t)}{dt} = -r(t) + \Phi(I_{\text{total}}(t))$$

Notice the direct parallel to the LIF equation:
* **$-r(t)$ (Leak / Relaxation):** Without incoming current, the firing rate naturally decays back to baseline.
* **$\tau$ (Effective Time Constant):** In LIF, membrane time constant is $\tau_m \approx 10\text{--}20\text{ ms}$. In our cortical decision circuit, $\tau \approx 50\text{--}100\text{ ms}$. Why? Because recurrent cortical excitation is mediated by **NMDA receptors**, which have very slow unbinding kinetics ($\sim 100\text{ ms}$). This slow time scale is biologically essential—it allows the brain to integrate evidence over time rather than reacting instantaneously to sensory noise.
* **$\Phi(x)$ (Activation Function / F-I Curve):** In real neurons, if input current is below a threshold, firing rate is zero. As current increases, firing rate rises, and eventually saturates because of the absolute refractory period. We model this using a smooth sigmoid:
  $$\Phi(x) = \frac{r_{\text{max}}}{1 + \exp\left(-\frac{x - \theta_{\text{act}}}{\beta_{\text{act}}}\right)}$$
  * $r_{\text{max}} = 60\text{ Hz}$: Maximum physiological saturation firing rate.
  * $\theta_{\text{act}}$: Firing threshold (inflection point).
  * $\beta_{\text{act}}$: Gain / sensitivity parameter (slope of the F-I curve).

---

## 2. The Biological Experiment & Dataset (Steinmetz et al., 2019)

### 2.1 The Behavioral Task
* **Animal:** Head-fixed awake mice.
* **Setup:** Two screens surround the mouse (Left visual field and Right visual field). Under its front paws is a small steering wheel.
* **Visual Stimulus:** Static visual gratings appear simultaneously on the left and right screens with contrasts:
  $$c_L, c_R \in \{0.0, 0.25, 0.5, 1.0\}$$
* **The Decision Rule:**
  * The mouse must turn the steering wheel to center the grating with the **higher contrast** for a sugary water reward.
  * If $c_L > c_R \implies$ turn wheel right (moves left stimulus to center).
  * If $c_R > c_L \implies$ turn wheel left (moves right stimulus to center).
  * If $c_L = c_R = 0 \implies$ No-Go trial: mouse must hold wheel still for 1.5 seconds to receive reward.
  * If $c_L = c_R > 0 \implies$ Ambiguous trial: 50% random reward probability for either choice.

### 2.2 What did Steinmetz et al. record?
They used **Neuropixels probes** (silicon probes with 384 recording channels each) inserted across multiple brain structures simultaneously, recording thousands of spike trains with high temporal precision ($10\text{ ms}$ bins).

### 2.3 Key Anatomical Findings
1. **Primary Visual Cortex ($\texttt{VISp}$):** Fires rapidly within $\sim 30\text{ ms}$ after visual stimulus onset. However, activity in $\texttt{VISp}$ encodes **only stimulus contrast**; it shows no predictive signal of which way the mouse will eventually turn the wheel.
2. **Secondary Motor Cortex ($\texttt{MOs}$):** Activity ramps up slowly over hundreds of milliseconds. It represents **choice commitment and motor preparation**.

### 2.4 The Critical Scientific Gap (Why this project matters!)
* In empirical neuroscience, researchers frequently train **statistical classifiers** (e.g., Logistic Regression or Support Vector Machines) to predict animal choice from neural firing rates.
* **The flaw:** Classifiers tell you *that* choice information is present in an area. They do **not** explain *how* biological synapses and recurrent loops generate that activity. They cannot test what happens if you lesion GABAergic interneurons, and they cannot produce synthetic trials.
* **Your Project:** Builds a **mechanistic, generative computational model** that takes visual contrast inputs, runs through biophysical differential equations, and outputs both synthetic neural firing rates and synthetic behavioral reaction times.

---

## 3. Model 1: The Biophysical Recurrent Attractor Network (Neural Level)

### 3.1 Circuit Architecture
We model secondary motor cortex ($\texttt{MOs}$) as two competing excitatory neural populations:
* **Pool $L$:** Neurons that promote a Left choice.
* **Pool $R$:** Neurons that promote a Right choice.

```
       +-----------------(+) Self-Excitation (w_rec) -----------------+
       |                                                               |
       v                                                               v
  [ Pool L (r_L) ] <======== (-) Mutual Inhibition (w_inh) =======> [ Pool R (r_R) ]
       ^                                                               ^
       |                                                               |
  I_L^sensory(t)                                                  I_R^sensory(t)
  (from VISp)                                                     (from VISp)
```

The network operates on two core biophysical principles:
1. **Recurrent Self-Excitation ($w_{\text{rec}} > 0$):** Within each pool, pyramidal neurons excite one another through glutamatergic synapses. This creates positive feedback that maintains persistent activity and acts as a leaky integrator of sensory evidence.
2. **Mutual Cross-Inhibition ($w_{\text{inh}} > w_{\text{rec}}$):** Pyramidal neurons in Pool $L$ excite local GABAergic interneurons, which strongly inhibit Pool $R$ (and vice versa). Because inhibition is stronger than excitation, the circuit enforces **winner-take-all competition**.

### 3.2 Governing Equations
$$\tau \frac{dr_L(t)}{dt} = -r_L(t) + \Phi\left( w_{\text{rec}} r_L(t) - w_{\text{inh}} r_R(t) + I_L^{\text{sensory}}(t) + I_0 + \xi_L(t) \right)$$

$$\tau \frac{dr_R(t)}{dt} = -r_R(t) + \Phi\left( w_{\text{rec}} r_R(t) - w_{\text{inh}} r_L(t) + I_R^{\text{sensory}}(t) + I_0 + \xi_R(t) \right)$$

#### Detailed Term-by-Term Breakdown:
* **$\tau$ ($50\text{--}100\text{ ms}$):** Effective network time constant (dominated by NMDA receptor kinetics).
* **$w_{\text{rec}}$ ($1.2\text{--}1.8$):** Dimensionless synaptic weight of recurrent self-excitation.
* **$w_{\text{inh}}$ ($1.6\text{--}2.4$):** Dimensionless synaptic weight of mutual cross-inhibition. Note that $w_{\text{inh}} > w_{\text{rec}}$ is required for bistability!
* **$I_0$ ($0.2\text{--}0.5$):** Tonic background current representing spontaneous synaptic input from other cortical regions.
* **$\xi_i(t)$:** Intrinsic Gaussian Langevin noise modeling thermal and stochastic synaptic release:
  $$\langle \xi_i(t) \rangle = 0, \quad \langle \xi_i(t)\xi_j(t') \rangle = \sigma^2 \delta_{ij} \delta(t - t')$$
* **$I_i^{\text{sensory}}(t)$:** Feedforward visual drive. In our model, this is **calibrated directly from empirical Neuropixels recordings in primary visual cortex ($\texttt{VISp}$)**:
  $$I_L^{\text{sensory}}(t) = J_{\text{sens}} \left( c_L + \alpha \, \bar{r}_{\text{VISp}, L}(t) \right)$$
  $$I_R^{\text{sensory}}(t) = J_{\text{sens}} \left( c_R + \alpha \, \bar{r}_{\text{VISp}, R}(t) \right)$$
  * $J_{\text{sens}}$: Feedforward synaptic gain from $\texttt{VISp}$ to $\texttt{MOs}$.
  * $\bar{r}_{\text{VISp}}(t)$: Trial-averaged population firing rate extracted from the Steinmetz dataset.

### 3.3 What is an "Attractor"?
An attractor is a stable state in the phase plane where system trajectories converge.
* **Before Stimulus:** The circuit rests at a low-firing symmetrical point ($r_L \approx r_R \approx 2\text{--}5\text{ Hz}$).
* **During Stimulus:** When contrast appears, the symmetrical state becomes unstable (a saddle point). The energy landscape bifurcates into two deep valleys (attractor basins):
  * **Attractor Basin 1 (Left Choice):** $r_L \approx 40\text{ Hz}, \; r_R \approx 2\text{ Hz}$.
  * **Attractor Basin 2 (Right Choice):** $r_R \approx 40\text{ Hz}, \; r_L \approx 2\text{ Hz}$.
* **Decision Commitment Rule:** A choice is made at the first instant either firing rate crosses $R_{\text{thresh}} = 30\text{ Hz}$:
  $$t_{\text{thresh}} = \inf \{ t : \max(r_L(t), r_R(t)) \ge R_{\text{thresh}} \}$$
  Total simulated Reaction Time:
  $$T_{\text{sim}} = t_{\text{thresh}} + T_{\text{nd}}$$
  Where $T_{\text{nd}} \approx 120\text{--}180\text{ ms}$ is the non-decision execution latency (retinal delay + arm motor mechanics).

---

## 4. Model 2: Cognitive Evidence Accumulation Models (DDM & LCA)

While Model 1 models biological neurons, cognitive psychologists model the mind as a stochastic accumulator gathering evidence over time toward a decision bound.

### 4.1 Model 2A: The Classic Drift Diffusion Model (DDM; Ratcliff, 1978)
In the DDM, evidence for Left versus Right is collapsed into a single one-dimensional diffusion variable $y(t)$:
$$dy(t) = v(\Delta c) \, dt + \sigma_{\text{diff}} \, dW(t), \quad y(0) = z_0$$

* $\Delta c = c_L - c_R$: Contrast difference.
* $v(\Delta c)$: **Drift rate** (slope of accumulation). We model it as a saturating hyperbolic tangent:
  $$v(\Delta c) = v_{\text{max}} \cdot \tanh(\gamma \cdot \Delta c)$$
* $dW(t)$: Wiener process (standard Brownian motion).
* **Decision Rule:** Two absorbing boundaries:
  * Upper boundary $+a$: Commit to Left.
  * Lower boundary $-a$: Commit to Right.
* **Assumption:** Perfect integration (infinite memory, zero leak, zero competition between separate channels).

### 4.2 Model 2B: Leaky Competing Accumulator (LCA; Usher & McClelland, 2001)
The LCA is more biologically plausible because it models **two distinct accumulators** $x_L(t)$ and $x_R(t)$ with memory decay (leak) and mutual suppression:
$$dx_i(t) = \left( I_i(t) - k \, x_i(t) - \beta \, x_j(t) \right) dt + \sigma_{\text{cog}} \, dW_i(t), \quad i \neq j$$
$$x_i(t) = \max(0, x_i(t)) \quad (\text{rectification: evidence cannot be negative})$$

* **$k \ge 0$ (Leak):** Represents passive evidence decay over time (leaky integration).
* **$\beta \ge 0$ (Mutual Competition):** Represents lateral inhibition between evidence streams.
* **Decision Rule:** First accumulator to hit threshold $z_{\text{thresh}}$ wins.

---

## 5. Model 3: The Mathematical Bridge (Slow Manifold Reduction)

This is the crown jewel of your project proposal. It answers the question: **How does biophysical circuit hardware connect to abstract cognitive models?**

Following the mathematical reduction of Wong & Wang (2006):

### 5.1 Change of Variables: Fast vs. Slow Manifold
In the 2-pool attractor network, we have two state variables: $r_L(t)$ and $r_R(t)$. We rotate the coordinates:
1. **Sum Mode (Fast Manifold):** $s(t) = r_L(t) + r_R(t)$ (total network activity).
2. **Difference Mode (Slow Manifold):** $y(t) = r_L(t) - r_R(t)$ (decision variable).

Because total excitation and inhibition quickly balance each other, the sum variable $s(t)$ relaxes very rapidly along the fast manifold to an approximate quasi-steady state $s^*$.

### 5.2 Projection onto the 1D Slow Decision Manifold
All slow, integration dynamics take place along the difference axis $y(t)$. Taylor expanding the non-linear activation functions around $s^*$ reduces the 2D system to a **1D effective Langevin equation**:
$$\frac{dy}{dt} \approx -\lambda y + v_{\text{eff}}(\Delta c) + \sqrt{2} \sigma \xi(t)$$

Notice: This is mathematically identical to an Ornstein-Uhlenbeck drift-diffusion process!

### 5.3 The Master Parameter Mapping Formula
$$\lambda = \frac{1}{\tau} \left[ 1 - \Phi'(s^*) (w_{\text{rec}} + w_{\text{inh}}) \right]$$

Where $\Phi'(s^*)$ is the derivative (gain) of the activation function at the operating point.

Look at how the sign of $\lambda$ dictates the cognitive regime:
1. **Regime 1: Perfect Integration (Classic DDM) $\implies \lambda \approx 0$**
   When the recurrent excitation and inhibition perfectly balance the leak:
   $$w_{\text{rec}} + w_{\text{inh}} = \frac{1}{\Phi'(s^*)}$$
   Here, $\lambda = 0$, so $\frac{dy}{dt} = v_{\text{eff}} + \text{noise}$. The biological circuit behaves as a **perfect, lossless integrator** (exactly Ratcliff's DDM)!
2. **Regime 2: Leaky Integration (LCA with dominant leak) $\implies \lambda > 0$**
   When $w_{\text{rec}} + w_{\text{inh}} < \frac{1}{\Phi'(s^*)}$. 
   The $-\lambda y$ term constantly pulls evidence back toward zero. The animal suffers from recency effects and loses past evidence.
3. **Regime 3: Bistable Attractor (Rapid Commitment) $\implies \lambda < 0$**
   When $w_{\text{rec}} + w_{\text{inh}} > \frac{1}{\Phi'(s^*)}$.
   Here, $-\lambda$ is positive! Any small fluctuation away from zero triggers positive feedback, rapidly accelerating the state into either the Left or Right attractor.

---

## 6. Simulation Protocols, Metrics & In-Silico Lesions

### 6.1 Numerical Integration: Euler-Maruyama Method
*Updated:* in the attractor, the noise is an Ornstein-Uhlenbeck current (τ_noise = 20 ms) added to the input, not white noise inside Φ (white noise inside a nonlinearity has no proper Δt → 0 limit). The DDM and LCA use white noise. Rates are normalised, u = r / 60 Hz, so the 30 Hz threshold is u = 0.5.

Standard Runge-Kutta or Euler methods assume smooth deterministic functions. Because our equations contain stochastic white noise ($dW$ or $\xi(t)$), we use the **Euler-Maruyama algorithm** ($\Delta t = 1\text{ ms}$):
$$r_i(t + \Delta t) = r_i(t) + \frac{\Delta t}{\tau} \left[ -r_i(t) + \Phi(I_i^{\text{total}}(t)) \right] + \frac{\sigma \sqrt{\Delta t}}{\tau} \mathcal{N}(0, 1)$$

### 6.2 Quantitative Comparison Metrics
* **Kolmogorov-Smirnov (KS) Test:** A non-parametric test comparing the cumulative distribution functions of simulated reaction times $P(T_{\text{RT}})$ against real mouse reaction times.
* **Bayesian Information Criterion (BIC):** 
  $$\text{BIC} = k_{\text{params}} \ln(N_{\text{trials}}) - 2 \ln(\hat{L})$$
  Penalizes models with too many free parameters, so a model only wins if it fits better than its extra parameters can explain. *Updated:* all three models are scored with the same simulated binned likelihood (choice × RT decile, plus a "no decision by 1.5 s" cell), not PyDDM, because BIC is only comparable when every model uses the same likelihood.
* **Dynamic Time Warping (DTW):**
  * We project real $\texttt{MOs}$ Neuropixels spike trains onto their top 3 Principal Components (PCA).
  * We project simulated firing rates $(r_L, r_R)$ onto the same axes.
  * DTW calculates the Euclidean distance between the two multidimensional curves over time, accounting for slight variations in speed.

### 6.3 Mechanistic In-Silico Circuit Lesions
To show true computational modeling rather than simple curve-fitting:
1. **Inhibition Knockdown ($w_{\text{inh}} \to 0$):** 
   * Knocking down mutual inhibition prevents winner-take-all dynamics.
   * Both pools activate simultaneously ($r_L \approx r_R \approx \text{high}$).
   * ~~**Result:** Replicates mouse "timeout" and "lapse" trials where the animal fails to choose.~~
   * *Updated result:* co-activation rises (0.2% → 26% of the time at 0.5 vs 0.5) and easy-trial errors double (4.9% → 9.3%), but no-go trials *fall* (34% → 28%) and RTs get faster. Without competition both pools rise freely and one still reaches threshold, so knockdown does **not** explain timeouts; it explains errors.
2. **Excitation Titration ($w_{\text{rec}} \downarrow$):**
   * Decreasing recurrent self-excitation increases leakiness ($\lambda > 0$), impairing choice accuracy for low contrast differences.
   * *Updated result:* the effect is a mild speed-accuracy trade-off. Lower w_rec gives slower RTs, slightly higher accuracy and more no-go trials; higher w_rec the reverse.
3. **Noise Titration ($\sigma$ variations):**
   * Modulating noise explains the heavy right-skewed tail of mouse RT distributions.
   * *Updated result:* more noise lowers accuracy (100% → 67% from ¼× to 2× the fitted σ), raises easy-trial errors and shortens RTs; less noise produces many more no-go trials.

---

## 7. Slide-by-Slide Presentation Script (Word-for-Word Guide)

### Slide 1: Title & Syllabus Alignment
> *"Good morning professor and classmates. Today I am presenting my project proposal titled: **Bridging Sensation to Action: Recurrent Attractor and Evidence Accumulation Models of Visual Decision-Making in Mouse Cortex**.*  
> *This project connects neural circuit biophysics with cognitive decision models. It directly addresses Topics 2, 5, 10, and 16 of our syllabus by linking rate-coded recurrent networks to drift-diffusion models and population codes."*

### Slide 2: Motivation & Background
> *"In a 2019 landmark study by Steinmetz et al., head-fixed mice performed a contrast discrimination task by turning a steering wheel toward higher visual contrast. Neuropixels recordings showed that while primary visual cortex ($\texttt{VISp}$) encodes sensory contrast early on, choice commitment unfolds downstream in secondary motor cortex ($\texttt{MOs}$).*  
> *In empirical data science, researchers often apply classifiers like SVMs to decode choice. But classifiers are purely statistical estimators—they only confirm that information is present. They cannot explain the biophysical mechanism of how a transient visual flash is converted into a stable motor choice. To answer this, we formulate a dual-level computational framework: rate-coded recurrent attractors at the circuit level, and drift diffusion at the cognitive level."*

### Slide 3: Detailed Problem Statement & Research Questions
> *"Here we formalize the problem. We model the local circuit in $\texttt{MOs}$ driven by real feedforward spikes from $\texttt{VISp}$, and compare it with 1D and 2D cognitive accumulators.*  
> *We propose three specific research questions:*  
> *1. Can a rate-coded recurrent attractor network reproduce the empirical low-dimensional state trajectories and choice bifurcation latencies seen in mouse $\texttt{MOs}$?*  
> *2. Does a 2D Leaky Competing Accumulator (LCA) with leak and mutual inhibition account for mouse reaction time distributions better than a classic 1D Drift Diffusion Model (DDM)?*  
> *3. How do biophysical circuit parameters like recurrent excitation, inhibition, and synaptic time constants mathematically map onto cognitive diffusion drift and leak?"*

### Slide 4: Methodology, Simulation Protocol & Expected Results
> *"Our methodology integrates three mathematical frameworks:*  
> *First, a 2-pool recurrent attractor network where firing rates obey non-linear differential equations with self-excitation $w_{\text{rec}}$ and mutual cross-inhibition $w_{\text{inh}}$. Critically, the sensory drive is parameterized directly from mouse $\texttt{VISp}$ spike rates.*  
> *Second, a Leaky Competing Accumulator and classic DDM.*  
> *Third, following Wong and Wang, we mathematically project the 2D attractor system onto its 1D slow decision manifold to derive an explicit formula for effective drift and decay $\lambda$.*  
> *We simulate these models using Euler-Maruyama numerical integration across 10,000 trials per condition, fit cognitive models via PyDDM, and benchmark neural trajectories against empirical PCA trajectories using Dynamic Time Warping."*
>
> *Updated (what was actually done):* 1,500 simulated trials per contrast pair during fitting, 3,000 for refinement and 20,000 for scoring; all three models fitted with the same simulated likelihood by differential evolution plus Nelder-Mead; PyDDM used only to validate the DDM simulator; trajectories compared with PCA, Procrustes and DTW.

### Slide 5: Novelty, References & Repositories
> *"Our project provides distinct novelty beyond standard course assignments:*  
> *First, it unifies real Neuropixels electrophysiology with biophysical attractors and cognitive diffusion.*  
> *Second, it conducts a rigorous three-way statistical comparison using Bayesian Information Criterion (BIC) and Kolmogorov-Smirnov tests.*  
> *Third, we perform in-silico circuit ablations—specifically knocking down mutual inhibition to explain mouse timeout and lapse errors.*  
> *All code is built modularly in Python using NumPy, SciPy, and PyDDM, and will be maintained in a reproducible GitHub repository."*
>
> *Updated:* inhibition knockdown turned out to explain errors and co-activation, not timeouts (see 6.3). The code is a git repository with a `run.py` command for every step and a README; there are no notebooks.

### Slide 6: Timeline & Milestones
> *"Our work plan is structured into three clear phases aligned with course milestones:*  
> *Phase 1, concluding now, establishes functional Euler-Maruyama simulators and preprocessed Steinmetz data.*  
> *Phase 2 focuses on model fitting via PyDDM, trajectory benchmarking via DTW, and slow-manifold derivations.*  
> *Phase 3 carries out in-silico circuit lesions and sliding-window validation decoders, concluding with our final report and code repository.*  
> *Thank you, and I look forward to your questions and feedback."*

---

## 8. Anticipated Professor Defense Questions & Bulletproof Answers

#### Q1: "Why did you choose a rate-coded model instead of a spiking Leaky Integrate-and-Fire (LIF) network?"
> **Answer:**  
> *"That's an important trade-off. While spiking LIF networks capture individual spike-timing dynamics, a 2-alternative choice task operating over hundreds of milliseconds is dominated by collective population firing rates. Rate-coded models allow us to analytically study phase planes, nullclines, and saddle-node bifurcations. Furthermore, rate models allow an exact mathematical reduction to the 1D Drift Diffusion Model via slow-manifold projection (Wong & Wang, 2006), which is mathematically intractable in large spiking networks."*

#### Q2: "Why secondary motor cortex ($\texttt{MOs}$) and not primary visual cortex ($\texttt{VISp}$) for the decision attractor?"
> **Answer:**  
> *"Steinmetz et al. (2019) demonstrated that $\texttt{VISp}$ activity is purely sensory—it responds to visual contrast transiently within 30 ms and shows no correlation with whether the animal turns left or right. In contrast, choice-predictive activity and sustained motor preparation emerge in $\texttt{MOs}$, making $\texttt{MOs}$ the appropriate anatomical locus for our attractor network."*

#### Q3: "Why do you need both DDM and LCA if you already have the biophysical attractor model?"
> **Answer:**  
> *"They operate at different levels of abstraction. The DDM and LCA are cognitive models historically used to fit behavioral reaction times and choices. By implementing both levels, we can evaluate whether the biological features present in the LCA (leak and mutual competition) make it closer to real mouse behavior, and we mathematically prove that the classic DDM is simply a special limiting case ($\lambda \approx 0$) of our biophysical attractor network."*
>
> *Updated answer:* the reduction shows the DDM is the λ ≈ 0 limit of the *linearised* attractor. But the fitted circuits are not at λ ≈ 0 (mostly +4.5 to +10 /s), and the linear 1-D model predicts their choices (r = 0.98) but not their decision timing, because commitment in the full network is a nonlinear noise-driven escape. So the DDM is a limiting case in theory, not a description of how these mice's circuits operate.

#### Q4: "What happens if $w_{\text{rec}} + w_{\text{inh}}$ is too large?"
> **Answer:**  
> *"If the sum of recurrent excitation and cross-inhibition becomes too large, $\lambda$ becomes strongly negative. In phase space, this creates an extremely steep, deep double-well potential with an unstable saddle point. The network commits prematurely based on early sensory noise rather than integrating evidence over time, leading to impulsive, inaccurate decisions."*

#### Q5: "Why did you use Euler-Maruyama instead of standard Runge-Kutta (RK4)?"
> **Answer:**  
> *"Standard numerical solvers like RK4 assume smooth, differentiable functions. Because our system includes intrinsic stochastic Langevin noise and Wiener processes ($dW_t$), the derivative is nowhere differentiable. The Euler-Maruyama method is the mathematically rigorous stochastic extension of the Euler method, scaling the noise increment by $\sqrt{\Delta t}$ as required by Ito calculus."*

---

### Final viva: questions about the results (added 27 Nov 2026)

#### Q6: "Why does every model have a lapse parameter?"
> *"Mice skip about 20% of trials even at full contrast, where the evidence is overwhelming, so those trials look like disengagement, not weak evidence; Steinmetz et al. describe engaged and disengaged states. Without a lapse term the DDM can only produce omissions by being very slow, so it was penalised for lacking a disengagement mechanism rather than for how it accumulates evidence. With one extra parameter for everyone, the comparison tests the accumulation dynamics. We report both versions: without lapse the LCA wins (its leak lets it stay at rest); with lapse the attractor wins."*

#### Q7: "How did you make the likelihoods comparable across models?"
> *"All three models use one simulated likelihood: for each contrast pair, each trial falls into left/right × the mouse's own RT deciles, or 'no decision by 1.5 s'. Our first version only counted trials where the mouse decided, and four fits exploited that: a model that almost never decides gets near-uniform probabilities and scored like a uniform guess. Adding the no-decision cell closed the loophole, and we refitted everything."*

#### Q8: "How do you know the BIC differences aren't simulation noise?"
> *"We re-scored every fit with five independent simulation seeds. The summed ΔBIC has an SD of about 15, against differences of 378 to 1300, and no mouse's attractor-vs-DDM or attractor-vs-LCA ranking flips within noise."*

#### Q9: "Can your pipeline even tell the models apart?"
> *"We ran model recovery: each fitted model generated synthetic data with the real trials of the three largest mice (Lederberg, Hench, Richards), and all three models were refitted to every dataset with the same procedure. All 9 datasets were won by the model that generated them, a perfect confusion matrix. The winning margins were 38–598 BIC points; the LCA was the hardest to identify (38–68), but every margin is well above the simulation noise of about 15. So the pipeline can tell the three models apart at this data size, and the attractor's win on the real data is not an artefact of the method."*

#### Q10: "Where does the attractor fail?"
> *"Three places. It under-produces slow errors (42 ms vs ~200 ms in mice; the LCA gets 172 ms). Its choice signal starts ~20 ms earlier than in MOs. And it predicts faster rise with stronger evidence, which MOs does not show. Its strengths are the overall behavioural fit, omissions at zero contrast, and the MOs trajectory shape."*

#### Q11: "Is the attractor really a DDM in disguise?"
> *"Only near λ ≈ 0. Our fitted circuits are leaky (λ ≈ +4.5 to +10 /s), so the undecided state is stable and decisions are noise-driven escapes over a barrier. The linear reduction gets the choice direction and the shape of the drift right, but it almost never decides on its own. That is a real result about the bridge's limits."*

#### Q12: "What did the inhibition lesion show?"
> *"Not what we predicted. Removing inhibition made both pools co-active (26% of the time) and doubled easy-trial errors, but reduced no-go trials, because without competition one pool still reaches threshold. So loss of inhibition predicts impulsive errors, not timeouts."*

#### Q13: "Did you follow good modelling practice?" (Wilson & Collins, 2019, eLife)
> *"We checked the pipeline against their ten rules. Model recovery gives a perfect confusion matrix under both BIC and AIC. No random starting point beat our fits, so we are not stuck in local optima. DDM parameters recover well (r = 0.83–0.99 from 20 known parameter sets). The weaker points we report openly: the attractor's circuit weights (w_rec, w_inh, i0) and the LCA's leak and inhibition are poorly recovered from behaviour, so we treat their values and the bridge's λ with caution; non-decision time hits its 50 ms lower bound for several mice; and in absolute terms the best model captures about 40% of the structure a perfect description could. One reassuring validation: the attractor's lapse parameter tracks how often each mouse skips easy trials (ρ = 0.93)."*

---
*End of Study Guide. You are fully prepared. Good luck with your presentation!*
