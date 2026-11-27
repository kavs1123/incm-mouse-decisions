# Complete 7–10 Minute Presentation Script
## "Bridging Sensation to Action: Recurrent Attractor and Evidence Accumulation Models of Visual Decision-Making in Mouse Cortex"

**Presenter:** Kavish Kapoor (Roll No: 2022101074)  
**Total Target Time:** **8 minutes 30 seconds** (leaves 1.5 minutes buffer for a 7–10 min presentation slot)  
**Slide Deck:** `presentation.tex` (6 Slides total)

> **Note (27 Nov 2026): this was the October *proposal* script.** Do not reuse these lines in the
> final presentation without these corrections:
> * "10,000 trials per contrast condition": actually 1,500 (fitting), 3,000 (refinement), 20,000 (scoring).
> * "Fit the DDM and LCA via PyDDM": all three models use one simulated likelihood; PyDDM only checks the DDM simulator.
> * "Inhibition knockdown explains timeouts": it explains errors and co-activation; no-go trials go *down*.
> * "The circuit behaves identically to the DDM": only at λ ≈ 0; the fitted circuits are leaky (λ ≈ +4.5 to +10 /s).
> * "Analysis notebooks": the project uses `run.py` commands and a README instead.
> Final results and new viva answers: `docs/study_notes/COMPLETE_STUDY_GUIDE.md` (top box, Q6–Q12).

---

### Timing Breakdown at a Glance:
* **Slide 1 (Title & Alignment):** ~50 seconds (0:00 – 0:50)
* **Slide 2 (Motivation & The Modelling Gap):** ~1 min 45 sec (0:50 – 2:35)
* **Slide 3 (Detailed Problem Statement & Questions):** ~1 min 30 sec (2:35 – 4:05)
* **Slide 4 (Methodology, Equations & Benchmarking):** ~2 min 45 sec (4:05 – 6:50)  *(The technical core)*
* **Slide 5 (Novelty, In-Silico Lesions & References):** ~1 min 20 sec (6:50 – 8:10)
* **Slide 6 (Timeline & Closing):** ~40 seconds (8:10 – 8:50)
* **Q&A Buffer:** 1 to 2 minutes

---

## Slide 1: Title Slide & Course Alignment
⏱ **Target Time: 0:00 – 0:50 (50 seconds)**  
🎯 **Goal:** Hook the audience, set a professional academic tone, and immediately prove syllabus alignment.

### Word-for-Word Script:
> "Good morning, Professor and classmates. 
> 
> Today, I am presenting my course project proposal titled: **'Bridging Sensation to Action: Recurrent Attractor and Evidence Accumulation Models of Visual Decision-Making in Mouse Cortex'**.
> 
> In this project, I am developing a **dual-level computational framework** that bridges biophysical neural circuits in mouse cortex with classical cognitive evidence accumulation models. 
> 
> As highlighted on this slide, the project is explicitly designed around our **INCM 2026 syllabus**:
> * It implements **Topic 2**—Recurrent Neural Networks of cognitive processes;
> * **Topics 5 and 27**—Attractor and Evidence Accumulation models such as the Drift Diffusion Model and Leaky Competing Accumulator;
> * **Topic 10**—Reduced rate-coded neural models; and
> * **Topics 16 and 17**—Bridging sensory population codes to motor action.
> 
> Let us begin by looking at the biological motivation and the modeling gap we are addressing."

*(Pause for 2 seconds, click to Slide 2)*

---

## Slide 2: Motivation & Background
⏱ **Target Time: 0:50 – 2:35 (1 min 45 sec)**  
🎯 **Goal:** Explain the mouse task, the Steinmetz findings, and clearly explain *why* statistical classifiers (SVM) are not enough and why a generative model is needed.

### Word-for-Word Script:
> "To understand the motivation, let’s look at the biological experiment from the landmark 2019 study by **Steinmetz et al.** published in *Nature*.
> 
> Head-fixed mice were trained on a two-alternative visual contrast discrimination task. The mouse faces two screens, where visual gratings appear simultaneously on the left and right with varying contrasts—ranging from zero to 100 percent. The animal’s objective is to rotate a small steering wheel with its front paws to bring whichever stimulus has the higher contrast into the center of its visual field to receive a water reward. If both contrasts are zero, it is rewarded for holding the wheel still—a No-Go trial.
> 
> Using brain-wide **Neuropixels electrophysiology**, Steinmetz and colleagues recorded thousands of neurons simultaneously. Their recordings revealed a fascinating division of labor:
> * In **Primary Visual Cortex ($\texttt{VISp}$)**, neurons respond rapidly—within 30 milliseconds—encoding the visual contrast of the stimuli. However, activity in $\texttt{VISp}$ is strictly sensory; it shows no correlation with which direction the mouse will eventually steer.
> * Downstream, in the **Secondary Motor Cortex ($\texttt{MOs}$)**, neural activity ramps up slowly over several hundred milliseconds, predicting choice commitment and motor execution.
> 
> **Here lies the central modeling gap:**
> In standard data science and neurobiology papers, researchers frequently apply statistical classifiers—such as Support Vector Machines (SVM) or Logistic Regression—to decode choice from neural activity. While classifiers tell us *that* choice-predictive information exists in an area, **they are statistical decoders, not computational models**. 
> 
> A classifier cannot simulate synthetic trials, cannot reveal biophysical mechanisms, and cannot predict what happens if you perturb cortical inhibition.
> 
> To answer **how** the brain performs this computation, we need a **generative, mechanistic framework** that models the system across two interconnected scales:
> 1. At the **Cognitive Level**, evidence accumulation models like the Drift Diffusion Model (DDM) and Leaky Competing Accumulator (LCA), which formalize decision boundaries and reaction times.
> 2. At the **Neural Circuit Level**, a non-linear Recurrent Attractor Network in $\texttt{MOs}$ that creates a winner-take-all energy landscape.
> 
> Our ultimate goal is to unify these two levels using mathematical slow-manifold reduction calibrated against real Neuropixels recordings."

*(Click to Slide 3)*

---

## Slide 3: Detailed Problem Statement & Research Questions
⏱ **Target Time: 2:35 – 4:05 (1 min 30 sec)**  
🎯 **Goal:** Address the professor's specific criteria (what is modeled, assumptions, research questions).

### Word-for-Word Script:
> "On this slide, we formalize the problem statement and our core research questions.
> 
> Specifically, we are modeling:
> 1. The **collective population dynamics in secondary motor cortex ($\texttt{MOs}$)**, driven by real feedforward sensory spike rates extracted from primary visual cortex ($\texttt{VISp}$).
> 2. The **cognitive decision process**, formalizing reaction times and choice probabilities under bounded accumulation.
> 3. An **analytical reduction** of the 2-pool neural attractor network onto its one-dimensional slow decision manifold.
> 
> This directly satisfies the professor's criteria:
> * **What is modeled?** The decision commitment circuit in $\texttt{MOs}$ and competing accumulators.
> * **What are the assumptions?** Rate-coded populations with recurrent self-excitation $w_{\text{rec}}$, mutual cross-inhibition $w_{\text{inh}}$, an NMDA-dominated integration time constant $\tau$, spontaneous background drive $I_0$, and Gaussian Langevin noise $\sigma$.
> 
> We formulate three specific research questions:
> * **First, the Neural Mechanism:** Can a biophysically grounded recurrent attractor network in $\texttt{MOs}$, driven by real $\texttt{VISp}$ sensory inputs, reproduce the empirical state-space trajectories, choice bifurcations at approximately 100 milliseconds, and contrast-dependent velocities seen in mouse recordings?
> * **Second, the Cognitive Mechanism:** Does a 2D Leaky Competing Accumulator—which includes biological features like memory decay (leak) and mutual competition—explain mouse reaction time distributions and error trials statistically better than the classic, unconstrained 1D Drift Diffusion Model?
> * **Third, the Theoretical Bridge:** How do biophysical synaptic parameters—such as excitation, inhibition, and synaptic time constants—mathematically govern the cognitive drift rate, leak, and decision boundaries?"

*(Click to Slide 4)*

---

## Slide 4: Methodology, Simulation Protocol & Expected Results
⏱ **Target Time: 4:05 – 6:50 (2 min 45 sec)**  
🎯 **Goal:** Walk through the equations, explain the biological meaning of every term, explain the 1D reduction, and explain how the models are validated.

### Word-for-Word Script:
> "Now, let us examine the mathematical methodology and simulation pipeline.
> 
> On the left, we see the governing equations for our three models:
> 
> **First, Model 1—The Biophysical Recurrent Attractor Network in $\texttt{MOs}$:**
> We model two competing neural pools: Pool $L$ for left choices and Pool $R$ for right choices. 
> The firing rate $r_i(t)$ obeys a non-linear differential equation:
> * The term **$-r_i$** represents intrinsic decay or leak.
> * **$\tau$** is the effective network time constant, set between 50 to 100 milliseconds, reflecting slow NMDA receptor kinetics essential for temporal integration.
> * **$\Phi$** is the non-linear neuronal activation function—a sigmoid F-I curve saturating at 60 Hertz.
> * Inside $\Phi$, each pool has **recurrent self-excitation $w_{\text{rec}}$**, providing positive feedback to maintain evidence in working memory.
> * Each pool exerts **mutual cross-inhibition $w_{\text{inh}}$** on the other via GABAergic interneurons. Because $w_{\text{inh}} > w_{\text{rec}}$, the circuit forms a bistable 'winner-take-all' energy landscape.
> * Crucially, the sensory input $I_L^{\text{sensory}}(t)$ is **not** an artificial step function; it directly incorporates the **trial-averaged Neuropixels firing rates recorded in mouse $\texttt{VISp}$**, scaled by feedforward synaptic efficacy $J_{\text{sens}}$.
> * A motor decision is registered when either firing rate crosses a 30 Hertz motor execution threshold.
> 
> **Second, Model 2—Cognitive Accumulators:**
> * We implement the **Leaky Competing Accumulator (LCA)**, where evidence variables $x_L$ and $x_R$ integrate sensory inputs with intrinsic decay rate $k$ and mutual suppression $\beta$.
> * In the limiting case where leak and competition are absent, this collapses to the **classic Drift Diffusion Model (DDM)**, where a single decision variable $y(t)$ drifts toward absorbing boundaries at plus or minus $a$ with drift rate $v(\Delta c)$.
> 
> **Third, Model 3—The Analytical Bridge (The Slow-Manifold Reduction):**
> Following Wong and Wang (2006), we define the decision variable as the difference in firing rates: $y = r_L - r_R$. 
> Near the bifurcation point, the sum variable $s = r_L + r_R$ relaxes very quickly along the fast manifold to a quasi-steady state $s^*$. Projecting the 2D dynamics onto the 1D slow manifold yields an effective Langevin diffusion equation:
> $$\frac{dy}{dt} \approx -\lambda y + v_{\text{eff}}(\Delta c) + \sqrt{2}\sigma\xi(t)$$
> 
> Where the effective decay rate $\lambda$ is given by:
> $$\lambda = \frac{1}{\tau} \left[ 1 - \Phi'(s^*)(w_{\text{rec}} + w_{\text{inh}}) \right]$$
> 
> This equation is profound because it unifies biology and cognition:
> * When $w_{\text{rec}} + w_{\text{inh}} \approx 1/\Phi'(s^*)$, the effective decay $\lambda$ vanishes. **The biophysical circuit operates as a perfect, lossless integrator—behaving identically to Ratcliff's Drift Diffusion Model!**
> * When $\lambda > 0$, the system acts as a leaky accumulator; and when $\lambda < 0$, it operates in an unstable, rapid bistable commitment regime.
> 
> **Simulation Protocol & Quantitative Benchmarking:**
> * We simulate all differential equations using the **Euler-Maruyama numerical scheme** with a 1-millisecond time step across 10,000 trials per contrast condition.
> * We fit the DDM and LCA to mouse reaction times and choices using Maximum Likelihood Estimation via `PyDDM`.
> * We evaluate model fit using the **Bayesian Information Criterion (BIC)** to penalize excess parameters, and two-sample **Kolmogorov-Smirnov (KS) tests** to compare synthetic vs. empirical reaction time histograms for both correct and error trials.
> * Finally, we project real $\texttt{MOs}$ spike trains into PCA space and benchmark simulated state-space trajectories using **Dynamic Time Warping (DTW)** to measure geometric alignment and bifurcation onset times."

*(Click to Slide 5)*

---

## Slide 5: Novelty, References & Repositories
⏱ **Target Time: 6:50 – 8:10 (1 min 20 sec)**  
🎯 **Goal:** Emphasize project originality, explain in-silico lesions, and showcase open science assets.

### Word-for-Word Script:
> "On Slide 5, we highlight the novelty of this project and its foundational literature.
> 
> Our work goes well beyond simple model reproduction through four key contributions:
> 1. **Dual-Scale Integration:** We bridge real Neuropixels electrophysiology from sensory cortex ($\texttt{VISp}$) into a biophysical motor attractor ($\texttt{MOs}$) and reduce it to cognitive diffusion.
> 2. **Three-Way Formal Model Comparison:** We benchmark classic DDM versus LCA versus the Attractor network using BIC and KS goodness-of-fit metrics.
> 3. **Mechanistic In-Silico Circuit Lesions:** Rather than just fitting curves, we perform virtual experiments. By knocking down mutual inhibition ($w_{\text{inh}} \to 0$), we test whether the loss of competitive inhibition causes co-activation of competing pools—providing a biophysical explanation for mouse choice lapses and timeouts.
> 4. **Decoders as Validation Tools:** We retrain linear decoders on synthetic spikes to verify that information latencies in our generative model match empirical biological latencies.
> 
> Our theoretical framework builds on seminal foundations:
> * Wong and Wang (2006) for recurrent attractor integration;
> * Machens, Romo, and Brody (2005) for mutual inhibition dynamics;
> * Usher and McClelland (2001) for the Leaky Competing Accumulator; and
> * Steinmetz et al. (2019) for the empirical Neuropixels dataset.
> 
> All simulation code, data preprocessing pipelines, and analysis notebooks will be maintained in a clean, reproducible GitHub repository using NumPy, SciPy, PyDDM, and Scikit-learn."

*(Click to Slide 6)*

---

## Slide 6: Timeline, Key Milestones & Closing
⏱ **Target Time: 8:10 – 8:50 (40 seconds)**  
🎯 **Goal:** Show that you have a realistic, well-planned execution timeline and open the floor to questions.

### Word-for-Word Script:
> "To conclude, our work plan is structured into three clear phases to ensure full execution:
> * **Phase 1 (completed by Mid-Evaluation):** Implements baseline Euler-Maruyama numerical simulators in Python and preprocesses the Steinmetz dataset to extract $\texttt{VISp}$ inputs and $\texttt{MOs}$ PCA targets.
> * **Phase 2 (Late October):** Focuses on fitting cognitive models via PyDDM, calculating BIC and KS test comparisons, deriving the slow-manifold parameter mapping, and computing DTW trajectory alignment.
> * **Phase 3 (Mid-November):** Executes in-silico circuit perturbations—specifically inhibition knockdown and noise titration—and sliding-window decoders, culminating in an 8-page comprehensive final report, documented GitHub repository, and live demo.
> 
> Thank you very much for your time and attention. I am now very happy to take your questions and discuss the project."

*(Done! Total elapsed time: ~8 minutes 45 seconds. Perfect!)*

---

## Pro-Tips for Presenting Tomorrow:

1. **Keep a Steady, Conversational Pace:**
   * Do not rush through the equations. When explaining Slide 4, point to the terms on the screen (e.g., *"Here, $-r_i$ is the leak, while $w_{\text{rec}}$ is the recurrent excitation..."*). This projects immense confidence.
2. **If You Are Running Ahead of Time (Under 7 mins):**
   * Spend an extra 30 seconds on Slide 4 explaining the **$\lambda$ formula**: explain in detail what happens when $\lambda = 0$ (perfect DDM) versus $\lambda > 0$ (leaky memory) versus $\lambda < 0$ (bistability).
3. **If You Are Running Behind Time (Approaching 8.5 mins):**
   * On Slide 5, summarize the novelty in 30 seconds rather than reading all four bullet points in full detail.
4. **Physical Cue:**
   * Have a timer or phone running on the podium facing you so you can glance at your elapsed time without looking stressed.
