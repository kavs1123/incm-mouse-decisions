# AI tool usage

The course requires disclosure of generative AI use. This file records it.

**Tool:** Claude Code (Anthropic), used in VS Code.

**What AI did, under my direction:**

- Organised the project folder and set up the git repository and Python environment.
- Inspected the Steinmetz dataset and wrote the code that downloads, checks and preprocesses it
  (`decision/data.py`, `decision/config.py`).
- Wrote the fitting and evaluation code (`decision/fitting.py`, `decision/evaluation.py`), the neural benchmark,
  decoders and lesions (`decision/neural.py`, `decision/decoders.py`, `decision/lesions.py`),
  the figures (`decision/figures_*.py`, `decision/results.py`, `decision/plotting.py`), the tests,
  `run.py` and the README.

- Flagged problems in the original proposal and proposed fixes (see "Changes from the proposal"
  in the README), for example the zero-latency sensory input and the noise formulation.

- Found and fixed a flaw in its own first likelihood (models could score well by almost never
  deciding), added the lapse parameter, and wrote the model-recovery, group-statistics,
  simulation-noise and follow-up analyses (`decision/recovery.py`, `decision/extras.py`).

**What I did / Decisions I made:**

- Wrote the DDM, LCA and attractor simulators (`decision/models.py`).
- Wrote the fixed-point and slow-manifold analysis (`decision/dynamics.py`, `decision/bridge.py`).
- Modelling and conceptual decisions: model choice and research questions (from my proposal); mirroring the
  contralateral VISp response because only the left hemisphere was recorded; the reaction-time
  filter (100–1500 ms, direction matching the choice); fitting left/right choices only and
  analysing no-go trials separately (later replaced, at my choice, by a likelihood that includes
  no-decision trials); adding a lapse parameter and keeping the no-lapse results as a variant;
  choosing which follow-up analyses to run; accepting the proposed fixes above.

**My responsibility:** I reviewed the code and results, and I can explain the modelling choices,
code and results.
