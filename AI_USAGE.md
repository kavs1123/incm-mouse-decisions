# AI tool usage

The course requires disclosure of generative AI use. This file records it.

**Tool:** Claude Code (Anthropic), used in VS Code.

**What it did, under my direction:**

- Organised the project folder and set up the git repository and Python environment.
- Inspected the Steinmetz dataset and wrote the code that downloads, checks and preprocesses it
  (`decision/data.py`, `decision/config.py`).
- Wrote the DDM, LCA and attractor simulators (`decision/models.py`), the fixed-point and
  slow-manifold analysis (`decision/dynamics.py`, `decision/bridge.py`), the fitting and
  evaluation code (`decision/fitting.py`, `decision/evaluation.py`), the neural benchmark,
  decoders and lesions (`decision/neural.py`, `decision/decoders.py`, `decision/lesions.py`),
  the figures (`decision/figures_*.py`, `decision/results.py`, `decision/plotting.py`), the tests,
  `run.py` and the README.
- Flagged problems in the original proposal and proposed fixes (see "Changes from the proposal"
  in the README), for example the zero-latency sensory input and the noise formulation.

**Decisions I made:** model choice and research questions (from my proposal); mirroring the
contralateral VISp response because only the left hemisphere was recorded; the reaction-time
filter (100–1500 ms, direction matching the choice); fitting left/right choices only and
analysing no-go trials separately; accepting the proposed fixes above.

**My responsibility:** I reviewed the code and results, and I can explain the modelling choices,
code and results.
