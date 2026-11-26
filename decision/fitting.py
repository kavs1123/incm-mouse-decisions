"""Simulated binned-likelihood fits, shared by all three models so AIC/BIC are comparable.

Each trial falls in one of 2 x 10 + 1 cells per (c_L, c_R): left or right choice x the mouse's own
RT deciles, or "no decision by 1.5 s" (no-go, or a matching move after 1.5 s). The extra cell stops
a model from scoring well by almost never deciding, which a decided-only likelihood allows.

With lapse=True every model gets one more parameter: the probability that a trial is a lapse
(disengaged, no decision), mixed into the cell probabilities analytically.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from . import config as C
from . import data
from . import models as M
from .system import disable_efficiency_mode

BOUNDS = {
    "ddm": {"v_max": (0.1, 15.0), "gamma": (0.2, 10.0), "a": (0.2, 3.0), "z": (-0.8, 0.8),
            "ter": (0.05, 0.40)},
    "lca": {"i0": (0.0, 5.0), "gain": (0.5, 40.0), "leak": (0.0, 15.0), "inhibition": (0.0, 15.0),
            "threshold": (0.2, 3.0), "bias": (-5.0, 5.0), "ter": (0.05, 0.40)},
    "attractor": {"j_sens": (0.2, 3.0), "alpha": (0.0, 2.0), "sigma": (0.2, 3.0),
                  "w_rec": (0.8, 2.2), "w_inh": (1.0, 3.0), "i0": (0.0, 0.8),
                  "bias": (-0.5, 0.5), "ter": (0.05, 0.40)},
}
LAPSE_BOUNDS = (0.0, 0.8)
MODELS = tuple(BOUNDS)
N_BINS = 10
N_FIT = 1500
N_POLISH = 3000
N_SCORE = 20000
SCORE_SEED = C.SEED + 10_000


def bounds(model, lapse):
    return {**BOUNDS[model], "lapse": LAPSE_BOUNDS} if lapse else dict(BOUNDS[model])


def no_decision(trials):
    """No-go, or a move after the 1.5 s window in the direction of the recorded choice."""
    late = (trials.response != 0) & (trials.rt > C.RT_MAX) & (trials.rt_direction == trials.response)
    return (trials.response == 0) | late


def fit_trials(trials):
    """Valid-RT trials plus no-decision trials; early, mismatched or unmeasured moves are dropped."""
    nodec = no_decision(trials)
    keep = trials.valid_rt | nodec
    return trials[keep].assign(no_decision=nodec[keep]).reset_index(drop=True)


def mouse_trials(mouse):
    trials = fit_trials(data.load_trials())
    return trials if mouse == "all" else trials[trials.mouse == mouse]


class Objective:
    def __init__(self, model, trials, drive, n_sim=N_FIT, seed=C.SEED, lapse=False):
        self.model = model
        self.names = list(bounds(model, lapse))
        self.n_sim = n_sim
        self.seed = seed
        self.traces = M.drive_traces(drive, C.RT_MAX)
        decided = trials[~trials.no_decision]
        self.edges = np.quantile(decided.rt, np.linspace(0, 1, N_BINS + 1))
        self.edges[0], self.edges[-1] = C.RT_MIN, C.RT_MAX + 1e-9
        self.conditions = sorted({(float(a), float(b))
                                  for a, b in zip(trials.contrast_left, trials.contrast_right)})
        self.counts = np.zeros((len(self.conditions), 2 * N_BINS + 1))
        for i, (cl, cr) in enumerate(self.conditions):
            t = trials[(trials.contrast_left == cl) & (trials.contrast_right == cr)]
            self.counts[i] = self._cells(t.response.to_numpy(), t.rt.to_numpy(),
                                         t.no_decision.to_numpy())
        self.n_trials = int(self.counts.sum())

    def _cells(self, choice, rt, nodec):
        left = np.histogram(rt[(choice == 1) & ~nodec], self.edges)[0]
        right = np.histogram(rt[(choice == -1) & ~nodec], self.edges)[0]
        return np.concatenate([left, right, [nodec.sum()]])

    def params(self, x):
        return dict(zip(self.names, map(float, x)))

    def cell_probs(self, params, n, seed):
        sim_params = {k: v for k, v in params.items() if k != "lapse"}
        probs = np.empty_like(self.counts)
        for i, (cl, cr) in enumerate(self.conditions):
            choice, rt, _ = M.simulate(self.model, sim_params, cl, cr, n, seed + i, self.traces)
            # model decisions before 100 ms have no data counterpart (early moves are dropped)
            keep = (choice == 0) | (rt >= C.RT_MIN)
            probs[i] = self._cells(choice[keep], rt[keep], (choice[keep] == 0) | (rt[keep] > C.RT_MAX))
        # +0.5 per cell keeps log finite when the model never lands in a cell
        probs += 0.5
        probs /= probs.sum(axis=1, keepdims=True)
        lapse = params.get("lapse", 0.0)
        probs *= 1 - lapse
        probs[:, -1] += lapse
        return probs

    def log_likelihood(self, params, n=None, seed=None):
        probs = self.cell_probs(params, n or self.n_sim, self.seed if seed is None else seed)
        return float((self.counts * np.log(probs)).sum())

    def __call__(self, x):
        return -self.log_likelihood(self.params(x))


def fit_dataset(model, trials, lapse, maxiter=40, popsize=10, label=None):
    obj = Objective(model, trials, data.load_drive(), lapse=lapse)
    start = time.perf_counter()
    result = differential_evolution(obj, list(bounds(model, lapse).values()), maxiter=maxiter,
                                    popsize=popsize, tol=1e-4, seed=C.SEED, polish=False,
                                    init="sobol")
    params = obj.params(result.x)
    ll = obj.log_likelihood(params, N_SCORE, seed=SCORE_SEED)
    k, n = len(params), obj.n_trials
    return {"mouse": label, "model": model, "n_trials": n, "k": k, "ll": ll,
            "aic": 2 * k - 2 * ll, "bic": k * np.log(n) - 2 * ll,
            "ll_fit": -result.fun, "n_evals": result.nfev,
            "seconds": round(time.perf_counter() - start, 1), "params": json.dumps(params)}


def fit_one(model, mouse, lapse=False, maxiter=40, popsize=10):
    return fit_dataset(model, mouse_trials(mouse), lapse, maxiter, popsize, label=mouse)


def _fit_job(job):
    return fit_one(*job)


def fit_all(mice=None, models=MODELS, workers=8, refit=False, lapse=False, table="fits.csv"):
    """Fits run in parallel; each result is appended to `table` as soon as it finishes.

    Fits already in the table are skipped unless refit=True, so a crashed run can be resumed.
    """
    if mice is None:
        mice = sorted(data.load_trials().mouse.unique())
    path = C.TABLES / table
    C.TABLES.mkdir(parents=True, exist_ok=True)
    if refit and path.exists():
        path.unlink()
    done = set()
    if path.exists():
        done = set(zip(*pd.read_csv(path, usecols=["model", "mouse"]).T.values))
    # slowest model first so the pool stays busy
    jobs = [(model, mouse, lapse) for model in ("attractor", "lca", "ddm") if model in models
            for mouse in mice if (model, mouse) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} fits to run (lapse={lapse}), {len(done)} already "
          f"in {path.name}", flush=True)
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        futures = {pool.submit(_fit_job, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(jobs)}] {row['model']:9s} {row['mouse']:10s}"
                  f" LL {row['ll']:9.1f}  BIC {row['bic']:9.1f}  ({row['n_evals']} evals, "
                  f"{row['seconds'] / 60:.0f} min)", flush=True)
    return load_fits(path)


def polish_dataset(model, trials, params, ll_before, maxfev=300, step_frac=0.1):
    """Nelder-Mead from the DE optimum, at a larger simulation size.

    Kept only if the re-scored likelihood (same scoring seed as the DE result) improves.
    Whether the lapse parameter is fitted follows from `params`.
    """
    lapse = "lapse" in params
    obj = Objective(model, trials, data.load_drive(), n_sim=N_POLISH, lapse=lapse)
    box = np.array(list(bounds(model, lapse).values()))
    x0 = np.array([params[k] for k in obj.names])
    step = step_frac * (box[:, 1] - box[:, 0])
    # step towards the middle of the range so a parameter at its bound still moves
    direction = np.where(x0 + step <= box[:, 1], 1.0, -1.0)
    simplex = [x0] + [x0 + np.eye(len(x0))[i] * step * direction for i in range(len(x0))]
    start = time.perf_counter()
    res = minimize(obj, x0, method="Nelder-Mead", bounds=box,
                   options={"initial_simplex": np.array(simplex), "maxfev": maxfev,
                            "xatol": 1e-3, "fatol": 0.5})
    new = obj.params(res.x)
    ll_new = obj.log_likelihood(new, N_SCORE, seed=SCORE_SEED)
    better = ll_new > ll_before
    return {"params": new if better else params, "ll": ll_new if better else ll_before,
            "ll_before": ll_before, "ll_polish": ll_new, "polished": better,
            "polish_evals": res.nfev, "polish_seconds": round(time.perf_counter() - start, 1)}


def polish_one(model, mouse, params, ll_before, maxfev=300, step_frac=0.1):
    out = polish_dataset(model, mouse_trials(mouse), params, ll_before, maxfev, step_frac)
    return {"model": model, "mouse": mouse, **out}


def _polish_job(job):
    return polish_one(*job)


def polish_all(workers=10, step_frac=0.1, table="fits.csv"):
    """Refine every saved fit in place, starting from the current table.

    Can be run repeatedly; the original DE-only table is kept once as <table>_de.csv.
    """
    path = C.TABLES / table
    backup = C.TABLES / table.replace(".csv", "_de.csv")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    fits = pd.read_csv(path)
    fits["params"] = fits.params.map(json.loads)
    if "ll_de" not in fits:
        fits["ll_de"] = fits.ll
    jobs = [(r.model, r.mouse, r.params, r.ll, 300, step_frac) for r in fits.itertuples()]
    print(f"{time.strftime('%H:%M:%S')} polishing {len(jobs)} fits (step {step_frac:.0%} of range)",
          flush=True)
    rows = []
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        futures = [pool.submit(_polish_job, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            rows.append(r)
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(jobs)}] {r['model']:9s} {r['mouse']:10s}"
                  f" LL {r['ll_before']:9.1f} -> {r['ll_polish']:9.1f}"
                  f" {'kept' if r['polished'] else 'not better'} ({r['polish_seconds'] / 60:.0f} min)",
                  flush=True)
    polished = pd.DataFrame(rows).set_index(["model", "mouse"])
    fits = fits.set_index(["model", "mouse"])
    fits["polished"] = fits.get("polished", False) | polished["polished"]
    for col in ("ll", "polish_evals"):
        fits[col] = polished[col]
    fits["params"] = polished["params"].map(json.dumps)
    fits["aic"] = 2 * fits.k - 2 * fits.ll
    fits["bic"] = fits.k * np.log(fits.n_trials) - 2 * fits.ll
    fits.reset_index().to_csv(path, index=False)
    return load_fits(path)


def rescore(model, trials, params, seeds):
    """Log-likelihood of fixed parameters under several simulation seeds (no refitting)."""
    obj = Objective(model, trials, data.load_drive(), lapse="lapse" in params)
    return [obj.log_likelihood(params, N_SCORE, seed=s) for s in seeds]


def load_fits(path=None):
    fits = pd.read_csv(path or C.TABLES / "fits.csv")
    fits["params"] = fits.params.map(json.loads)
    return fits
