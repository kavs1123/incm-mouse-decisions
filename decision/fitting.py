"""Simulated binned-likelihood fits, shared by all three models so AIC/BIC are comparable.

Each trial contributes P(choice, RT bin | c_L, c_R, decided within the RT window).
Bins are the mouse's own RT deciles.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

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
MODELS = tuple(BOUNDS)
N_BINS = 10
N_FIT = 1500
N_SCORE = 20000


def fit_trials(trials):
    return trials[trials.valid_rt].reset_index(drop=True)


class Objective:
    def __init__(self, model, trials, drive, n_sim=N_FIT, seed=C.SEED):
        self.model = model
        self.names = list(BOUNDS[model])
        self.n_sim = n_sim
        self.seed = seed
        self.traces = M.drive_traces(drive, C.RT_MAX)
        self.edges = np.quantile(trials.rt, np.linspace(0, 1, N_BINS + 1))
        self.edges[0], self.edges[-1] = C.RT_MIN, C.RT_MAX + 1e-9
        self.conditions = sorted({(float(a), float(b))
                                  for a, b in zip(trials.contrast_left, trials.contrast_right)})
        self.counts = np.zeros((len(self.conditions), 2, N_BINS))
        for i, (cl, cr) in enumerate(self.conditions):
            t = trials[(trials.contrast_left == cl) & (trials.contrast_right == cr)]
            for j, side in enumerate((1, -1)):
                self.counts[i, j] = np.histogram(t.rt[t.response == side], self.edges)[0]
        self.n_trials = int(self.counts.sum())

    def params(self, x):
        return dict(zip(self.names, map(float, x)))

    def cell_probs(self, params, n, seed):
        probs = np.empty_like(self.counts)
        for i, (cl, cr) in enumerate(self.conditions):
            choice, rt, _ = M.simulate(self.model, params, cl, cr, n, seed + i, self.traces)
            for j, side in enumerate((1, -1)):
                probs[i, j] = np.histogram(rt[choice == side], self.edges)[0]
        # +0.5 per cell keeps log finite when the model never lands in a cell
        probs += 0.5
        return probs / probs.sum(axis=(1, 2), keepdims=True)

    def log_likelihood(self, params, n=None, seed=None):
        probs = self.cell_probs(params, n or self.n_sim, self.seed if seed is None else seed)
        return float((self.counts * np.log(probs)).sum())

    def __call__(self, x):
        return -self.log_likelihood(self.params(x))


def fit_one(model, mouse, maxiter=40, popsize=10):
    trials = fit_trials(data.load_trials())
    if mouse != "all":
        trials = trials[trials.mouse == mouse]
    obj = Objective(model, trials, data.load_drive())
    start = time.perf_counter()
    result = differential_evolution(obj, list(BOUNDS[model].values()), maxiter=maxiter,
                                    popsize=popsize, tol=1e-4, seed=C.SEED, polish=False,
                                    init="sobol")
    params = obj.params(result.x)
    ll = obj.log_likelihood(params, N_SCORE, seed=C.SEED + 10_000)
    k, n = len(params), obj.n_trials
    return {"mouse": mouse, "model": model, "n_trials": n, "k": k, "ll": ll,
            "aic": 2 * k - 2 * ll, "bic": k * np.log(n) - 2 * ll,
            "ll_fit": -result.fun, "n_evals": result.nfev,
            "seconds": round(time.perf_counter() - start, 1), "params": json.dumps(params)}


def _fit_job(job):
    return fit_one(*job)


def fit_all(mice=None, models=MODELS, workers=8, refit=False):
    """Fits run in parallel; each result is appended to fits.csv as soon as it finishes.

    Fits already in fits.csv are skipped unless refit=True, so a crashed run can be resumed.
    """
    if mice is None:
        mice = sorted(data.load_trials().mouse.unique())
    path = C.TABLES / "fits.csv"
    C.TABLES.mkdir(parents=True, exist_ok=True)
    if refit and path.exists():
        path.unlink()
    done = set()
    if path.exists():
        done = set(zip(*pd.read_csv(path, usecols=["model", "mouse"]).T.values))
    # slowest model first so the pool stays busy
    jobs = [(model, mouse) for model in ("attractor", "lca", "ddm") if model in models
            for mouse in mice if (model, mouse) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} fits to run, {len(done)} already in {path.name}",
          flush=True)
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        futures = {pool.submit(_fit_job, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(jobs)}] {row['model']:9s} {row['mouse']:10s}"
                  f" LL {row['ll']:9.1f}  BIC {row['bic']:9.1f}  ({row['n_evals']} evals, "
                  f"{row['seconds'] / 60:.0f} min)", flush=True)
    return load_fits()


def load_fits():
    fits = pd.read_csv(C.TABLES / "fits.csv")
    fits["params"] = fits.params.map(json.loads)
    return fits
