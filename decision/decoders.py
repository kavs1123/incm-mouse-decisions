"""Sliding-window choice decoders, used only to compare model and data, not as models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import data
from . import neural

WIN_BINS = 5
STEP_BINS = 2


def window_starts(n_bins):
    return np.arange(0, n_bins - WIN_BINS + 1, STEP_BINS)


def sliding_accuracy(counts, labels, seed=C.SEED):
    """counts: (trials, units, time bins). Returns window-centre times and CV accuracy."""
    t = C.TIME[neural.window_bins()]
    starts = window_starts(counts.shape[2])
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    acc = []
    for s in starts:
        X = counts[:, :, s:s + WIN_BINS].sum(axis=2)
        # balanced accuracy: chance is 0.5 even when one class dominates
        acc.append(cross_val_score(clf, X, labels, cv=folds, scoring="balanced_accuracy").mean())
    centres = t[starts] + (WIN_BINS * C.BIN) / 2
    return centres, np.array(acc)


def onset(centres, acc, n_trials, alpha=0.01, run=2):
    """First window from which accuracy beats a binomial chance bound for `run` windows."""
    from scipy.stats import binom
    bound = binom.ppf(1 - alpha, n_trials, 0.5) / n_trials
    above = (acc > bound) & (centres >= 0)
    for i in range(len(acc) - run + 1):
        if above[i:i + run].all():
            return float(centres[i])
    return np.nan


TARGETS = ("choice", "stimulus", "strength")


def target_labels(trials, target):
    """Trials to use and 0/1 labels: chose left; left contrast higher; |delta_c| >= 0.5."""
    if target == "choice":
        keep = trials.valid_rt.to_numpy()
        return keep, (trials.response.to_numpy()[keep] == 1).astype(int)
    keep = (trials.valid_rt & (trials.delta_c != 0)).to_numpy()
    dc = trials.delta_c.to_numpy()[keep]
    return keep, ((dc > 0) if target == "stimulus" else (np.abs(dc) >= 0.5)).astype(int)


def empirical(target="choice"):
    trials = data.load_trials()
    curves, rows = [], []
    for sid in neural.mos_sessions():
        tr = trials[trials.session == sid].reset_index(drop=True)
        keep, labels = target_labels(tr, target)
        if keep.sum() < 40 or min(labels.sum(), (1 - labels).sum()) < 10:
            continue
        counts = data.load_units(sid, "MOs")[:, keep][:, :, neural.window_bins()].transpose(1, 0, 2)
        centres, acc = sliding_accuracy(counts.astype(float), labels)
        curves.append(acc)
        rows.append({"session": sid, "n_trials": int(keep.sum()),
                     "onset": onset(centres, acc, int(keep.sum())), "peak": float(acc.max())})
    return centres, np.array(curves), pd.DataFrame(rows)


def model_spikes(traj, n_units=40, r_max=60.0, baseline=5.0, seed=C.SEED):
    """Poisson spikes from random non-negative mixtures of u_L and u_R. traj: (trials, time, 2)."""
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet([0.5, 0.5], size=n_units)
    rates = baseline + r_max * np.einsum("ntk,uk->nut", traj, weights)
    return rng.poisson(rates * C.BIN).astype(float)
