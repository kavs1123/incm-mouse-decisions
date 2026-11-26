"""Compare fitted models with the mice: synthetic datasets, KS tests, no-go check."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config as C
from . import data
from . import fitting as Fi
from . import models as M

OVERSAMPLE = 10


def synthetic(model, params, mouse_trials, traces, n_sim=4000, seed=C.SEED + 20_000):
    """OVERSAMPLE x as many simulated trials per contrast pair as the mouse had (all outcomes)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, ((cl, cr), g) in enumerate(mouse_trials.groupby(["contrast_left", "contrast_right"])):
        choice, rt, _ = M.simulate(model, params, cl, cr, n_sim, seed + i, traces)
        idx = rng.integers(0, n_sim, len(g) * OVERSAMPLE)
        rows.append(pd.DataFrame({"contrast_left": cl, "contrast_right": cr,
                                  "response": choice[idx].astype(int), "rt": rt[idx]}))
    out = pd.concat(rows, ignore_index=True)
    out["delta_c"] = out.contrast_left - out.contrast_right
    in_window = (out.rt >= C.RT_MIN) & (out.rt <= C.RT_MAX)
    out["valid_rt"] = (out.response != 0) & in_window
    return out


def all_synthetic(fits=None):
    fits = Fi.load_fits() if fits is None else fits
    trials = data.load_trials()
    traces = M.drive_traces(data.load_drive(), C.RT_MAX)
    out = []
    for _, row in fits.iterrows():
        sim = synthetic(row.model, row.params, trials[trials.mouse == row.mouse], traces)
        out.append(sim.assign(mouse=row.mouse, model=row.model))
    return pd.concat(out, ignore_index=True)


def outcome(df):
    return np.where(np.sign(df.delta_c) == df.response, "correct", "error")


def ks_table(trials, synth):
    rows = []
    for (mouse, model), sim in synth.groupby(["mouse", "model"]):
        real = trials[(trials.mouse == mouse) & trials.valid_rt & (trials.delta_c != 0)]
        sim = sim[sim.valid_rt & (sim.delta_c != 0)]
        for kind in ("correct", "error"):
            a, b = real.rt[outcome(real) == kind], sim.rt[outcome(sim) == kind]
            if len(a) < 5 or len(b) < 5:
                continue
            res = ks_2samp(a, b)
            rows.append({"mouse": mouse, "model": model, "outcome": kind, "n_data": len(a),
                         "ks_d": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)


def curves(df, valid_only=True):
    """Pooled psychometric, chronometric and no-go curves for one dataset (real or synthetic)."""
    moved = df[df.valid_rt] if valid_only else df[df.response != 0]
    psy = moved.groupby("delta_c").response.apply(lambda r: np.mean(r == 1)).rename("p_left")
    nodec = df.no_decision if "no_decision" in df else df.response == 0
    nogo = nodec.groupby(df.delta_c).mean().rename("p_nogo")
    nz = moved[moved.delta_c != 0].assign(abs_dc=lambda d: d.delta_c.abs(), outcome=outcome)
    chrono = nz.groupby(["abs_dc", "outcome"]).rt.median().rename("rt_median").reset_index()
    return psy.reset_index(), nogo.reset_index(), chrono


def bic_summary(fits):
    pivot = fits.pivot(index="mouse", columns="model", values="bic")
    delta = pivot.sub(pivot["ddm"], axis=0)
    best = pivot.idxmin(axis=1).value_counts()
    return pivot, delta, best
