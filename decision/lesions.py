"""In-silico perturbations of a fitted attractor network."""
import numpy as np
import pandas as pd

from . import bridge as B
from . import config as C
from . import models as M

SWEEPS = {
    "w_inh": [1.0, 0.75, 0.5, 0.25, 0.0],
    "w_rec": [0.7, 0.85, 1.0, 1.15, 1.3],
    "sigma": [0.25, 0.5, 1.0, 1.5, 2.0],
}


def behaviour(params, traces, n=2000, seed=C.SEED, pairs=None):
    """Summary statistics over all contrast pairs (or the given ones), weighted equally."""
    pairs = pairs or [(cl, cr) for cl in C.CONTRASTS for cr in C.CONTRASTS]
    rows = []
    for i, (cl, cr) in enumerate(pairs):
        choice, rt, _ = M.simulate("attractor", params, cl, cr, n, seed + i, traces)
        moved = choice != 0
        dc = cl - cr
        rows.append({"cl": cl, "cr": cr, "dc": dc, "p_nogo": 1 - moved.mean(),
                     "p_left": np.mean(choice[moved] == 1) if moved.any() else np.nan,
                     "correct": np.mean(choice[moved] == np.sign(dc)) if moved.any() and dc else np.nan,
                     "rt_median": np.nanmedian(rt[moved]) if moved.any() else np.nan,
                     "rt_p90": np.nanpercentile(rt[moved], 90) if moved.any() else np.nan})
    return pd.DataFrame(rows)


def summarise(df):
    strong = df[df.dc.abs() >= 0.75]
    return {"accuracy": df.correct.mean(), "p_nogo": df.p_nogo.mean(),
            "lapse": 1 - strong.correct.mean(), "rt_median": df.rt_median.mean(),
            "rt_p90": df.rt_p90.mean(), "p_nogo_zero": df[(df.cl == 0) & (df.cr == 0)].p_nogo.iloc[0]}


def sweep(params, traces, name, n=2000):
    rows = []
    for scale in SWEEPS[name]:
        p = {**params, name: params[name] * scale}
        stats = summarise(behaviour(p, traces, n))
        il, ir = B.stimulus_inputs(0.5, 0.5, traces, {**M.DEFAULTS["attractor"], **p})
        stats.update({"parameter": name, "scale": scale, "value": p[name],
                      "lambda_equal_05": B.operating_point(il, ir, {**M.DEFAULTS["attractor"], **p})["lambda"]})
        rows.append(stats)
    return pd.DataFrame(rows)


def coactivation(params, traces, cl=0.5, cr=0.5, n=300, level=0.3):
    """Fraction of time both pools exceed `level` during 0-1 s, a marker of indecision."""
    _, _, traj = M.simulate("attractor", params, cl, cr, n, C.SEED, traces, t_max=1.0 + params["ter"],
                            n_record=n)
    both = (traj[..., 0] > level) & (traj[..., 1] > level)
    return float(np.nanmean(both))
