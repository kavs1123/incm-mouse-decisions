"""MOs population trajectories and choice-divergence latency, for data and model."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import procrustes

from . import config as C
from . import data

WINDOW = (-0.1, 0.4)
CONDITIONS = (("L", "strong"), ("L", "weak"), ("R", "weak"), ("R", "strong"))
MIN_TRIALS = 3
SMOOTH_S = 0.02
N_PERM = 500


def window_bins():
    return np.flatnonzero((C.TIME >= WINDOW[0]) & (C.TIME < WINDOW[1]))


def condition_labels(trials):
    """(choice, strength) for correct moved trials with |delta_c| > 0, else None."""
    moved = trials.valid_rt & (trials.delta_c != 0) & (np.sign(trials.delta_c) == trials.response)
    choice = np.where(trials.response == 1, "L", "R")
    strength = np.where(trials.delta_c.abs() >= 0.5, "strong", "weak")
    return [(c, s) if m else None for c, s, m in zip(choice, strength, moved)]


def mos_sessions():
    s = data.load_sessions()
    return s[s.n_mos >= C.MIN_UNITS].session.tolist()


def session_psths(sid, trials, half=None):
    """Smoothed rates (Hz) per condition: (n_cond, units, time), or None if a condition is too rare.

    half=0/1 keeps alternate trials of each condition, for a split-half noise ceiling.
    """
    spks = data.load_units(sid, "MOs")[:, :, window_bins()]
    labels = condition_labels(trials)
    out = []
    for cond in CONDITIONS:
        idx = [i for i, lab in enumerate(labels) if lab == cond]
        if half is not None:
            idx = idx[half::2]
        if len(idx) < MIN_TRIALS:
            return None
        out.append(spks[:, idx].mean(axis=1) / C.BIN)
    return gaussian_filter1d(np.array(out, float), SMOOTH_S / C.BIN, axis=-1)


def pseudo_population(half=None, sessions=None):
    trials = data.load_trials()
    blocks, used = [], []
    for sid in sessions or mos_sessions():
        psth = session_psths(sid, trials[trials.session == sid].reset_index(drop=True), half)
        if psth is not None:
            blocks.append(psth)
            used.append(sid)
    pop = np.concatenate(blocks, axis=1)
    # soft normalisation (Churchland et al. 2012) so high-rate units don't dominate
    span = pop.max(axis=(0, 2), keepdims=True) - pop.min(axis=(0, 2), keepdims=True)
    return pop / (span + 5.0), used


def pca(pop, n=3):
    """pop: (cond, units, time). Returns scores (cond, time, n), explained-variance ratios."""
    X = pop.transpose(0, 2, 1).reshape(-1, pop.shape[1])
    X = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    scores = (X @ vt[:n].T).reshape(pop.shape[0], pop.shape[2], n)
    return scores, (s ** 2 / (s ** 2).sum())[:n]


def choice_axis_projection(pop):
    """Project onto mean(L conditions) - mean(R conditions) over 100-300 ms."""
    t = C.TIME[window_bins()]
    late = (t >= 0.1) & (t < 0.3)
    left = pop[[i for i, c in enumerate(CONDITIONS) if c[0] == "L"]].mean(0)
    right = pop[[i for i, c in enumerate(CONDITIONS) if c[0] == "R"]].mean(0)
    axis = (left - right)[:, late].mean(axis=1)
    axis /= np.linalg.norm(axis)
    centred = pop - pop.mean(axis=(0, 2), keepdims=True)
    return np.einsum("cut,u->ct", centred, axis)


def divergence_latency(responses, is_left, t, n_perm=N_PERM, alpha=0.01, run=3, seed=C.SEED):
    """First time |mean_L - mean_R| (summed over units) beats a label-shuffle null for `run` bins.

    responses: (trials, units, time). Shuffles happen within each block of `groups` if given.
    """
    def distance(labels):
        return np.linalg.norm(responses[labels].mean(0) - responses[~labels].mean(0), axis=0)

    rng = np.random.default_rng(seed)
    observed = distance(is_left)
    null = np.array([distance(rng.permutation(is_left)) for _ in range(n_perm)])
    above = observed > np.quantile(null, 1 - alpha, axis=0)
    above &= t >= 0
    for i in range(len(t) - run + 1):
        if above[i:i + run].all():
            return float(t[i]), observed, null
    return np.nan, observed, null


def session_latencies():
    """Choice-divergence latency per MOs session from single trials.

    Uses every valid moved trial, errors and equal-contrast ones included, so the left/right split
    is not identical to the stimulus side.
    """
    trials = data.load_trials()
    t = C.TIME[window_bins()]
    rows = []
    for sid in mos_sessions():
        tr = trials[trials.session == sid].reset_index(drop=True)
        keep = tr.valid_rt.to_numpy()
        if keep.sum() < 20:
            continue
        spks = data.load_units(sid, "MOs")[:, keep][:, :, window_bins()].astype(float) / C.BIN
        spks = gaussian_filter1d(spks, SMOOTH_S / C.BIN, axis=-1).transpose(1, 0, 2)
        spks /= spks.std(axis=(0, 2), keepdims=True) + 1.0
        is_left = tr.response.to_numpy()[keep] == 1
        latency, _, _ = divergence_latency(spks, is_left, t)
        rows.append({"session": sid, "n_units": spks.shape[1], "n_trials": int(keep.sum()),
                     "n_left": int(is_left.sum()), "latency": latency,
                     "median_rt": float(tr.rt[keep].median())})
    return pd.DataFrame(rows)


def dtw(a, b):
    """Dynamic time warping distance between two (time, dims) trajectories."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def align(empirical, model):
    """Procrustes-align model trajectories to empirical ones; both (cond, time, dims).

    Returns disparity (1 - R^2 after optimal shift/rotation/scale) and aligned arrays.
    """
    shape = empirical.shape
    e, m, disparity = procrustes(empirical.reshape(-1, shape[-1]), model.reshape(-1, shape[-1]))
    return disparity, e.reshape(shape), m.reshape(shape)


def simulate_session(sid, params, traces, seed=C.SEED, model="attractor"):
    """Re-run one session's valid trials (their contrast pairs) through a fitted attractor or LCA.

    Returns trajectories on the data's time bins (trials, time, 2), model choices and RTs,
    keeping only trials where the model also decided inside the RT window. LCA accumulators are
    divided by 2 x threshold so that, like the attractor's u, the decision threshold sits at 0.5.
    """
    from . import models as M
    trials = data.load_trials()
    tr = trials[(trials.session == sid) & trials.valid_rt]
    n_pre = int(round(-WINDOW[0] / C.BIN))
    n_post = len(window_bins()) - n_pre
    t_max = n_post * C.BIN + params["ter"]
    trajs, choices, rts, cls, crs = [], [], [], [], []
    for i, ((cl, cr), g) in enumerate(tr.groupby(["contrast_left", "contrast_right"])):
        n = len(g)
        choice, rt, traj = M.simulate(model, params, cl, cr, n, seed + i, traces,
                                      t_max=max(t_max, C.RT_MAX), n_record=n)
        if model == "lca":
            traj = traj / (2 * params["threshold"])
        rest = np.repeat(traj[:, :1], n_pre, axis=1)
        trajs.append(np.concatenate([rest, traj[:, :n_post]], axis=1))
        choices.append(choice)
        rts.append(rt)
        cls += [cl] * n
        crs += [cr] * n
    traj, choice, rt = np.concatenate(trajs), np.concatenate(choices), np.concatenate(rts)
    keep = (choice != 0) & (rt >= C.RT_MIN) & (rt <= C.RT_MAX)
    sim = pd.DataFrame({"contrast_left": cls, "contrast_right": crs, "response": choice, "rt": rt})
    sim["delta_c"] = sim.contrast_left - sim.contrast_right
    sim["valid_rt"] = keep
    return traj[keep], sim[keep].reset_index(drop=True)


def model_condition_means(sessions, params_by_session, traces, model="attractor"):
    """Model counterpart of pseudo_population: mean (u_L, u_R) per condition, (cond, time, 2)."""
    sums = np.zeros((len(CONDITIONS), len(window_bins()), 2))
    counts = np.zeros(len(CONDITIONS))
    for sid in sessions:
        traj, sim = simulate_session(sid, params_by_session[sid], traces, model=model)
        for lab, tr in zip(condition_labels(sim), traj):
            if lab is not None:
                k = CONDITIONS.index(lab)
                sums[k] += tr
                counts[k] += 1
    return sums / counts[:, None, None]


def model_latencies(params_by_session, traces, model="attractor"):
    """Same test as session_latencies, on Poisson spikes from as many model units as were recorded."""
    from .decoders import model_spikes
    t = C.TIME[window_bins()]
    sessions = data.load_sessions().set_index("session")
    rows = []
    for sid, params in params_by_session.items():
        traj, sim = simulate_session(sid, params, traces, model=model)
        is_left = sim.response.to_numpy() == 1
        if len(sim) < 20 or is_left.all() or not is_left.any():
            rows.append({"session": sid, "model_latency": np.nan, "model_n_trials": len(sim),
                         "model_median_rt": np.nan})
            continue
        spks = model_spikes(traj, n_units=int(sessions.n_mos[sid])) / C.BIN
        spks = gaussian_filter1d(spks, SMOOTH_S / C.BIN, axis=-1)
        spks /= spks.std(axis=(0, 2), keepdims=True) + 1.0
        latency, _, _ = divergence_latency(spks, is_left, t)
        rows.append({"session": sid, "model_latency": latency, "model_n_trials": len(sim),
                     "model_median_rt": float(sim.rt.median())})
    return pd.DataFrame(rows)
