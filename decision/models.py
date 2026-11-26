"""Euler-Maruyama simulators for the DDM, LCA and two-pool attractor network.

Choices: +1 left, -1 right, 0 no bound/threshold reached before t_max.
RTs are decision times in seconds; callers add non-decision time.
"""
import numpy as np
from numba import njit

DT = 0.001


@njit(cache=True)
def ddm_trials(v, a, z, sigma, n, t_max, seed, dt=DT):
    """y(0) = z * a with z in (-1, 1); bounds at +a (left) and -a (right)."""
    np.random.seed(seed)
    choice = np.zeros(n, np.int8)
    rt = np.full(n, np.nan)
    steps = int(t_max / dt)
    noise = sigma * np.sqrt(dt)
    for i in range(n):
        y = z * a
        for k in range(steps):
            y += v * dt + noise * np.random.randn()
            if y >= a:
                choice[i] = 1
                rt[i] = (k + 1) * dt
                break
            if y <= -a:
                choice[i] = -1
                rt[i] = (k + 1) * dt
                break
    return choice, rt


@njit(cache=True)
def lca_trials(input_l, input_r, leak, inhibition, threshold, sigma, n, seed, n_record=0,
               record_every=10, dt=DT):
    """input_l/input_r: drive per time step; their length sets t_max.

    The first n_record trials run to the end and keep their (x_L, x_R) trajectory.
    """
    np.random.seed(seed)
    steps = input_l.shape[0]
    choice = np.zeros(n, np.int8)
    rt = np.full(n, np.nan)
    traj = np.full((n_record, steps // record_every, 2), np.nan)
    noise = sigma * np.sqrt(dt)
    for i in range(n):
        xl = 0.0
        xr = 0.0
        for k in range(steps):
            dl = (input_l[k] - leak * xl - inhibition * xr) * dt + noise * np.random.randn()
            dr = (input_r[k] - leak * xr - inhibition * xl) * dt + noise * np.random.randn()
            xl = max(0.0, xl + dl)
            xr = max(0.0, xr + dr)
            if choice[i] == 0 and (xl >= threshold or xr >= threshold):
                choice[i] = 1 if xl >= xr else -1
                rt[i] = (k + 1) * dt
                if i >= n_record:
                    break
            if i < n_record and k % record_every == record_every - 1:
                traj[i, k // record_every, 0] = xl
                traj[i, k // record_every, 1] = xr
    return choice, rt, traj


@njit(cache=True)
def sigmoid(x, theta, beta):
    return 1.0 / (1.0 + np.exp(-(x - theta) / beta))


@njit(cache=True)
def attractor_trials(input_l, input_r, tau, w_rec, w_inh, i0, theta, beta, sigma, tau_noise,
                     threshold, u_start, n, seed, n_record=0, record_every=10, dt=DT):
    """Rates are normalised to r / r_max, so threshold 0.5 = 30 Hz for r_max = 60 Hz.

    Noise is an Ornstein-Uhlenbeck current with stationary s.d. sigma (Wong & Wang 2006);
    white noise inside the sigmoid has no well-defined Euler limit.
    The first n_record trials run to the end and keep their (u_L, u_R) trajectory.
    """
    np.random.seed(seed)
    steps = input_l.shape[0]
    choice = np.zeros(n, np.int8)
    rt = np.full(n, np.nan)
    traj = np.full((n_record, steps // record_every, 2), np.nan)
    decay = dt / tau_noise
    kick = sigma * np.sqrt(2.0 * dt / tau_noise)
    for i in range(n):
        ul = u_start
        ur = u_start
        nl = sigma * np.random.randn()
        nr = sigma * np.random.randn()
        for k in range(steps):
            xl = w_rec * ul - w_inh * ur + input_l[k] + i0 + nl
            xr = w_rec * ur - w_inh * ul + input_r[k] + i0 + nr
            ul += dt / tau * (-ul + sigmoid(xl, theta, beta))
            ur += dt / tau * (-ur + sigmoid(xr, theta, beta))
            nl += -nl * decay + kick * np.random.randn()
            nr += -nr * decay + kick * np.random.randn()
            if choice[i] == 0 and (ul >= threshold or ur >= threshold):
                choice[i] = 1 if ul >= ur else -1
                rt[i] = (k + 1) * dt
                if i >= n_record:
                    break
            if i < n_record and k % record_every == record_every - 1:
                traj[i, k // record_every, 0] = ul
                traj[i, k // record_every, 1] = ur
    return choice, rt, traj


DEFAULTS = {
    "ddm": {"v_max": 3.0, "gamma": 2.0, "a": 0.8, "z": 0.0, "ter": 0.15},
    "lca": {"i0": 0.0, "gain": 12.0, "leak": 0.0, "inhibition": 2.0, "threshold": 1.0,
            "bias": 0.0, "ter": 0.15},
    "attractor": {"tau": 0.08, "w_rec": 1.5, "w_inh": 2.0, "i0": 0.3, "theta": 1.5,
                  "beta": 0.25, "j_sens": 1.0, "alpha": 0.5, "sigma": 1.0,
                  "tau_noise": 0.02, "threshold": 0.5, "bias": 0.0, "ter": 0.15},
}

def visual_latency(drive):
    """Time the full-contrast VISp response first reaches half its early peak."""
    t, full = drive["time"], drive["contra"][-1]
    early = (t > 0) & (t < 0.3)
    return float(t[early][np.argmax(full[early] >= 0.5 * full[early].max())])


def drive_traces(drive, t_max, dt=DT):
    """VISp contralateral drive per contrast at dt, scaled so the c=1 peak is 1.

    Everything before the VISp half-max latency is zeroed: the 20 ms smoothing leaks the response
    backwards in time. The "gate" entry is the matching on-switch for the nominal contrast term.
    """
    t = (np.arange(int(round(t_max / dt))) + 1) * dt
    early = (drive["time"] > 0) & (drive["time"] < 0.3)
    peak = drive["contra"][-1][early].max()
    gate = (t >= visual_latency(drive)).astype(float)
    traces = {float(c): gate * np.interp(t, drive["time"], drive["contra"][i] / peak)
              for i, c in enumerate(drive["contrasts"])}
    traces["gate"] = gate
    return traces


def simulate(model, params, cl, cr, n, seed, traces=None, t_max=None, n_record=0):
    """Simulate one (c_L, c_R) condition. Returns choice, total RT (s) and recorded trajectories."""
    from . import config as C
    p = {**DEFAULTS[model], **params}
    t_max = C.RT_MAX if t_max is None else t_max
    t_decision = max(t_max - p["ter"], DT)
    traj = None
    if model == "ddm":
        v = p["v_max"] * np.tanh(p["gamma"] * (cl - cr))
        choice, rt = ddm_trials(v, p["a"], p["z"], 1.0, n, t_decision, seed)
    else:
        steps = int(round(t_decision / DT))
        dl, dr = traces[float(cl)][:steps], traces[float(cr)][:steps]
        if model == "lca":
            il = p["i0"] + p["gain"] * dl + p["bias"]
            ir = p["i0"] + p["gain"] * dr
            choice, rt, traj = lca_trials(il, ir, p["leak"], p["inhibition"], p["threshold"], 1.0, n,
                                          seed, n_record)
        elif model == "attractor":
            from .dynamics import symmetric_fixed_point
            gate = traces["gate"][:steps]
            il = p["j_sens"] * (cl * gate + p["alpha"] * dl) + p["bias"]
            ir = p["j_sens"] * (cr * gate + p["alpha"] * dr)
            choice, rt, traj = attractor_trials(
                il, ir, p["tau"], p["w_rec"], p["w_inh"], p["i0"], p["theta"], p["beta"],
                p["sigma"], p["tau_noise"], p["threshold"], symmetric_fixed_point(0.0, p),
                n, seed, n_record)
        else:
            raise ValueError(model)
    rt = rt + p["ter"]
    if p.get("lapse", 0.0) > 0:
        lapsed = np.random.default_rng(seed + 7_919_993).random(n) < p["lapse"]
        choice = np.where(lapsed, 0, choice).astype(np.int8)
        rt = np.where(lapsed, np.nan, rt)
    return choice, rt, traj
