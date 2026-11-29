
import numpy as np

from . import dynamics as D


def operating_point(i_left, i_right, p):
    mean_input = 0.5 * (i_left + i_right)
    u = D.symmetric_fixed_point(mean_input, p)
    gain = D.gain_at(u, p)
    return {"u_star": u, "gain": gain,
            "lambda": (1 - gain * (p["w_rec"] + p["w_inh"])) / p["tau"],
            "v_eff": gain * (i_left - i_right) / p["tau"]}


def measured_rate(mean_input, p, delta=1e-5, duration=0.02, dt=1e-4):
    u = D.symmetric_fixed_point(mean_input, p)
    ul, ur = u + delta / 2, u - delta / 2
    steps = int(duration / dt)
    y = np.empty(steps)
    for k in range(steps):
        vl, vr = D.velocity(ul, ur, mean_input, mean_input, p)
        ul, ur = ul + dt * vl, ur + dt * vr
        y[k] = ul - ur
    t = (np.arange(steps) + 1) * dt
    slope = np.polyfit(t, np.log(np.abs(y)), 1)[0]
    return -slope


def lca_rate(p):
    return p["leak"] - p["inhibition"]


def stimulus_inputs(cl, cr, traces, p, window=(0.05, 0.30)):
    from .models import DT
    t = (np.arange(len(traces[0.0])) + 1) * DT
    w = (t >= window[0]) & (t <= window[1])
    il = p["j_sens"] * (cl + p["alpha"] * traces[float(cl)][w].mean()) + p.get("bias", 0.0)
    ir = p["j_sens"] * (cr + p["alpha"] * traces[float(cr)][w].mean())
    return il, ir
