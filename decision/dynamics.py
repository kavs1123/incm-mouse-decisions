
import numpy as np
from scipy.optimize import brentq

from .models import DEFAULTS


def sigmoid(x, theta, beta):
    return 1.0 / (1.0 + np.exp(-(x - theta) / beta))


def params(**overrides):
    return {**DEFAULTS["attractor"], **overrides}


def symmetric_fixed_point(total_input, p):
    x = lambda u: (p["w_rec"] - p["w_inh"]) * u + total_input + p["i0"]
    return brentq(lambda u: u - sigmoid(x(u), p["theta"], p["beta"]), 0.0, 1.0)


def gain_at(u, p):
    return u * (1 - u) / p["beta"]


def difference_mode_rate(total_input, p):
    u = symmetric_fixed_point(total_input, p)
    return (1 - gain_at(u, p) * (p["w_rec"] + p["w_inh"])) / p["tau"]


def velocity(ul, ur, il, ir, p):
    xl = p["w_rec"] * ul - p["w_inh"] * ur + il + p["i0"]
    xr = p["w_rec"] * ur - p["w_inh"] * ul + ir + p["i0"]
    return ((-ul + sigmoid(xl, p["theta"], p["beta"])) / p["tau"],
            (-ur + sigmoid(xr, p["theta"], p["beta"])) / p["tau"])


def stable_points(il, ir, p, starts=((0.9, 0.0), (0.0, 0.9), (0.01, 0.01)), steps=20000, dt=1e-3):
    found = []
    for ul, ur in starts:
        for _ in range(steps):
            vl, vr = velocity(ul, ur, il, ir, p)
            ul, ur = ul + dt * vl, ur + dt * vr
        if not any(abs(ul - a) < 1e-3 and abs(ur - b) < 1e-3 for a, b in found):
            found.append((ul, ur))
    return found
