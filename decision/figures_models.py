import matplotlib.pyplot as plt
import numpy as np
from pyddm import gddm

from . import config as C
from . import data
from . import dynamics as D
from . import models as M
from .plotting import CONTRAST_COLORS, INK, INK_2, LEFT, RIGHT, SERIES, save

MODEL_COLORS = {"ddm": SERIES[0], "lca": SERIES[1], "attractor": SERIES[2]}
MODEL_NAMES = {"ddm": "DDM", "lca": "LCA", "attractor": "Attractor"}


def steady_inputs(cl, cr, traces, p, window=(0.05, 0.30)):
    t = (np.arange(len(traces[0.0])) + 1) * M.DT
    w = (t >= window[0]) & (t <= window[1])
    return (p["j_sens"] * (cl + p["alpha"] * traces[float(cl)][w].mean()),
            p["j_sens"] * (cr + p["alpha"] * traces[float(cr)][w].mean()))


def plot_phase_planes(traces, n_traj=12):
    p = D.params()
    conditions = [((0.0, 0.0), "No stimulus  (0, 0)"), ((0.5, 0.5), "Equal contrast  (0.5, 0.5)"),
                  ((1.0, 0.25), "Left stronger  (1, 0.25)")]
    grid = np.linspace(0, 1, 201)
    ul, ur = np.meshgrid(grid, grid)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, ((cl, cr), title) in zip(axes, conditions):
        il, ir = steady_inputs(cl, cr, traces, p)
        vl, vr = D.velocity(ul, ur, il, ir, p)
        ax.streamplot(ul, ur, vl, vr, color="#d6d6d6", density=0.9, linewidth=0.6, arrowsize=0.6)
        ax.contour(ul, ur, vl, [0], colors=LEFT, linewidths=1.5)
        ax.contour(ul, ur, vr, [0], colors=RIGHT, linewidths=1.5)
        _, _, traj = M.simulate("attractor", {}, cl, cr, n_traj, 7, traces, t_max=0.8 + p["ter"],
                                n_record=n_traj)
        for tr in traj:
            ax.plot(tr[:, 0], tr[:, 1], color=INK, linewidth=0.6, alpha=0.45)
        for a, b in D.stable_points(il, ir, p):
            ax.plot(a, b, "o", color=INK, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(p["threshold"], color=INK_2, linewidth=0.8, linestyle=":")
        ax.axhline(p["threshold"], color=INK_2, linewidth=0.8, linestyle=":")
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title, xlabel="$u_L$  (rate / $r_{max}$)")
        ax.grid(False)
    axes[0].set_ylabel("$u_R$  (rate / $r_{max}$)")
    axes[0].plot([], [], color=LEFT, label="$du_L/dt = 0$")
    axes[0].plot([], [], color=RIGHT, label="$du_R/dt = 0$")
    axes[0].plot([], [], color=INK, linewidth=0.6, label="noisy trials, 0–0.8 s")
    axes[0].plot([], [], "o", color=INK, label="stable fixed point")
    axes[0].plot([], [], ":", color=INK_2, label="threshold 30 Hz")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Attractor network phase planes (inputs averaged over 50–300 ms of the VISp drive)",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part2_phase_planes")


def plot_bifurcation():
    p = D.params()
    inputs = np.linspace(0, 1.5, 151)
    u_star = np.array([D.symmetric_fixed_point(i, p) for i in inputs])
    lam = np.array([D.difference_mode_rate(i, p) for i in inputs])
    crossing = inputs[np.argmin(np.abs(lam))]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(inputs, u_star * 60, color=LEFT)
    axes[0].set(xlabel="symmetric input per pool  $J_{sens}(c + \\alpha\\,d)$", ylabel="rate at $u_L=u_R$ (Hz)",
                title="Symmetric fixed point")
    axes[1].plot(inputs, lam, color=LEFT)
    axes[1].axhline(0, color=INK_2, linewidth=0.8)
    axes[1].axvline(crossing, color=INK_2, linewidth=0.8, linestyle=":")
    axes[1].annotate("stable: leaky\naccumulator", (0.1, lam.max() * 0.6), color=INK_2, fontsize=8)
    axes[1].annotate("unstable: winner-\ntake-all", (crossing + 0.1, lam.min() * 0.5), color=INK_2, fontsize=8)
    axes[1].annotate(f"λ = 0 at input {crossing:.2f}\n(perfect integrator)", (crossing + 0.03, lam.max() * 0.15),
                     color=INK, fontsize=8)
    axes[1].set(xlabel="symmetric input per pool", ylabel="λ  (1/s)",
                title="Difference-mode decay rate  λ = (1 − F′(x*)(w_rec + w_inh)) / τ")
    fig.tight_layout()
    return save(fig, "part2_bifurcation")


def plot_ddm_check():
    a, ter = M.DEFAULTS["ddm"]["a"], 0.0
    bins = np.arange(0, 1.5 + 0.02, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, v in zip(axes, (0.5, 2.5)):
        choice, rt = M.ddm_trials(v, a, 0.0, 1.0, 50000, 1.5, 3)
        model = gddm(drift=v, noise=1.0, bound=a, nondecision=ter, starting_position=0,
                     T_dur=1.5, dt=0.001, dx=0.001)
        sol = model.solve()
        t = model.t_domain()
        for side, sign, color in (("correct", 1, LEFT), ("error", -1, RIGHT)):
            density, _ = np.histogram(rt[choice == sign], bins)
            ax.stairs(density / (len(rt) * np.diff(bins)), bins, color=color, linewidth=1.2,
                      label=f"simulated {side}")
            ax.plot(t, sol.pdf(side), color=color, linewidth=2, alpha=0.5, label=f"PyDDM {side}")
        ax.set(xlabel="decision time (s)", title=f"drift v = {v}, bound a = {a}")
    axes[0].set_ylabel("density")
    axes[0].legend()
    fig.suptitle("Euler-Maruyama DDM (50,000 trials, dt = 1 ms) vs PyDDM Fokker-Planck solution",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part2_ddm_check")


def plot_default_predictions(traces, trials, n=4000):
    psy = data.psychometric(trials)
    chrono = data.chronometric(trials)
    correct = chrono[chrono.outcome == "correct"]
    pairs = [(cl, cr) for cl in C.CONTRASTS for cr in C.CONTRASTS]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(psy.delta_c, psy.p_left, "o", color=INK, label="mice")
    axes[1].plot(correct.abs_dc, correct.rt_median * 1000, "o", color=INK, label="mice (correct)")
    for model in ("ddm", "lca", "attractor"):
        by_dc, rt_by_dc = {}, {}
        for i, (cl, cr) in enumerate(pairs):
            choice, rt, _ = M.simulate(model, {}, cl, cr, n, 100 + i, traces)
            dc = round(cl - cr, 2)
            by_dc.setdefault(dc, []).append(choice[choice != 0])
            ok = (choice == np.sign(dc)) & (rt >= C.RT_MIN) & (rt <= C.RT_MAX)
            if dc > 0:
                rt_by_dc.setdefault(dc, []).append(rt[ok])
        dcs = sorted(by_dc)
        axes[0].plot(dcs, [np.mean(np.concatenate(by_dc[d]) == 1) for d in dcs],
                     color=MODEL_COLORS[model], label=MODEL_NAMES[model])
        pos = sorted(rt_by_dc)
        axes[1].plot(pos, [np.median(np.concatenate(rt_by_dc[d])) * 1000 for d in pos],
                     color=MODEL_COLORS[model], label=MODEL_NAMES[model])
    axes[0].set(xlabel="contrast difference  $c_L - c_R$", ylabel="P(left | moved)", title="Choices")
    axes[1].set(xlabel="|contrast difference|", ylabel="median correct RT (ms)", title="Reaction times")
    axes[0].legend()
    fig.suptitle("Hand-set default parameters, before fitting (4,000 simulated trials per contrast pair)",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part2_default_predictions")
