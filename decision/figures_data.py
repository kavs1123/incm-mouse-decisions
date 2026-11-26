import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from . import data
from .plotting import CONTRAST_COLORS, INK_2, LEFT, RIGHT, save


def plot_behaviour(trials):
    psy = data.psychometric(trials)
    chrono = data.chronometric(trials)
    valid = trials[trials.valid_rt]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    ax.errorbar(psy.delta_c, psy.p_left, yerr=psy.p_left_sem, color=LEFT, marker="o",
                capsize=2, label="P(left | moved)")
    ax.errorbar(psy.delta_c, psy.p_nogo, yerr=psy.p_nogo_sem, color=INK_2, marker="s",
                capsize=2, linewidth=1.2, linestyle="--", label="P(no-go)")
    ax.axhline(0.5, color=INK_2, linewidth=0.6, linestyle=":")
    ax.set(xlabel="contrast difference  $c_L - c_R$", ylabel="probability", ylim=(0, 1),
           title="Psychometric curve")
    ax.legend(loc="center right")

    ax = axes[1]
    for outcome, color, marker in (("correct", LEFT, "o"), ("error", RIGHT, "s")):
        d = chrono[chrono.outcome == outcome]
        ax.errorbar(d.abs_dc, d.rt_median * 1000, yerr=d.rt_sem * 1000, color=color,
                    marker=marker, capsize=2, label=outcome)
    ax.set(xlabel="|contrast difference|", ylabel="median RT (ms)", title="Chronometric curve")
    ax.legend()

    ax = axes[2]
    bins = np.arange(C.RT_MIN, C.RT_MAX + 0.025, 0.025) * 1000
    easy = valid[valid.delta_c.abs() >= 0.75].rt * 1000
    hard = valid[valid.delta_c.abs() <= 0.25].rt * 1000
    ax.hist(easy, bins, density=True, color=LEFT, alpha=0.55, label=f"easy |Δc|≥0.75 (n={len(easy)})")
    ax.hist(hard, bins, density=True, histtype="step", color=RIGHT, linewidth=1.5,
            label=f"hard |Δc|≤0.25 (n={len(hard)})")
    ax.set(xlabel="RT (ms)", ylabel="density", title="RT distributions")
    ax.legend()

    fig.suptitle(f"Mouse behaviour, {trials.session.nunique()} sessions, "
                 f"{len(trials)} trials ({len(valid)} with valid RT)", x=0.01, ha="left",
                 color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part1_behaviour")


def plot_drive(drive):
    t = drive["time"] * 1000
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, key, title in ((axes[0], "contra", "Contralateral (right screen)"),
                           (axes[1], "ipsi", "Ipsilateral (left screen)")):
        for i, c in enumerate(drive["contrasts"]):
            m, s = drive[key][i], drive[f"{key}_sem"][i]
            color = CONTRAST_COLORS[float(c)]
            ax.fill_between(t, m - s, m + s, color=color, alpha=0.18, linewidth=0)
            ax.plot(t, m, color=color, label=f"c = {c:g}")
        ax.axvline(0, color=INK_2, linewidth=0.6, linestyle=":")
        ax.set(xlim=(-200, 600), xlabel="time from stimulus (ms)", title=title)
    axes[0].set_ylabel("VISp population  Δ√rate  (√Hz)")
    axes[1].legend(title="contrast", title_fontsize=8, loc="upper right")
    fig.suptitle(f"Left-hemisphere VISp, {len(drive['sessions'])} sessions, "
                 f"{int(drive['n_units'])} units (mean ± SEM across sessions)",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part1_visp_drive")
