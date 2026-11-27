"""Tables and figures for Parts 3-5, built from results/tables/fits.csv."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import bridge as B
from . import config as C
from . import data
from . import decoders as Dc
from . import evaluation as E
from . import fitting as Fi
from . import lesions as L
from . import models as M
from . import neural as N
from .figures_models import MODEL_COLORS, MODEL_NAMES
from .plotting import INK, INK_2, LEFT, RIGHT, save

MODELS = ("ddm", "lca", "attractor")


def _table(df, name):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=False)
    return df


def attractor_params(fits):
    rows = fits[fits.model == "attractor"]
    return {m: {**M.DEFAULTS["attractor"], **p} for m, p in zip(rows.mouse, rows.params)}


def params_by_session(fits, sessions):
    by_mouse = attractor_params(fits)
    mouse_of = data.load_sessions().set_index("session").mouse
    return {s: by_mouse[mouse_of[s]] for s in sessions}


# Part 3 --------------------------------------------------------------------------------------

def evaluate(fits=None):
    fits = Fi.load_fits() if fits is None else fits
    trials = data.load_trials()
    synth = E.all_synthetic(fits)
    pivot, delta, best = E.bic_summary(fits)
    ks = _table(E.ks_table(trials, synth), "ks_tests")
    totals = fits.groupby("model")[["k", "ll", "aic", "bic"]].sum().reindex(MODELS)
    totals["delta_bic_vs_ddm"] = totals.bic - totals.bic["ddm"]
    totals["mice_best_bic"] = best.reindex(MODELS).fillna(0).astype(int)
    totals["ks_rejected_p<.05"] = ks.groupby("model").p.apply(lambda p: f"{(p < 0.05).sum()}/{len(p)}")
    _table(totals.reset_index(), "model_comparison")
    _table(_params_table(fits), "fitted_params")
    paths = [plot_comparison(trials, synth, delta), plot_rt_distributions(trials, synth)]
    return totals, ks, paths


def _params_table(fits):
    rows = []
    for _, r in fits.iterrows():
        rows.append({"model": r.model, "mouse": r.mouse, **{k: round(v, 4) for k, v in r.params.items()}})
    return pd.DataFrame(rows).sort_values(["model", "mouse"])


def plot_comparison(trials, synth, delta):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    ax = axes[0]
    mice = delta.index.tolist()
    y = np.arange(len(mice))
    for model, offset in (("lca", -0.12), ("attractor", 0.12)):
        ax.plot(delta[model], y + offset, "o", color=MODEL_COLORS[model], label=MODEL_NAMES[model])
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(y, mice)
    ax.invert_yaxis()
    ax.set(xlabel="ΔBIC vs DDM  (negative = better than DDM)", title="Model comparison per mouse")
    ax.legend(loc="lower right")

    real_psy, real_nogo, real_chrono = E.curves(trials.assign(no_decision=Fi.no_decision(trials)))
    axes[1].plot(real_psy.delta_c, real_psy.p_left, "o", color=INK, label="mice", zorder=3)
    axes[3].plot(real_nogo.delta_c, real_nogo.p_nogo, "o", color=INK, label="mice", zorder=3)
    for kind, marker in (("correct", "o"), ("error", "s")):
        d = real_chrono[real_chrono.outcome == kind]
        axes[2].plot(d.abs_dc, d.rt_median * 1000, marker, color=INK, zorder=3,
                     label=f"mice {kind}", markerfacecolor=INK if kind == "correct" else "white")
    for model in MODELS:
        psy, nogo, chrono = E.curves(synth[synth.model == model])
        color = MODEL_COLORS[model]
        axes[1].plot(psy.delta_c, psy.p_left, color=color, label=MODEL_NAMES[model])
        axes[3].plot(nogo.delta_c, nogo.p_nogo, color=color, label=MODEL_NAMES[model])
        for kind, style in (("correct", "-"), ("error", "--")):
            d = chrono[chrono.outcome == kind]
            axes[2].plot(d.abs_dc, d.rt_median * 1000, style, color=color)
    axes[1].set(xlabel="$c_L - c_R$", ylabel="P(left | moved)", title="Choices")
    axes[2].set(xlabel="|$c_L - c_R$|", ylabel="median RT (ms)", title="RT: correct (—) and error (--)")
    axes[3].set(xlabel="$c_L - c_R$", ylabel="P(no decision by 1.5 s)", title="No decision (fitted)",
                ylim=(0, 1))
    axes[1].legend()
    axes[2].legend(fontsize=7)
    fig.suptitle("Fitted models vs mice: 10 mice, 10x simulated trials per real trial, valid-RT trials "
                 "pooled", x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part3_model_comparison")


def plot_rt_distributions(trials, synth):
    bins = np.arange(C.RT_MIN, C.RT_MAX + 0.05, 0.05)
    real = trials[trials.valid_rt & (trials.delta_c != 0)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), sharex=True, sharey="row")
    for col, model in enumerate(MODELS):
        sim = synth[(synth.model == model) & synth.valid_rt & (synth.delta_c != 0)]
        for row, kind in enumerate(("correct", "error")):
            ax = axes[row, col]
            r = real.rt[E.outcome(real) == kind]
            s = sim.rt[E.outcome(sim) == kind]
            ax.hist(r, bins, color=INK_2, alpha=0.35, label=f"mice (n={len(r)})",
                    weights=np.full(len(r), 1 / len(real)))
            ax.hist(s, bins, histtype="step", linewidth=1.8, color=MODEL_COLORS[model],
                    weights=np.full(len(s), 1 / len(sim)), label=MODEL_NAMES[model])
            ax.set_title(f"{MODEL_NAMES[model]}: {kind} trials")
            if col == 0:
                ax.set_ylabel("fraction of moved trials")
            if row == 1:
                ax.set_xlabel("RT (s)")
            ax.legend(fontsize=7)
    fig.suptitle("RT distributions, |Δc| > 0, pooled over mice (area = share of all moved trials)",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part3_rt_distributions")


# Part 4 --------------------------------------------------------------------------------------

def neural_benchmark(fits=None):
    fits = Fi.load_fits() if fits is None else fits
    traces = M.drive_traces(data.load_drive(), C.RT_MAX)
    pop, used = N.pseudo_population()
    scores, explained = N.pca(pop, 3)
    model = N.model_condition_means(used, params_by_session(fits, used), traces)
    disparity, emp_aligned, model_aligned = N.align(scores[..., :2], model)
    h0, _ = N.pseudo_population(0, used)
    h1, _ = N.pseudo_population(1, used)
    ceiling, half0, half1 = N.align(N.pca(h0, 2)[0], N.pca(h1, 2)[0])
    dtw = [{"condition": f"{c}-{s}", "dtw_model": N.dtw(emp_aligned[i], model_aligned[i]),
            "dtw_split_half": N.dtw(half0[i], half1[i])}
           for i, (c, s) in enumerate(N.CONDITIONS)]
    _table(pd.DataFrame(dtw), "trajectory_dtw")

    lat = N.session_latencies().merge(
        N.model_latencies(params_by_session(fits, N.mos_sessions()), traces), on="session", how="left")
    _table(lat, "choice_latency")
    summary = {"pca_explained": explained.round(3).tolist(), "procrustes_disparity": round(disparity, 3),
               "split_half_disparity": round(ceiling, 3),
               "data_latency_median": lat.latency.median(), "model_latency_median": lat.model_latency.median()}
    bridge_rows = bridge_table(fits, traces)
    paths = [plot_trajectories(scores, N.choice_axis_projection(pop), emp_aligned, model_aligned,
                               explained, disparity, ceiling, lat),
             plot_bridge(fits, bridge_rows)]
    return summary, paths


def bridge_table(fits, traces):
    lca = {m: p for m, p in zip(fits[fits.model == "lca"].mouse, fits[fits.model == "lca"].params)}
    rows = []
    for mouse, p in attractor_params(fits).items():
        for cl, cr in ((0.0, 0.0), (0.25, 0.25), (0.5, 0.5), (1.0, 1.0), (0.5, 0.0), (1.0, 0.0)):
            il, ir = B.stimulus_inputs(cl, cr, traces, p)
            op = B.operating_point(il, ir, p)
            rows.append({"mouse": mouse, "cl": cl, "cr": cr, **op,
                         "lambda_measured": B.measured_rate(0.5 * (il + ir), p),
                         "lca_lambda": B.lca_rate(lca[mouse]) if mouse in lca else np.nan})
    return _table(pd.DataFrame(rows), "bridge")


def plot_trajectories(scores, choice_proj, emp, model, explained, disparity, ceiling, lat):
    styles = {("L", "strong"): (LEFT, "-"), ("L", "weak"): (LEFT, "--"),
              ("R", "weak"): (RIGHT, "--"), ("R", "strong"): (RIGHT, "-")}
    t = C.TIME[N.window_bins()]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for i, cond in enumerate(N.CONDITIONS):
        color, ls = styles[cond]
        label = f"{cond[0]} choice, {cond[1]}"
        axes[0].plot(scores[i, :, 0], scores[i, :, 1], ls, color=color, label=label)
        axes[0].plot(scores[i, 0, 0], scores[i, 0, 1], "o", color=color, markersize=4)
        axes[1].plot(emp[i, :, 0], emp[i, :, 1], ls, color=color, alpha=0.35)
        axes[1].plot(model[i, :, 0], model[i, :, 1], ls, color=color, linewidth=2.2)
        axes[2].plot(t * 1000, choice_proj[i], ls, color=color)
    axes[0].set(xlabel=f"PC1 ({explained[0]:.0%})", ylabel=f"PC2 ({explained[1]:.0%})",
                title="MOs population, -100 to 400 ms")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="aligned dim 1", ylabel="aligned dim 2",
                title=f"Model (bold) vs MOs (faint)\nProcrustes disparity {disparity:.2f} "
                      f"(split-half data {ceiling:.2f})")
    axes[2].axvline(0, color=INK_2, linewidth=0.6, linestyle=":")
    axes[2].set(xlabel="time from stimulus (ms)", ylabel="projection (a.u.)",
                title="MOs activity on the choice axis")
    ax = axes[3]
    ok = lat.dropna(subset=["latency", "model_latency"])
    for _, r in ok.iterrows():
        ax.plot([0, 1], [r.latency * 1000, r.model_latency * 1000], color=INK_2, linewidth=0.8)
    ax.plot(np.zeros(len(ok)), ok.latency * 1000, "o", color=INK, label="MOs data")
    ax.plot(np.ones(len(ok)), ok.model_latency * 1000, "o", color=MODEL_COLORS["attractor"], label="attractor")
    ax.set_xticks([0, 1], ["data", "model"])
    ax.set(xlim=(-0.4, 1.4), ylabel="choice divergence latency (ms)",
           title=f"Per session (n={len(ok)}): median\n{ok.latency.median()*1000:.0f} ms data, "
                 f"{ok.model_latency.median()*1000:.0f} ms model")
    fig.tight_layout()
    return save(fig, "part4_trajectories")


def plot_bridge(fits, rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    ax.plot(rows["lambda"], rows.lambda_measured, "o", color=LEFT, alpha=0.7)
    lim = [min(rows["lambda"].min(), rows.lambda_measured.min()) - 2,
           max(rows["lambda"].max(), rows.lambda_measured.max()) + 2]
    ax.plot(lim, lim, color=INK_2, linewidth=0.8)
    ax.set(xlabel="λ predicted by reduction (1/s)", ylabel="λ measured in full network (1/s)",
           title="Slow-manifold reduction holds")
    ax = axes[1]
    for mouse, g in rows.groupby("mouse"):
        eq = g[g.cl == g.cr].sort_values("cl")
        ax.plot(eq.cl, eq["lambda"], "o-", color=MODEL_COLORS["attractor"], alpha=0.5, linewidth=1)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set(xlabel="equal contrast on both sides", ylabel="λ (1/s)",
           title="Fitted circuits: λ vs equal contrast\n(one line per mouse)")
    ax.annotate("λ>0 leaky", (0.02, ax.get_ylim()[1] * 0.85), color=INK_2, fontsize=8)
    ax.annotate("λ<0 unstable", (0.02, ax.get_ylim()[0] * 0.85), color=INK_2, fontsize=8)
    ax = axes[2]
    pts = rows[(rows.cl == 0.5) & (rows.cr == 0.5)]
    ax.plot(pts.lca_lambda, pts["lambda"], "o", color=MODEL_COLORS["lca"])
    for _, r in pts.iterrows():
        ax.annotate(r.mouse, (r.lca_lambda, r["lambda"]), fontsize=7, color=INK_2,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color=INK_2, linewidth=0.6)
    ax.axvline(0, color=INK_2, linewidth=0.6)
    ax.set(xlabel="LCA  leak − inhibition  (1/s)", ylabel="attractor λ at (0.5, 0.5)  (1/s)",
           title="Same mouse, two models")
    fig.tight_layout()
    return save(fig, "part4_bridge")


# Part 5 --------------------------------------------------------------------------------------

def lesion_experiments(fits=None, n=1500):
    fits = Fi.load_fits() if fits is None else fits
    traces = M.drive_traces(data.load_drive(), C.RT_MAX)
    rows, coact = [], []
    for mouse, p in attractor_params(fits).items():
        for name in L.SWEEPS:
            rows.append(L.sweep(p, traces, name, n).assign(mouse=mouse))
        for scale in L.SWEEPS["w_inh"]:
            coact.append({"mouse": mouse, "scale": scale,
                          "coactivation": L.coactivation({**p, "w_inh": p["w_inh"] * scale}, traces)})
    sweeps = _table(pd.concat(rows, ignore_index=True), "lesion_sweeps")
    coact = _table(pd.DataFrame(coact), "lesion_coactivation")
    zero = _table(zero_contrast(fits, traces), "zero_contrast")
    return sweeps, coact, zero, plot_lesions(sweeps, coact, zero)


def zero_contrast(fits, traces, n=4000):
    trials = data.load_trials()
    rows = []
    for mouse, p in attractor_params(fits).items():
        choice, rt, _ = M.simulate("attractor", p, 0.0, 0.0, n, C.SEED, traces)
        real = trials[(trials.mouse == mouse) & (trials.contrast_left == 0) & (trials.contrast_right == 0)]
        moved = real[real.response != 0]
        rows.append({"mouse": mouse, "model_p_nogo": float(np.mean(choice == 0)),
                     "data_p_nogo": float(np.mean(real.response == 0)),
                     "model_p_left": float(np.mean(choice[choice != 0] == 1)) if (choice != 0).any() else np.nan,
                     "data_p_left": float(np.mean(moved.response == 1)) if len(moved) else np.nan,
                     "n_data": len(real)})
    return pd.DataFrame(rows)


def plot_lesions(sweeps, coact, zero):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex="col")
    titles = {"w_inh": "Inhibition knockdown", "w_rec": "Recurrent excitation", "sigma": "Noise"}
    metrics = (("accuracy", "accuracy", LEFT, "-"), ("lapse", "easy-trial errors (|Δc|≥0.75)", RIGHT, "-"),
               ("p_nogo", "P(no-go)", INK_2, "--"))
    for col, name in enumerate(("w_inh", "w_rec", "sigma")):
        ax, ax_rt = axes[0, col], axes[1, col]
        g = sweeps[sweeps.parameter == name].groupby("scale")
        for key, label, color, ls in metrics:
            m, s = g[key].mean(), g[key].sem()
            ax.errorbar(m.index, m, yerr=s, color=color, linestyle=ls, marker="o", capsize=2, label=label)
        for key, label, ls in (("rt_median", "median", "-"), ("rt_p90", "90th percentile", "--")):
            m, s = g[key].mean() * 1000, g[key].sem() * 1000
            ax_rt.errorbar(m.index, m, yerr=s, color=INK, linestyle=ls, marker="s", markersize=4,
                           capsize=2, label=label)
        ax.set(ylim=(0, 1), title=titles[name], ylabel="probability" if col == 0 else None)
        ax_rt.set(xlabel=f"{name} × fitted value", ylabel="RT of moved trials (ms)" if col == 0 else None)
        if name == "w_inh":
            ax.invert_xaxis()
            c = coact.groupby("scale")
            ax.errorbar(c.coactivation.mean().index, c.coactivation.mean(), yerr=c.coactivation.sem(),
                        color=MODEL_COLORS["attractor"], marker="^", capsize=2,
                        label="co-activation at (0.5, 0.5)")
            ax.legend(fontsize=7, loc="center left")
            ax_rt.legend(fontsize=7)
    ax = axes[1, 3]
    ax.plot(zero.data_p_left, zero.model_p_left, "o", color=MODEL_COLORS["attractor"])
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mouse P(left | moved) at (0, 0)",
           ylabel="model P(left | moved) at (0, 0)", title="Zero contrast: side bias")
    ax.xaxis.set_tick_params(labelbottom=True)
    ax = axes[0, 3]
    ax.plot(zero.data_p_nogo, zero.model_p_nogo, "o", color=MODEL_COLORS["attractor"])
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mouse P(no-go) at (0, 0)", ylabel="model P(no-go) at (0, 0)",
           title="Zero contrast: no-go")
    fig.suptitle("In-silico perturbations of each mouse's fitted attractor (mean ± SEM over 10 mice); "
                 "right column: one dot per mouse", x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return save(fig, "part5_lesions")


def decoder_comparison(fits=None):
    fits = Fi.load_fits() if fits is None else fits
    traces = M.drive_traces(data.load_drive(), C.RT_MAX)
    centres, emp, emp_rows = Dc.empirical()
    sessions = data.load_sessions().set_index("session")
    by_session = params_by_session(fits, emp_rows.session.tolist())
    model_curves, rows = [], []
    for sid, p in by_session.items():
        traj, sim = N.simulate_session(sid, p, traces)
        labels = (sim.response.to_numpy() == 1).astype(int)
        if len(labels) < 40 or min(labels.sum(), len(labels) - labels.sum()) < 10:
            rows.append({"session": sid, "model_onset": np.nan, "model_peak": np.nan})
            continue
        spikes = Dc.model_spikes(traj, n_units=int(sessions.n_mos[sid]))
        _, acc = Dc.sliding_accuracy(spikes, labels)
        model_curves.append(acc)
        rows.append({"session": sid, "model_onset": Dc.onset(centres, acc, len(labels)),
                     "model_peak": float(acc.max())})
    table = _table(emp_rows.merge(pd.DataFrame(rows), on="session"), "decoders")
    return table, plot_decoders(centres, emp, np.array(model_curves), table)



def plot_decoders(centres, emp, model, table):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for curves, color, label in ((emp, INK, "MOs data"), (model, MODEL_COLORS["attractor"], "attractor spikes")):
        m, s = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
        ax.fill_between(centres * 1000, m - s, m + s, color=color, alpha=0.15, linewidth=0)
        ax.plot(centres * 1000, m, color=color, label=label)
    ax.axhline(0.5, color=INK_2, linewidth=0.6, linestyle=":")
    ax.axvline(0, color=INK_2, linewidth=0.6, linestyle=":")
    ax.set(xlabel="window centre, time from stimulus (ms)", ylabel="choice decoding accuracy (5-fold CV)",
           title=f"Sliding-window decoders, {len(table)} sessions: onset {table.onset.median()*1000:.0f} ms "
                 f"data vs {table.model_onset.median()*1000:.0f} ms model")
    ax.legend()
    fig.tight_layout()
    return save(fig, "part5_decoders")
