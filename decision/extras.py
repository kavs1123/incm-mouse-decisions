"""Follow-up analyses: group statistics, likelihood noise, slow errors, trajectory speed,
stimulus decoding, LCA vs MOs, the reduced-model bridge test and parameter trade-offs."""
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln
from scipy.stats import spearmanr, wilcoxon

from . import config as C
from . import data
from . import decoders as Dc
from . import dynamics as D
from . import evaluation as E
from . import fitting as Fi
from . import models as M
from . import neural as N
from .figures_models import MODEL_COLORS, MODEL_NAMES
from .plotting import INK, INK_2, LEFT, RIGHT, save
from .system import disable_efficiency_mode

MODELS = ("ddm", "lca", "attractor")
NEURAL_MODELS = ("attractor", "lca")
PAIRS = (("attractor", "ddm"), ("lca", "ddm"), ("attractor", "lca"))


def _table(df, name):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=False)
    return df


def model_params(fits, model):
    rows = fits[fits.model == model]
    return {m: {**M.DEFAULTS[model], **p} for m, p in zip(rows.mouse, rows.params)}


def session_params(fits, model, sessions):
    by_mouse = model_params(fits, model)
    mouse_of = data.load_sessions().set_index("session").mouse
    return {s: by_mouse[mouse_of[s]] for s in sessions}


def traces():
    return M.drive_traces(data.load_drive(), C.RT_MAX)


# 2.2 group statistics -----------------------------------------------------------------------

def rfx_bms(lme, n_samples=200_000, seed=C.SEED):
    """Random-effects Bayesian model selection (Stephan et al. 2009; Rigoux et al. 2014).

    lme: (subjects, models) log evidence. Returns expected frequencies, exceedance probabilities,
    protected exceedance probabilities and the Bayesian omnibus risk.
    """
    n, k = lme.shape
    alpha0 = np.ones(k)
    alpha = alpha0.copy()
    for _ in range(10_000):
        log_u = lme + digamma(alpha) - digamma(alpha.sum())
        g = np.exp(log_u - log_u.max(axis=1, keepdims=True))
        g /= g.sum(axis=1, keepdims=True)
        new = alpha0 + g.sum(axis=0)
        if np.abs(new - alpha).max() < 1e-10:
            alpha = new
            break
        alpha = new
    elog_r = digamma(alpha) - digamma(alpha.sum())
    f1 = ((g * (lme + elog_r)).sum() - (g * np.log(g + 1e-300)).sum()
          + gammaln(alpha0.sum()) - gammaln(alpha0).sum() + ((alpha0 - 1) * elog_r).sum()
          - (gammaln(alpha.sum()) - gammaln(alpha).sum() + ((alpha - 1) * elog_r).sum()))
    m = lme.max(axis=1, keepdims=True)
    f0 = (m[:, 0] + np.log(np.exp(lme - m).mean(axis=1))).sum()
    bor = 1 / (1 + np.exp(f1 - f0))
    draws = np.random.default_rng(seed).dirichlet(alpha, n_samples)
    xp = np.bincount(draws.argmax(axis=1), minlength=k) / n_samples
    return alpha / alpha.sum(), xp, (1 - bor) * xp + bor / k, bor


def group_stats(fits, name="group_stats"):
    pivot = fits.pivot(index="mouse", columns="model", values="bic")[list(MODELS)].dropna()
    rows = []
    for a, b in PAIRS:
        d = pivot[a] - pivot[b]
        rows.append({"comparison": f"{a} - {b}", "total_delta_bic": d.sum(), "median_delta_bic": d.median(),
                     "mice_first_better": int((d < 0).sum()), "n_mice": len(d),
                     "wilcoxon_p": wilcoxon(d).pvalue})
    pairwise = _table(pd.DataFrame(rows), f"{name}_pairwise")
    freq, xp, pxp, bor = rfx_bms(-pivot.to_numpy() / 2)
    rfx = _table(pd.DataFrame({"model": MODELS, "expected_frequency": freq, "exceedance_p": xp,
                               "protected_exceedance_p": pxp, "bayes_omnibus_risk": bor}), f"{name}_rfx")
    return pairwise, rfx


# 2.3 likelihood noise -----------------------------------------------------------------------

N_SEEDS = 5


def _rescore_job(job):
    model, mouse, params = job
    seeds = [Fi.SCORE_SEED + 100_000 * i for i in range(N_SEEDS)]
    return model, mouse, Fi.rescore(model, Fi.mouse_trials(mouse), params, seeds)


def likelihood_noise(fits, workers=12):
    jobs = [(r.model, r.mouse, r.params) for r in fits.itertuples()]
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        results = list(pool.map(_rescore_job, jobs))
    rows = [{"model": m, "mouse": mo, "ll_mean": np.mean(lls), "ll_sd": np.std(lls, ddof=1),
             **{f"ll_seed{i}": v for i, v in enumerate(lls)}} for m, mo, lls in results]
    per_fit = _table(pd.DataFrame(rows), "likelihood_noise")
    sd = per_fit.pivot(index="mouse", columns="model", values="ll_sd")
    mean = per_fit.pivot(index="mouse", columns="model", values="ll_mean")
    k = fits.pivot(index="mouse", columns="model", values="k")
    n = fits.pivot(index="mouse", columns="model", values="n_trials")
    bic = k * np.log(n) - 2 * mean
    pair_rows = []
    for a, b in PAIRS:
        d = bic[a] - bic[b]
        d_sd = 2 * np.sqrt(sd[a] ** 2 + sd[b] ** 2)
        pair_rows.append({"comparison": f"{a} - {b}", "total_delta_bic": d.sum(),
                          "total_sd": float(np.sqrt((d_sd ** 2).sum())),
                          "mice_where_sign_is_uncertain": int((d.abs() < 2 * d_sd).sum())})
    return per_fit, _table(pd.DataFrame(pair_rows), "likelihood_noise_pairs")


# 1.2 slow errors ----------------------------------------------------------------------------

def error_slowing(df):
    """Median error RT minus median correct RT (s), valid trials with delta_c != 0."""
    d = df[df.valid_rt & (df.delta_c != 0)]
    kind = E.outcome(d)
    return float(d.rt[kind == "error"].median() - d.rt[kind == "correct"].median())


def slow_errors(trials, synth):
    rows = []
    for mouse, t in trials.groupby("mouse"):
        row = {"mouse": mouse, "data": error_slowing(t)}
        for model in MODELS:
            row[model] = error_slowing(synth[(synth.mouse == mouse) & (synth.model == model)])
        rows.append(row)
    table = _table(pd.DataFrame(rows), "slow_errors")
    summary = {"data_wilcoxon_p_vs_0": wilcoxon(table.data, nan_policy="omit").pvalue,
               "data_mice_errors_slower": int((table.data > 0).sum())}
    for model in MODELS:
        summary[f"{model}_median_ms"] = float(table[model].median() * 1000)
        summary[f"{model}_wilcoxon_p_vs_data"] = wilcoxon(table[model] - table.data, nan_policy="omit").pvalue
    summary["data_median_ms"] = float(table.data.median() * 1000)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(table))
    ax.bar(x, table.data * 1000, color="#d6d6d6", label="mice", width=0.7)
    for i, model in enumerate(MODELS):
        ax.plot(x + (i - 1) * 0.2, table[model] * 1000, "o", color=MODEL_COLORS[model],
                label=MODEL_NAMES[model])
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, table.mouse, rotation=45, ha="right")
    ax.set(ylabel="median error RT − correct RT (ms)",
           title="Errors are slower than correct choices: who reproduces it?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return table, summary, save(fig, "extra_slow_errors")


# 1.1 trajectory speed -----------------------------------------------------------------------

SPEED_WINDOW = (0.0, 0.3)


def separation_speed(pop):
    """Peak rate of L-vs-R separation on the choice axis, strong and weak evidence.

    pop: (4 conditions in N.CONDITIONS order, units, time). Rates are relative to the largest
    separation reached, so sessions with different gains are comparable.
    """
    proj = N.choice_axis_projection(pop)
    t = C.TIME[N.window_bins()]
    w = (t >= SPEED_WINDOW[0]) & (t <= SPEED_WINDOW[1])
    strong, weak = proj[0] - proj[3], proj[1] - proj[2]
    scale = max(np.abs(strong[w]).max(), np.abs(weak[w]).max())
    rate = lambda sep: np.gradient(sep, C.BIN)[w].max() / scale
    half = lambda sep: t[w][np.argmax(sep[w] >= 0.5 * sep[w].max())]
    return rate(strong), rate(weak), half(strong), half(weak)


def soft_normalise(pop):
    span = pop.max(axis=(0, 2), keepdims=True) - pop.min(axis=(0, 2), keepdims=True)
    return pop / (span + 5.0)


def trajectory_speed(fits):
    trials = data.load_trials()
    tr_all = traces()
    rows = []
    params = {m: session_params(fits, m, N.mos_sessions()) for m in NEURAL_MODELS}
    for sid in N.mos_sessions():
        t = trials[trials.session == sid].reset_index(drop=True)
        psth = N.session_psths(sid, t)
        if psth is None:
            continue
        row = {"session": sid}
        row.update(zip(["data_rate_strong", "data_rate_weak", "data_half_strong", "data_half_weak"],
                       separation_speed(soft_normalise(psth))))
        for model in NEURAL_MODELS:
            means = N.model_condition_means([sid], params[model], tr_all, model=model)
            if np.isnan(means).any():
                continue
            row.update(zip([f"{model}_rate_strong", f"{model}_rate_weak", f"{model}_half_strong",
                            f"{model}_half_weak"], separation_speed(means.transpose(0, 2, 1))))
        rows.append(row)
    table = _table(pd.DataFrame(rows), "trajectory_speed")
    summary = {}
    for who in ("data", *NEURAL_MODELS):
        cols = [f"{who}_rate_strong", f"{who}_rate_weak"]
        if not set(cols) <= set(table):
            continue
        ok = table.dropna(subset=cols)
        ratio = ok[cols[0]] / ok[cols[1]]
        summary[who] = {"n_sessions": len(ok), "median_speed_ratio_strong_over_weak": float(ratio.median()),
                        "wilcoxon_p": float(wilcoxon(ok[cols[0]] - ok[cols[1]]).pvalue),
                        "median_half_time_strong_ms": float(ok[f"{who}_half_strong"].median() * 1000),
                        "median_half_time_weak_ms": float(ok[f"{who}_half_weak"].median() * 1000)}
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, who in enumerate(("data", *NEURAL_MODELS)):
        cols = [f"{who}_rate_weak", f"{who}_rate_strong"]
        if not set(cols) <= set(table):
            continue
        color = INK if who == "data" else MODEL_COLORS[who]
        for _, r in table.dropna(subset=cols).iterrows():
            ax.plot([i * 3, i * 3 + 1], [r[cols[0]], r[cols[1]]], "-o", color=color, alpha=0.5,
                    markersize=3, linewidth=0.8)
    ax.set_xticks([0, 1, 3, 4, 6, 7], [f"{who}\n{s}" for who in ("MOs", "Attractor", "LCA")
                                       for s in ("weak", "strong")])
    ax.set(ylabel="peak separation rate (1/s, normalised)",
           title="Does the choice signal rise faster with stronger evidence?")
    fig.tight_layout()
    return table, summary, save(fig, "extra_trajectory_speed")


# 1.3 and 2.5 decoders and neural comparison for both 2-pool models --------------------------

def model_decoding(fits, model, target, sessions):
    tr_all = traces()
    n_units = data.load_sessions().set_index("session").n_mos
    params = session_params(fits, model, sessions)
    curves, rows = [], []
    for sid in sessions:
        traj, sim = N.simulate_session(sid, params[sid], tr_all, model=model)
        keep, labels = Dc.target_labels(sim, target)
        if keep.sum() < 40 or min(labels.sum(), len(labels) - labels.sum()) < 10:
            rows.append({"session": sid, f"{model}_onset": np.nan, f"{model}_peak": np.nan})
            continue
        centres, acc = Dc.sliding_accuracy(Dc.model_spikes(traj[keep], n_units=int(n_units[sid])), labels)
        curves.append(acc)
        rows.append({"session": sid, f"{model}_onset": Dc.onset(centres, acc, int(keep.sum())),
                     f"{model}_peak": float(acc.max())})
    return np.array(curves), pd.DataFrame(rows)


def decoding(fits):
    tables, figs = {}, []
    fig, axes = plt.subplots(1, len(Dc.TARGETS), figsize=(14, 3.6), sharey=True)
    titles = {"choice": "Choice (left vs right)", "stimulus": "Stimulus side (c_L > c_R)",
              "strength": "Evidence strength (|Δc| ≥ 0.5)"}
    for ax, target in zip(axes, Dc.TARGETS):
        centres, emp, emp_rows = Dc.empirical(target)
        table = emp_rows
        curves = {"MOs data": (emp, INK)}
        for model in NEURAL_MODELS:
            mc, mrows = model_decoding(fits, model, target, emp_rows.session.tolist())
            table = table.merge(mrows, on="session", how="left")
            if len(mc):
                curves[MODEL_NAMES[model]] = (mc, MODEL_COLORS[model])
        tables[target] = _table(table, f"decoding_{target}")
        for label, (c, color) in curves.items():
            m, s = c.mean(0), c.std(0, ddof=1) / np.sqrt(len(c))
            ax.fill_between(centres * 1000, m - s, m + s, color=color, alpha=0.15, linewidth=0)
            ax.plot(centres * 1000, m, color=color, label=label)
        ax.axhline(0.5, color=INK_2, linewidth=0.6, linestyle=":")
        ax.axvline(0, color=INK_2, linewidth=0.6, linestyle=":")
        ax.set(xlabel="window centre (ms)", title=titles[target])
    axes[0].set_ylabel("decoding accuracy (5-fold CV)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    figs.append(save(fig, "extra_decoding"))
    summary = {t: {c: float(tab[c].median()) for c in tab if c.endswith("onset") or c == "onset"}
               for t, tab in tables.items()}
    return tables, summary, figs


def neural_models(fits):
    """Trajectory shape (Procrustes, DTW) and choice latency for the attractor and the LCA."""
    tr_all = traces()
    pop, used = N.pseudo_population()
    scores, _ = N.pca(pop, 2)
    h0, _ = N.pseudo_population(0, used)
    h1, _ = N.pseudo_population(1, used)
    ceiling = N.align(N.pca(h0, 2)[0], N.pca(h1, 2)[0])[0]
    data_lat = N.session_latencies()
    rows, aligned = [], {}
    for model in NEURAL_MODELS:
        means = N.model_condition_means(used, session_params(fits, model, used), tr_all, model=model)
        disparity, emp, mod = N.align(scores, means)
        aligned[model] = (emp, mod)
        lat = data_lat.merge(N.model_latencies(session_params(fits, model, N.mos_sessions()), tr_all,
                                               model=model), on="session", how="left")
        paired = lat.dropna(subset=["latency", "model_latency"])
        rows.append({"model": model, "procrustes_disparity": disparity, "split_half_disparity": ceiling,
                     "mean_dtw": float(np.mean([N.dtw(emp[i], mod[i]) for i in range(len(N.CONDITIONS))])),
                     "data_latency_median_ms": paired.latency.median() * 1000,
                     "model_latency_median_ms": paired.model_latency.median() * 1000,
                     "latency_wilcoxon_p": wilcoxon(paired.latency - paired.model_latency).pvalue
                     if len(paired) > 5 else np.nan, "n_sessions": len(paired)})
    table = _table(pd.DataFrame(rows), "neural_models")
    styles = {("L", "strong"): (LEFT, "-"), ("L", "weak"): (LEFT, "--"),
              ("R", "weak"): (RIGHT, "--"), ("R", "strong"): (RIGHT, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
    for ax, model in zip(axes, NEURAL_MODELS):
        emp, mod = aligned[model]
        for i, cond in enumerate(N.CONDITIONS):
            color, ls = styles[cond]
            ax.plot(emp[i, :, 0], emp[i, :, 1], ls, color=color, alpha=0.35)
            ax.plot(mod[i, :, 0], mod[i, :, 1], ls, color=color, linewidth=2.2)
        r = table[table.model == model].iloc[0]
        ax.set(title=f"{MODEL_NAMES[model]} (bold) vs MOs (faint)\nProcrustes {r.procrustes_disparity:.2f} "
                     f"(data split-half {ceiling:.2f})", xlabel="aligned dim 1")
    axes[0].set_ylabel("aligned dim 2")
    fig.suptitle("Blue = left choice, orange = right; solid = strong evidence, dashed = weak; "
                 "after Procrustes alignment to MOs PC1-2", x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return table, save(fig, "extra_neural_models")


# 1.4 reduced-model bridge test ----------------------------------------------------------------

@njit(cache=True)
def reduced_trials(lam, g_tau, d_input, y_th, sigma, tau_noise, n, seed, dt=M.DT):
    """1-D linearised attractor: dy = (-lam y + g_tau (dI + eta_L - eta_R)) dt, bounds +-y_th."""
    np.random.seed(seed)
    choice = np.zeros(n, np.int8)
    rt = np.full(n, np.nan)
    decay = dt / tau_noise
    kick = sigma * np.sqrt(2.0 * dt / tau_noise)
    for i in range(n):
        y = 0.0
        nl = sigma * np.random.randn()
        nr = sigma * np.random.randn()
        for k in range(lam.shape[0]):
            y += dt * (-lam[k] * y + g_tau[k] * (d_input[k] + nl - nr))
            nl += -nl * decay + kick * np.random.randn()
            nr += -nr * decay + kick * np.random.randn()
            if y >= y_th[k] or y <= -y_th[k]:
                choice[i] = 1 if y > 0 else -1
                rt[i] = (k + 1) * dt
                break
    return choice, rt


def reduced_inputs(p, cl, cr, tr_all, steps):
    gate = tr_all["gate"][:steps]
    il = p["j_sens"] * (cl * gate + p["alpha"] * tr_all[float(cl)][:steps]) + p["bias"]
    ir = p["j_sens"] * (cr * gate + p["alpha"] * tr_all[float(cr)][:steps])
    mean = 0.5 * (il + ir)
    grid = np.linspace(mean.min(), mean.max() + 1e-9, 200)
    u_grid = np.array([D.symmetric_fixed_point(s, p) for s in grid])
    u = np.interp(mean, grid, u_grid)
    gain = u * (1 - u) / p["beta"]
    lam = (1 - gain * (p["w_rec"] + p["w_inh"])) / p["tau"]
    y_th = np.maximum(2 * (p["threshold"] - u), 1e-3)
    return lam, gain / p["tau"], il - ir, y_th


def bridge_test(fits, n=3000):
    tr_all = traces()
    rows = []
    pairs = [(cl, cr) for cl in C.CONTRASTS for cr in C.CONTRASTS]
    ddm = model_params(fits, "ddm")
    for mouse, p in model_params(fits, "attractor").items():
        steps = int(round((C.RT_MAX - p["ter"]) / M.DT))
        sim_p = {k: v for k, v in p.items() if k != "lapse"}
        for i, (cl, cr) in enumerate(pairs):
            full_c, full_rt, _ = M.simulate("attractor", sim_p, cl, cr, n, 500 + i, tr_all)
            lam, g_tau, d_in, y_th = reduced_inputs(p, cl, cr, tr_all, steps)
            red_c, red_rt = reduced_trials(lam, g_tau, d_in, y_th, p["sigma"], p["tau_noise"], n, 500 + i)
            red_rt = red_rt + p["ter"]
            w = (np.arange(steps) * M.DT >= 0.05) & (np.arange(steps) * M.DT <= 0.3)
            row = {"mouse": mouse, "cl": cl, "cr": cr, "dc": cl - cr,
                   "full_p_left": np.mean(full_c[full_c != 0] == 1) if (full_c != 0).any() else np.nan,
                   "reduced_p_left": np.mean(red_c[red_c != 0] == 1) if (red_c != 0).any() else np.nan,
                   "full_p_decide": np.mean(full_c != 0), "reduced_p_decide": np.mean(red_c != 0),
                   "full_rt": np.nanmedian(full_rt), "reduced_rt": np.nanmedian(red_rt),
                   "lambda_mean": lam[w].mean(), "v_eff": (g_tau * d_in)[w].mean()}
            if mouse in ddm:
                row["ddm_drift"] = ddm[mouse]["v_max"] * np.tanh(ddm[mouse]["gamma"] * (cl - cr))
            rows.append(row)
    table = _table(pd.DataFrame(rows), "bridge_reduced")
    ok = table.dropna(subset=["full_p_left", "reduced_p_left", "full_rt", "reduced_rt"])
    drift_r = [spearmanr(g.v_eff, g.ddm_drift).statistic for _, g in table.groupby("mouse")
               if "ddm_drift" in g and g.ddm_drift.notna().all()]
    summary = {"p_left_r": float(np.corrcoef(ok.full_p_left, ok.reduced_p_left)[0, 1]),
               "p_left_mean_abs_diff": float((ok.full_p_left - ok.reduced_p_left).abs().mean()),
               "rt_r": float(np.corrcoef(ok.full_rt, ok.reduced_rt)[0, 1]),
               "rt_median_abs_diff_ms": float((ok.full_rt - ok.reduced_rt).abs().median() * 1000),
               "p_decide_mean_abs_diff": float((table.full_p_decide - table.reduced_p_decide).abs().mean()),
               "v_eff_vs_ddm_drift_spearman_median": float(np.median(drift_r)) if drift_r else np.nan}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].plot(ok.full_p_left, ok.reduced_p_left, "o", color=MODEL_COLORS["attractor"], alpha=0.5, markersize=3)
    axes[0].plot([0, 1], [0, 1], color=INK_2, linewidth=0.8)
    axes[0].set(xlabel="full network P(left)", ylabel="reduced 1-D model P(left)",
                title=f"Choices (r = {summary['p_left_r']:.2f})")
    axes[1].plot(ok.full_rt * 1000, ok.reduced_rt * 1000, "o", color=MODEL_COLORS["attractor"], alpha=0.5,
                 markersize=3)
    lim = [ok[["full_rt", "reduced_rt"]].min().min() * 1000, ok[["full_rt", "reduced_rt"]].max().max() * 1000]
    axes[1].plot(lim, lim, color=INK_2, linewidth=0.8)
    axes[1].set(xlabel="full network median RT (ms)", ylabel="reduced model median RT (ms)",
                title=f"Reaction times (r = {summary['rt_r']:.2f})")
    for mouse, g in table.groupby("mouse"):
        g = g.groupby("dc")[["v_eff", "ddm_drift"]].mean() if "ddm_drift" in g else None
        if g is not None:
            axes[2].plot(g.ddm_drift / np.abs(g.ddm_drift).max(), g.v_eff / np.abs(g.v_eff).max(), "o",
                         color=MODEL_COLORS["ddm"], alpha=0.5, markersize=4)
    axes[2].plot([-1, 1], [-1, 1], color=INK_2, linewidth=0.8)
    axes[2].set(xlabel="fitted DDM drift (scaled)", ylabel="bridge drift v_eff (scaled)",
                title="Bridge drift vs fitted DDM drift, per mouse")
    fig.tight_layout()
    return table, summary, save(fig, "extra_bridge_reduced")


# 2.6 parameter trade-offs ---------------------------------------------------------------------

ALPHA_GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
TAU_GRID = (0.05, 0.065, 0.08, 0.1, 0.12)


def _profile_job(job):
    mouse, p, kind, value = job
    trials = Fi.mouse_trials(mouse)
    lapse = "lapse" in p
    names = list(Fi.bounds("attractor", lapse))
    obj = Fi.Objective("attractor", trials, data.load_drive(), n_sim=Fi.N_POLISH, lapse=lapse)
    if kind == "alpha":
        def nll(j):
            q = {**{k: p[k] for k in names}, "alpha": value, "j_sens": j}
            return -obj.log_likelihood(q)
        res = minimize_scalar(nll, bounds=Fi.BOUNDS["attractor"]["j_sens"], method="bounded",
                              options={"xatol": 0.01, "maxiter": 40})
        return {"mouse": mouse, "profile": "alpha (j_sens re-fitted)", "value": value, "ll": -res.fun,
                "j_sens": res.x}
    ll = obj.log_likelihood({**{k: p[k] for k in names}, "tau": value})
    return {"mouse": mouse, "profile": "tau (others fixed)", "value": value, "ll": ll, "j_sens": p["j_sens"]}


def identifiability(fits, mice=None, workers=12):
    params = model_params(fits, "attractor")
    fitted = fits[fits.model == "attractor"]
    names = [k for k in Fi.bounds("attractor", "lapse" in fitted.params.iloc[0])]
    values = pd.DataFrame([{k: p[k] for k in names} for p in fitted.params], index=fitted.mouse)
    corr = values.corr(method="spearman")
    _table(corr.reset_index().rename(columns={"index": "parameter"}), "param_correlations")
    mice = mice or fitted.sort_values("n_trials", ascending=False).mouse.head(2).tolist()
    jobs = [(m, params[m], "alpha", a) for m in mice for a in ALPHA_GRID]
    jobs += [(m, params[m], "tau", t) for m in mice for t in TAU_GRID]
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        prof = _table(pd.DataFrame(list(pool.map(_profile_job, jobs))), "profiles")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(values.alpha, values.j_sens, "o", color=MODEL_COLORS["attractor"])
    for mouse, r in values.iterrows():
        axes[0].annotate(mouse, (r.alpha, r.j_sens), fontsize=7, color=INK_2, xytext=(3, 3),
                         textcoords="offset points")
    axes[0].set(xlabel="alpha (VISp-drive weight)", ylabel="j_sens (contrast gain)",
                title=f"Across mice: Spearman r = {corr.loc['alpha', 'j_sens']:.2f}")
    for ax, kind, xlabel in ((axes[1], "alpha (j_sens re-fitted)", "alpha"),
                             (axes[2], "tau (others fixed)", "τ (s)")):
        for i, (mouse, g) in enumerate(prof[prof.profile == kind].groupby("mouse")):
            ax.plot(g.value, g.ll - g.ll.max(), "o-", color=[LEFT, RIGHT][i % 2], label=mouse)
        ax.axhline(-2, color=INK_2, linewidth=0.6, linestyle=":")
        ax.set(xlabel=xlabel, ylabel="ΔLL from best on grid", title=f"Profile: {kind}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return corr, prof, save(fig, "extra_identifiability")
