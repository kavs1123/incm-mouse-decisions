"""Checks from Wilson & Collins (2019), "Ten simple rules for the computational modeling of
behavioral data", eLife 8:e49547, that were not already in the pipeline."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from . import config as C
from . import data
from . import fitting as Fi
from . import recovery as R
from .figures_models import MODEL_COLORS, MODEL_NAMES
from .plotting import INK, INK_2, save
from .system import disable_efficiency_mode

MODELS = ("ddm", "lca", "attractor")
BOUND_FRAC = 0.02


def _table(df, name):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=False)
    return df


def param_frame(fits, model):
    rows = fits[fits.model == model]
    return pd.DataFrame(list(rows.params), index=rows.mouse.to_numpy())


# A. parameter distributions, bounds, pairwise correlations (rule 4, reporting) ----------------

def parameter_report(fits):
    rows, corr_rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [6, 8, 9]})
    for ax, model in zip(axes, MODELS):
        p = param_frame(fits, model)
        box = Fi.bounds(model, "lapse" in p)
        for j, name in enumerate(box):
            lo, hi = box[name]
            v = p[name].to_numpy()
            at_bound = (np.minimum(v - lo, hi - v) < BOUND_FRAC * (hi - lo))
            rows.append({"model": model, "parameter": name, "lower": lo, "upper": hi,
                         "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                         "n_at_bound": int(at_bound.sum()),
                         "mice_at_bound": ",".join(p.index[at_bound])})
            scaled = (v - lo) / (hi - lo)
            jitter = np.linspace(-0.15, 0.15, len(v))
            ax.scatter(j + jitter, scaled, s=18, color=MODEL_COLORS[model], alpha=0.8, zorder=3)
            ax.scatter((j + jitter)[at_bound], scaled[at_bound], s=60, facecolors="none",
                       edgecolors=INK, linewidths=1.2, zorder=4)
        ax.set_xticks(range(len(box)), list(box), rotation=45, ha="right")
        ax.set(ylim=(-0.05, 1.05), title=MODEL_NAMES[model],
               ylabel="position within fitting bounds" if model == "ddm" else None)
        corr = p[list(box)].corr(method="spearman")
        for a in corr.index:
            for b in corr.columns:
                if a < b:
                    corr_rows.append({"model": model, "param_a": a, "param_b": b, "spearman_r": corr.loc[a, b]})
    fig.suptitle("Fitted parameters per mouse, scaled to their bounds (0 = lower, 1 = upper); "
                 "ringed = within 2% of a bound", x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    dist = _table(pd.DataFrame(rows), "param_distributions")
    corr = _table(pd.DataFrame(corr_rows), "param_pair_correlations")
    strong = corr[corr.spearman_r.abs() >= 0.7].sort_values("spearman_r", key=np.abs, ascending=False)
    return dist, strong, save(fig, "rigor_parameters")


# B/G. parameter recovery (rule 5) ----------------------------------------------------------------

def _dataset_matches(gen, params, mouse):
    saved = pd.read_csv(R.DATASETS / f"{gen}_{mouse}.csv")
    regen = R.make_dataset(gen, params, mouse)
    return (len(saved) == len(regen) and np.array_equal(saved.response.to_numpy(), regen.response.to_numpy())
            and np.allclose(saved.rt.fillna(-1).to_numpy(), regen.rt.fillna(-1).to_numpy()))


def recovery_parameters(fits):
    """True vs recovered parameters from the model-recovery fits where generator == fitted model.

    The generating parameters are found by regenerating each saved dataset from the candidate fits
    (final, or DE-only); if neither reproduces it exactly, the final fit is used and flagged.
    """
    de = Fi.load_fits(C.TABLES / "fits_lapse_de.csv")
    rec = pd.read_csv(C.TABLES / "recovery_fits.csv")
    rows = []
    for r in rec[rec.generator == rec.fit_model].itertuples():
        final = fits[(fits.model == r.generator) & (fits.mouse == r.mouse)].params.iloc[0]
        first = de[(de.model == r.generator) & (de.mouse == r.mouse)].params.iloc[0]
        truth, source = final, "final fit (approximate)"
        for cand, label in ((final, "final fit"), (first, "DE fit")):
            if _dataset_matches(r.generator, cand, r.mouse):
                truth, source = cand, label
                break
        recovered = json.loads(r.params)
        box = Fi.bounds(r.generator, True)
        for name, (lo, hi) in box.items():
            rows.append({"model": r.generator, "mouse": r.mouse, "parameter": name, "true": truth[name],
                         "recovered": recovered[name], "error_frac_of_range": (recovered[name] - truth[name]) / (hi - lo),
                         "truth_source": source})
    return _table(pd.DataFrame(rows), "param_recovery_existing")


DDM_N_SETS = 20


def _ddm_recovery_job(job):
    i, params, mouse = job
    sim = R.make_dataset("ddm", params, mouse, seed=C.SEED + 50_000 + 100 * i)
    row = Fi.fit_dataset("ddm", sim, True, maxiter=30, label=mouse)
    pol = Fi.polish_dataset("ddm", sim, json.loads(row["params"]), row["ll"])
    return {"set": i, "mouse": mouse, "n_trials": row["n_trials"],
            **{f"true_{k}": v for k, v in params.items()},
            **{f"fit_{k}": v for k, v in pol["params"].items()}}


def ddm_parameter_recovery(fits, workers=6, mouse="Hench"):
    """Rule 5 properly for the DDM: 20 known parameter sets drawn within the fitted range."""
    p = param_frame(fits, "ddm")
    box = Fi.bounds("ddm", True)
    rng = np.random.default_rng(C.SEED + 7)
    sets = []
    for _ in range(DDM_N_SETS):
        s = {}
        for name, (lo, hi) in box.items():
            a, b = p[name].min(), p[name].max()
            pad = 0.1 * (b - a)
            s[name] = float(rng.uniform(max(lo, a - pad), min(hi, b + pad)))
        sets.append(s)
    jobs = [(i, s, mouse) for i, s in enumerate(sets)]
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        out = [f.result() for f in as_completed([pool.submit(_ddm_recovery_job, j) for j in jobs])]
    table = _table(pd.DataFrame(out).sort_values("set"), "param_recovery_ddm")
    names = list(box)
    fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.2))
    summary = {}
    for ax, name in zip(axes, names):
        t, f = table[f"true_{name}"], table[f"fit_{name}"]
        r = float(np.corrcoef(t, f)[0, 1])
        summary[name] = {"r": r, "mean_bias": float((f - t).mean())}
        ax.plot(t, f, "o", color=MODEL_COLORS["ddm"], markersize=4)
        lim = [min(t.min(), f.min()), max(t.max(), f.max())]
        ax.plot(lim, lim, color=INK_2, linewidth=0.8)
        ax.set(xlabel=f"true {name}", ylabel=f"recovered {name}" if name == names[0] else None,
               title=f"{name}: r = {r:.2f}")
    fig.suptitle(f"DDM parameter recovery: {DDM_N_SETS} known parameter sets in the fitted range, "
                 f"{mouse}'s trial structure", x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    rec_corr = table[[f"fit_{n}" for n in names]].corr(method="spearman")
    true_corr = table[[f"true_{n}" for n in names]].corr(method="spearman")
    summary["max_abs_recovered_param_corr"] = float(np.abs(rec_corr.to_numpy()[np.triu_indices(len(names), 1)]).max())
    summary["max_abs_true_param_corr"] = float(np.abs(true_corr.to_numpy()[np.triu_indices(len(names), 1)]).max())
    return table, summary, save(fig, "rigor_ddm_param_recovery")


# C. model recovery with AIC and the inversion matrix (rule 6) ------------------------------------

def model_recovery_criteria():
    rec = pd.read_csv(C.TABLES / "recovery_fits.csv")
    rec["aic"] = 2 * rec.k - 2 * rec.ll
    out = {}
    for crit in ("bic", "aic"):
        best = rec.loc[rec.groupby(["generator", "mouse"])[crit].idxmin()]
        conf = pd.crosstab(best.generator, best.fit_model).reindex(index=MODELS, columns=MODELS, fill_value=0)
        p_fit_given_sim = conf.div(conf.sum(axis=1), axis=0)
        inversion = p_fit_given_sim.div(p_fit_given_sim.sum(axis=0), axis=1).T
        out[crit] = (conf, inversion)
        conf.reset_index().to_csv(C.TABLES / f"recovery_confusion_{crit}.csv", index=False)
        inversion.reset_index().rename(columns={"fit_model": "best_fit_model"}).to_csv(
            C.TABLES / f"recovery_inversion_{crit}.csv", index=False)
    return out


# D. absolute fit against baselines (rules 2 and 8) --------------------------------------------------

def absolute_fit(fits):
    drive = data.load_drive()
    rows = []
    for mouse in sorted(fits.mouse.unique()):
        obj = Fi.Objective("ddm", Fi.mouse_trials(mouse), drive)
        counts, n = obj.counts, obj.n_trials
        n_cells = counts.shape[1]
        pooled = counts.sum(axis=0)
        ll_uniform = n * np.log(1 / n_cells)
        ll_blind = float((counts * np.log(np.where(pooled > 0, pooled / pooled.sum(), 1))).sum())
        cond = counts.sum(axis=1, keepdims=True)
        ll_sat = float((counts * np.log(np.where(counts > 0, counts / cond, 1))).sum())
        base = {"mouse": mouse, "n_trials": n, "ll_uniform": ll_uniform, "ll_stimulus_blind": ll_blind,
                "ll_saturated": ll_sat, "bic_stimulus_blind": (n_cells - 1) * np.log(n) - 2 * ll_blind,
                "bic_saturated": counts.shape[0] * (n_cells - 1) * np.log(n) - 2 * ll_sat}
        for r in fits[fits.mouse == mouse].itertuples():
            rows.append({**base, "model": r.model, "ll_model": r.ll, "bic_model": r.bic,
                         "avg_trial_likelihood": np.exp(r.ll / n),
                         "frac_explainable_ll": (r.ll - ll_blind) / (ll_sat - ll_blind)})
    table = _table(pd.DataFrame(rows), "absolute_fit")
    summary = table.groupby("model").agg(
        avg_trial_likelihood=("avg_trial_likelihood", "median"),
        frac_explainable_ll=("frac_explainable_ll", "median"),
        mice_beating_blind_bic=("bic_model", lambda s: int((s < table.loc[s.index, "bic_stimulus_blind"]).sum())),
        mice_beating_saturated_bic=("bic_model", lambda s: int((s < table.loc[s.index, "bic_saturated"]).sum())))
    first = table.drop_duplicates("mouse")
    summary.loc["(uniform baseline)", "avg_trial_likelihood"] = float(np.median(np.exp(first.ll_uniform / first.n_trials)))
    summary.loc["(stimulus-blind)", "avg_trial_likelihood"] = float(np.median(np.exp(first.ll_stimulus_blind / first.n_trials)))
    summary.loc["(saturated ceiling)", "avg_trial_likelihood"] = float(np.median(np.exp(first.ll_saturated / first.n_trials)))
    return table, summary


# E. individual differences (rule 9) --------------------------------------------------------------

def individual_differences(fits):
    trials = data.load_trials()
    rows = []
    for mouse, t in trials.groupby("mouse"):
        easy = t[t.delta_c.abs() >= 0.5]
        moved_easy = easy[easy.response != 0]
        valid = t[t.valid_rt & (t.delta_c != 0)]
        rows.append({"mouse": mouse, "nogo_easy": float((easy.response == 0).mean()),
                     "accuracy_easy": float((np.sign(moved_easy.delta_c) == moved_easy.response).mean()),
                     "median_rt": float(t[t.valid_rt].rt.median()),
                     "left_bias": float((t[t.response != 0].response == 1).mean())})
    behav = pd.DataFrame(rows).set_index("mouse")
    pairs = [("lapse", "nogo_easy"), ("ter", "median_rt"), ("bias", "left_bias"), ("z", "left_bias"),
             ("sigma", "accuracy_easy"), ("w_inh", "accuracy_easy"), ("threshold", "median_rt"),
             ("a", "median_rt")]
    out = []
    for model in MODELS:
        p = param_frame(fits, model)
        for param, measure in pairs:
            if param in p:
                r = spearmanr(p[param], behav.loc[p.index, measure])
                out.append({"model": model, "parameter": param, "behaviour": measure,
                            "spearman_r": r.statistic, "p": r.pvalue, "n_mice": len(p)})
    table = _table(pd.DataFrame(out), "individual_differences")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, model in zip(axes, MODELS):
        p = param_frame(fits, model)
        x = behav.loc[p.index, "nogo_easy"]
        ax.plot(x, p.lapse, "o", color=MODEL_COLORS[model])
        r = table[(table.model == model) & (table.parameter == "lapse")].iloc[0]
        p_text = "p < 0.001" if r.p < 0.001 else f"p = {r.p:.3f}"
        ax.set(xlabel="mouse P(no-go | |Δc| ≥ 0.5)", title=f"{MODEL_NAMES[model]}: ρ = {r.spearman_r:.2f}, {p_text}")
    axes[0].set_ylabel("fitted lapse probability")
    fig.suptitle("Does the lapse parameter track how often each mouse skips easy trials?",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return table, save(fig, "rigor_individual_differences")


# F. multiple random starting points (rule 4) -----------------------------------------------------

N_STARTS = 10


def _start_job(job):
    model, mouse, x0, maxfev = job
    trials = Fi.mouse_trials(mouse)
    obj = Fi.Objective(model, trials, data.load_drive(), n_sim=Fi.N_POLISH, lapse=True)
    box = np.array(list(Fi.bounds(model, True).values()))
    res = minimize(obj, x0, method="Nelder-Mead", bounds=box,
                   options={"maxfev": maxfev, "xatol": 1e-3, "fatol": 0.5})
    params = obj.params(res.x)
    return {"model": model, "mouse": mouse, "start": json.dumps(dict(zip(obj.names, map(float, x0)))),
            "ll": obj.log_likelihood(params, Fi.N_SCORE, seed=Fi.SCORE_SEED), "params": json.dumps(params)}


def multistart(fits, mouse="Theiler", workers=6, maxfev=400):
    rng = np.random.default_rng(C.SEED + 11)
    jobs = []
    for model in MODELS:
        box = np.array(list(Fi.bounds(model, True).values()))
        for _ in range(N_STARTS):
            jobs.append((model, mouse, box[:, 0] + rng.random(len(box)) * (box[:, 1] - box[:, 0]), maxfev))
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        out = [f.result() for f in as_completed([pool.submit(_start_job, j) for j in jobs])]
    table = _table(pd.DataFrame(out), "multistart")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    summary = {}
    for model in MODELS:
        t = table[table.model == model].reset_index(drop=True)
        best_so_far = np.maximum.accumulate(t.ll.to_numpy())
        ours = fits[(fits.model == model) & (fits.mouse == mouse)].ll.iloc[0]
        ax.plot(np.arange(1, len(t) + 1), best_so_far - ours, "o-", color=MODEL_COLORS[model],
                label=MODEL_NAMES[model])
        summary[model] = {"our_ll": float(ours), "best_random_start_ll": float(t.ll.max()),
                          "median_random_start_ll": float(t.ll.median()),
                          "starts_within_2ll_of_ours": int((t.ll >= ours - 2).sum())}
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set(xlabel="number of random starting points (Nelder-Mead)",
           ylabel="best LL so far − our fit's LL",
           title=f"Local optima check, {mouse}: above 0 would mean we missed a better fit")
    ax.legend()
    fig.tight_layout()
    return table, summary, save(fig, "rigor_multistart")
