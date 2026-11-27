"""Model recovery: can the fitting pipeline tell the three models apart?

For a few mice, each fitted model generates a synthetic dataset with the mouse's own trials
(same contrast pairs, same counts). Every model is then fitted to every dataset the same way as
the real data (differential evolution, then one Nelder-Mead round), and BIC picks a winner.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import fitting as Fi
from . import models as M
from . import data
from .figures_models import MODEL_NAMES
from .plotting import INK, save
from .system import disable_efficiency_mode

MODELS = ("ddm", "lca", "attractor")
DATASETS = C.ROOT / "results" / "recovery"
MAXITER = 30


def recovery_mice(fits, n=3):
    return (fits[fits.model == "ddm"].sort_values("n_trials", ascending=False).mouse.head(n).tolist())


def make_dataset(gen_model, params, mouse, seed=C.SEED + 30_000):
    """One simulated trial per real fitted trial; early model moves are dropped like early mouse moves."""
    trials = Fi.mouse_trials(mouse)
    traces = M.drive_traces(data.load_drive(), C.RT_MAX)
    rows = []
    for i, ((cl, cr), g) in enumerate(trials.groupby(["contrast_left", "contrast_right"])):
        choice, rt, _ = M.simulate(gen_model, params, cl, cr, len(g), seed + i, traces)
        rows.append(pd.DataFrame({"contrast_left": cl, "contrast_right": cr, "response": choice, "rt": rt}))
    sim = pd.concat(rows, ignore_index=True)
    sim = sim[(sim.response == 0) | (sim.rt >= C.RT_MIN)].reset_index(drop=True)
    sim["no_decision"] = sim.response == 0
    sim["delta_c"] = sim.contrast_left - sim.contrast_right
    sim["valid_rt"] = ~sim.no_decision
    return sim


def _job(job):
    gen_model, mouse, fit_model, lapse = job
    sim = pd.read_csv(DATASETS / f"{gen_model}_{mouse}.csv")
    row = Fi.fit_dataset(fit_model, sim, lapse, maxiter=MAXITER, label=mouse)
    polished = Fi.polish_dataset(fit_model, sim, json.loads(row["params"]), row["ll"])
    ll = polished["ll"]
    return {"generator": gen_model, "mouse": mouse, "fit_model": fit_model, "n_trials": row["n_trials"],
            "k": row["k"], "ll": ll, "bic": row["k"] * np.log(row["n_trials"]) - 2 * ll,
            "ll_de": row["ll"], "seconds": row["seconds"] + polished["polish_seconds"],
            "params": json.dumps(polished["params"])}


def run(fits, workers=14, mice=None, generators=MODELS):
    """Datasets are written once to results/recovery/ and reused, so a generator's data come from
    whichever fit existed when it was first run."""
    path = C.TABLES / "recovery_fits.csv"
    DATASETS.mkdir(parents=True, exist_ok=True)
    mice = mice or recovery_mice(fits)
    lapse = "lapse" in fits.params.iloc[0]
    for _, r in fits[fits.mouse.isin(mice) & fits.model.isin(generators)].iterrows():
        out = DATASETS / f"{r.model}_{r.mouse}.csv"
        if not out.exists():
            make_dataset(r.model, r.params, r.mouse).to_csv(out, index=False)
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev.generator, prev.mouse, prev.fit_model))
    jobs = [(g, m, f, lapse) for f in ("attractor", "lca", "ddm") for g in generators for m in mice
            if (g, m, f) not in done and (DATASETS / f"{g}_{m}.csv").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} recovery fits to run (mice {mice}, lapse={lapse})", flush=True)
    disable_efficiency_mode()
    with ProcessPoolExecutor(workers, initializer=disable_efficiency_mode) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(jobs)}] data from {row['generator']:9s} "
                  f"{row['mouse']:10s} fitted by {row['fit_model']:9s} BIC {row['bic']:9.1f} "
                  f"({row['seconds'] / 60:.0f} min)", flush=True)
    return summarise()


def summarise():
    fits = pd.read_csv(C.TABLES / "recovery_fits.csv")
    best = (fits.loc[fits.groupby(["generator", "mouse"]).bic.idxmin()]
            [["generator", "mouse", "fit_model"]].rename(columns={"fit_model": "winner"}))
    confusion = pd.crosstab(best.generator, best.winner).reindex(index=MODELS, columns=MODELS, fill_value=0)
    pivot = fits.pivot_table(index=["generator", "mouse"], columns="fit_model", values="bic")
    margin = pivot.apply(lambda r: r.drop(r.name[0]).min() - r[r.name[0]], axis=1).rename("bic_margin_true")
    detail = best.merge(margin.reset_index(), on=["generator", "mouse"])
    confusion.to_csv(C.TABLES / "recovery_confusion.csv")
    detail.to_csv(C.TABLES / "recovery_detail.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(confusion.to_numpy(), cmap="Blues", vmin=0, vmax=confusion.to_numpy().sum(axis=1).max())
    for i in range(3):
        for j in range(3):
            v = confusion.iloc[i, j]
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v >= 2 else INK, fontsize=12)
    ax.set_xticks(range(3), [MODEL_NAMES[m] for m in MODELS])
    ax.set_yticks(range(3), [MODEL_NAMES[m] for m in MODELS])
    ax.set(xlabel="model chosen by BIC", ylabel="model that generated the data",
           title=f"Model recovery ({len(best)} datasets)")
    ax.grid(False)
    fig.tight_layout()
    return confusion, detail, save(fig, "extra_model_recovery")
