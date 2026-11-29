import argparse
import time


def cmd_download(args):
    from decision import data
    data.download(force=args.force)


def cmd_preprocess(args):
    from decision import data
    trials, sessions, drive = data.preprocess()
    print(f"\n{len(sessions)} sessions, {len(trials)} trials, {int(trials.valid_rt.sum())} valid RTs")
    print(f"VISp drive from {len(drive['sessions'])} sessions, {int(drive['n_units'])} units")
    cmd_figures(args)


def cmd_figures(args):
    from decision import data, figures_data
    trials = data.load_trials()
    for path in (figures_data.plot_behaviour(trials), figures_data.plot_drive(data.load_drive())):
        print(f"saved {path}")


def cmd_models(args):
    from decision import data, figures_models, models
    traces = models.drive_traces(data.load_drive(), 1.5)
    for path in (figures_models.plot_ddm_check(), figures_models.plot_bifurcation(),
                 figures_models.plot_phase_planes(traces),
                 figures_models.plot_default_predictions(traces, data.load_trials())):
        print(f"saved {path}")


def cmd_fit(args):
    from decision import fitting
    mice = args.mice.split(",") if args.mice else None
    fits = fitting.fit_all(mice=mice, workers=args.workers, refit=args.refit, lapse=args.lapse,
                           table=args.table)
    print(fits.groupby("model")[["ll", "aic", "bic"]].sum().round(1))


def cmd_polish(args):
    from decision import fitting
    fits = fitting.polish_all(workers=args.workers, step_frac=args.step, table=args.table)
    print(fits.groupby("model")[["ll", "aic", "bic"]].sum().round(1))


def cmd_evaluate(args):
    from decision import results
    totals, ks, paths = results.evaluate()
    print(totals.round(1).to_string())
    for p in paths:
        print(f"saved {p}")


def cmd_neural(args):
    from decision import results
    summary, paths = results.neural_benchmark()
    print(summary)
    for p in paths:
        print(f"saved {p}")


def cmd_lesions(args):
    from decision import results
    _, _, zero, path = results.lesion_experiments()
    print(zero.round(3).to_string())
    table, path2 = results.decoder_comparison()
    print(table.round(3).to_string())
    print(f"saved {path}\nsaved {path2}")


def cmd_extras(args):
    import json
    from decision import config, data, evaluation, extras, fitting
    fits = fitting.load_fits()
    only = set(args.only.split(",")) if args.only else None
    summary = {}

    def want(name):
        return only is None or name in only

    if want("group"):
        pairwise, rfx = extras.group_stats(fits)
        print(pairwise.round(3).to_string(), rfx.round(3).to_string(), sep="\n")
        summary["group"] = {"pairwise": pairwise.to_dict("records"), "rfx": rfx.to_dict("records")}
    if want("noise"):
        _, pairs = extras.likelihood_noise(fits, workers=args.workers)
        print(pairs.round(2).to_string())
        summary["noise"] = pairs.to_dict("records")
    if want("errors"):
        table, s, _ = extras.slow_errors(data.load_trials(), evaluation.all_synthetic(fits))
        print((table.set_index("mouse") * 1000).round(0).to_string(), s, sep="\n")
        summary["slow_errors"] = s
    if want("speed"):
        _, s, _ = extras.trajectory_speed(fits)
        print(s)
        summary["trajectory_speed"] = s
    if want("decoding"):
        _, s, _ = extras.decoding(fits)
        print(s)
        summary["decoding_onsets"] = s
    if want("neural"):
        table, _ = extras.neural_models(fits)
        print(table.round(3).to_string())
        summary["neural_models"] = table.to_dict("records")
    if want("bridge"):
        _, s, _ = extras.bridge_test(fits)
        print(s)
        summary["bridge_reduced"] = s
    if want("identifiability"):
        corr, prof, _ = extras.identifiability(fits, workers=args.workers)
        print(corr.round(2).to_string(), prof.round(1).to_string(), sep="\n")
    path = config.TABLES / "extras_summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **summary}, indent=2, default=float))


def cmd_rigor(args):
    import json

    import numpy as np

    from decision import config, fitting, rigor
    fits = fitting.load_fits()
    only = set(args.only.split(",")) if args.only else {"params", "recovery", "criteria", "absolute", "individual"}
    summary = {}
    if "params" in only:
        dist, strong, _ = rigor.parameter_report(fits)
        print(dist[dist.n_at_bound > 0][["model", "parameter", "n_at_bound", "mice_at_bound"]].to_string())
        print(strong.round(2).to_string())
        summary["params_at_bound"] = dist[dist.n_at_bound > 0][["model", "parameter", "n_at_bound"]].to_dict("records")
        summary["strong_param_correlations"] = strong.to_dict("records")
    if "recovery" in only:
        rec = rigor.recovery_parameters(fits)
        agg = rec.groupby(["model", "parameter"]).error_frac_of_range.agg(lambda e: float(np.abs(e).mean()))
        print(rec.truth_source.value_counts().to_string(), agg.round(3).to_string(), sep="\n")
        summary["param_recovery_existing_mean_abs_error_frac"] = agg.reset_index().to_dict("records")
    if "criteria" in only:
        for crit, (conf, inv) in rigor.model_recovery_criteria().items():
            print(f"{crit} confusion", conf.to_string(), f"{crit} inversion", inv.round(2).to_string(), sep="\n")
            summary[f"recovery_confusion_{crit}"] = conf.to_dict()
    if "absolute" in only:
        _, s = rigor.absolute_fit(fits)
        print(s.round(3).to_string())
        summary["absolute_fit"] = s.reset_index().to_dict("records")
    if "individual" in only:
        table, _ = rigor.individual_differences(fits)
        print(table.round(3).to_string())
        summary["individual_differences"] = table.to_dict("records")
    if "multistart" in only:
        _, s, _ = rigor.multistart(fits, workers=args.workers)
        print(s)
        summary["multistart"] = s
    if "ddmrecovery" in only:
        _, s, _ = rigor.ddm_parameter_recovery(fits, workers=args.workers)
        print(s)
        summary["ddm_param_recovery"] = s
    path = config.TABLES / "rigor_summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **summary}, indent=2, default=str))


def cmd_recover(args):
    from decision import fitting, recovery
    fits = fitting.load_fits(fitting.C.TABLES / args.table)
    confusion, detail, path = recovery.run(
        fits, workers=args.workers, mice=args.mice.split(",") if args.mice else None,
        generators=tuple(args.generators.split(",")) if args.generators else recovery.MODELS)
    print(confusion.to_string(), detail.round(1).to_string(), f"saved {path}", sep="\n")


def cmd_all(args):
    for step in (cmd_figures, cmd_models, cmd_evaluate, cmd_neural, cmd_lesions):
        print(f"\n== {step.__name__[4:]}")
        step(args)


COMMANDS = {
    "download": (cmd_download, "fetch the Steinmetz files from OSF and verify checksums"),
    "preprocess": (cmd_preprocess, "build trial tables, filtered unit arrays and the VISp drive"),
    "figures": (cmd_figures, "redraw data figures from processed files"),
    "models": (cmd_models, "simulator checks, phase planes and default-parameter predictions"),
    "fit": (cmd_fit, "fit DDM, LCA and attractor to each mouse (~1 h on 6 cores)"),
    "polish": (cmd_polish, "refine every saved fit with Nelder-Mead (~20 min)"),
    "evaluate": (cmd_evaluate, "Part 3: BIC/KS comparison and fitted-model figures"),
    "neural": (cmd_neural, "Part 4: MOs trajectories, latencies and slow-manifold bridge"),
    "lesions": (cmd_lesions, "Part 5: in-silico lesions, zero contrast and decoders"),
    "all": (cmd_all, "every figure and table from existing fits (no refitting, ~10 min)"),
    "extras": (cmd_extras, "follow-up analyses: group stats, likelihood noise, slow errors, speed, "
                           "decoding, LCA vs MOs, bridge test, trade-offs (~30 min)"),
    "recover": (cmd_recover, "model recovery on 3 mice (27 fits, ~3-4 h)"),
    "rigor": (cmd_rigor, "Wilson & Collins (2019) checks: parameters, recovery, absolute fit, "
                         "individual differences (~2 min); add --only multistart / ddmrecovery (~30 min)"),
}


def main():
    parser = argparse.ArgumentParser(description="INCM 2026 decision-making project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "download":
            p.add_argument("--force", action="store_true")
        if name in ("fit", "polish"):
            p.add_argument("--table", default="fits.csv", help="CSV in results/tables to write")
        if name == "polish":
            p.add_argument("--workers", type=int, default=10)
            p.add_argument("--step", type=float, default=0.1, help="first simplex step, fraction of range")
        if name == "fit":
            p.add_argument("--mice", help="comma-separated mouse names (default: all)")
            p.add_argument("--workers", type=int, default=8)
            p.add_argument("--refit", action="store_true", help="discard saved fits and start over")
            p.add_argument("--lapse", action="store_true", help="give every model a lapse parameter")
        if name in ("extras", "recover", "rigor"):
            p.add_argument("--workers", type=int, default=12)
        if name == "rigor":
            p.add_argument("--only", help="comma-separated: params,recovery,criteria,absolute,individual,"
                                          "multistart,ddmrecovery")
        if name == "recover":
            p.add_argument("--table", default="fits.csv", help="fits to generate data from")
            p.add_argument("--mice", help="comma-separated mice (default: 3 with most trials)")
            p.add_argument("--generators", help="comma-separated generating models (default: all)")
        if name == "extras":
            p.add_argument("--only", help="comma-separated subset: group,noise,errors,speed,decoding,"
                                          "neural,bridge,identifiability")
    args = parser.parse_args()
    start = time.perf_counter()
    COMMANDS[args.command][0](args)
    print(f"done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
