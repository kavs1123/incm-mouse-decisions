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
    fits = fitting.fit_all(mice=mice, workers=args.workers, refit=args.refit)
    print(fits.groupby("model")[["ll", "aic", "bic"]].sum().round(1))


def cmd_polish(args):
    from decision import fitting
    fits = fitting.polish_all(workers=args.workers, step_frac=args.step)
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
}


def main():
    parser = argparse.ArgumentParser(description="INCM 2026 decision-making project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "download":
            p.add_argument("--force", action="store_true")
        if name == "polish":
            p.add_argument("--workers", type=int, default=10)
            p.add_argument("--step", type=float, default=0.1, help="first simplex step, fraction of range")
        if name == "fit":
            p.add_argument("--mice", help="comma-separated mouse names (default: all)")
            p.add_argument("--workers", type=int, default=8)
            p.add_argument("--refit", action="store_true", help="discard saved fits and start over")
    args = parser.parse_args()
    start = time.perf_counter()
    COMMANDS[args.command][0](args)
    print(f"done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
