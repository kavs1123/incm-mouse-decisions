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
    fits = fitting.fit_all(mice=mice, workers=args.workers)
    print(fits.groupby("model")[["ll", "aic", "bic"]].sum().round(1))


COMMANDS = {
    "download": (cmd_download, "fetch the Steinmetz files from OSF and verify checksums"),
    "preprocess": (cmd_preprocess, "build trial tables, filtered unit arrays and the VISp drive"),
    "figures": (cmd_figures, "redraw data figures from processed files"),
    "models": (cmd_models, "simulator checks, phase planes and default-parameter predictions"),
    "fit": (cmd_fit, "fit DDM, LCA and attractor to each mouse (~1 h on 8 cores)"),
}


def main():
    parser = argparse.ArgumentParser(description="INCM 2026 decision-making project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "download":
            p.add_argument("--force", action="store_true")
        if name == "fit":
            p.add_argument("--mice", help="comma-separated mouse names (default: all)")
            p.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = time.perf_counter()
    COMMANDS[args.command][0](args)
    print(f"done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
