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


COMMANDS = {
    "download": (cmd_download, "fetch the Steinmetz files from OSF and verify checksums"),
    "preprocess": (cmd_preprocess, "build trial tables, filtered unit arrays and the VISp drive"),
    "figures": (cmd_figures, "redraw data figures from processed files"),
}


def main():
    parser = argparse.ArgumentParser(description="INCM 2026 decision-making project")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "download":
            p.add_argument("--force", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    COMMANDS[args.command][0](args)
    print(f"done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
