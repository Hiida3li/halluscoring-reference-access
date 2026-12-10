"""Command line: python -m halluscoring <command>."""

from __future__ import annotations

import argparse
import sys

from halluscoring.settings import SetupError, load_settings


def _confirm(question: str) -> bool:
    try:
        return input(question).strip().lower() == "y"
    except EOFError:
        return False


def _train(settings, names: list[str], run_all: bool) -> None:
    from halluscoring.runs import estimate_seconds, git_commit, is_done, plan, run_on_modal

    specs = plan(settings)
    if run_all == bool(names):
        raise SetupError("give run names, or --all, but not both")
    if run_all:
        chosen = [s for s in specs if not is_done(settings, s.name)]
    else:
        by_name = {s.name: s for s in specs}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SetupError(f"unknown runs {unknown}: see `python -m halluscoring status`")
        done = [n for n in names if is_done(settings, n)]
        if done:
            raise SetupError(f"already done: {done} (delete the run folder to run it again)")
        chosen = [by_name[n] for n in names]
    if not chosen:
        print("nothing to run: every planned run is done")
        return
    git_commit()  # stops here if there are uncommitted changes
    price = settings.modal.price_per_hour
    seconds = estimate_seconds(settings, chosen)
    print(f"{len(chosen)} run(s) to do on a Modal L4 GPU")
    if seconds is not None:
        print(f"estimated {seconds / 3600:.1f} GPU hours, about ${seconds / 3600 * price:.2f}")
    if run_all and not _confirm("Start? [y/N] "):
        print("stopped: nothing was started")
        return
    run_on_modal(chosen, settings)
    pending = [s for s in specs if not is_done(settings, s.name)]
    seconds = estimate_seconds(settings, pending)
    if pending and seconds is not None:
        print(
            f"\nstill to do: {len(pending)} runs, about {seconds / 3600:.1f} GPU hours, "
            f"about ${seconds / 3600 * price:.2f}"
        )


def _status(settings) -> None:
    from halluscoring.baselines import BASELINES
    from halluscoring.runs import is_done, plan

    names = list(BASELINES) + [s.name for s in plan(settings)]
    for name in names:
        print(f"{'done' if is_done(settings, name) else '-':<5} {name}")
    done = sum(is_done(settings, n) for n in names)
    print(f"{done} of {len(names)} runs done")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m halluscoring")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch-data", help="download the pinned starter-kit files and check them")
    audit = sub.add_parser("audit", help="count what is in the data; write docs/data_audit.md")
    audit.add_argument("--no-tokens", action="store_true", help="skip the token counts")
    sub.add_parser("baselines", help="run the two CPU baselines (a few seconds)")
    train = sub.add_parser("train", help="run GPU jobs on Modal, one after another")
    train.add_argument("runs", nargs="*", help="run names, for example marbertv2-qa-s42")
    train.add_argument("--all", action="store_true", help="every planned run not done yet")
    sub.add_parser("status", help="list the planned runs and which are done")
    report = sub.add_parser("report", help="collect runs into results/ and update the README")
    report.add_argument("--check", action="store_true", help="recompute and compare, write nothing")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        if args.command == "fetch-data":
            from halluscoring.data import fetch_kit

            fetch_kit(settings)
        elif args.command == "audit":
            from halluscoring.audit import AUDIT_FILE, count, render, token_lengths
            from halluscoring.data import load_task_data

            data = load_task_data(settings)
            tokens = [] if args.no_tokens else token_lengths(data, settings)
            AUDIT_FILE.parent.mkdir(exist_ok=True)
            AUDIT_FILE.write_text(render(count(data, settings), tokens, settings))
            print(f"wrote {AUDIT_FILE.relative_to(AUDIT_FILE.parents[1])}")
        elif args.command == "baselines":
            from halluscoring.runs import run_baselines

            run_baselines(settings)
        elif args.command == "train":
            _train(settings, args.runs, args.all)
        elif args.command == "status":
            _status(settings)
        elif args.command == "report":
            from halluscoring.report import check_report, write_report

            if args.check:
                return 0 if check_report(settings) else 1
            write_report(settings)
    except SetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
