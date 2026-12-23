"""Command line: `voc data`, `voc run <experiment>`, `voc figures <experiment>`.

Each experiment is a config dataclass plus a run function; this module only
translates flags into the config and prints where the results went.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from voc.constants import MAX_P, TRAINING_WINDOWS
from voc.core.compute import ComputeConfig
from voc.experiments.kmz import KMZConfig, run_kmz
from voc.lgd_data import build_defaults_cache, propose_default_cutoff, read_defaults
from voc.macro import download_macro
from voc.reports.intercept import write_intercept_report
from voc.reports.kmz import write_kmz_report
from voc.reports.lgd_eda import write_lgd_eda
from voc.runs import create_run_dir, find_latest, find_run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voc", description="RFF-ridge complexity experiments.")
    commands = parser.add_subparsers(required=True, metavar="command")

    data = commands.add_parser("data", help="prepare a cached dataset")
    datasets = data.add_subparsers(required=True, metavar="dataset")
    lgd = datasets.add_parser("lgd", help="Freddie Mac defaults with their realized LGD")
    lgd.add_argument("--data-dir", help="folder with the raw files (default: data/freddie-mac)")
    lgd.add_argument("--macro-dir", help="folder with the macro files (default: data/macro)")
    lgd.add_argument("--without-macro", action="store_true", help="leave the macro variables out")
    lgd.set_defaults(handler=_data_lgd)
    macro = datasets.add_parser("macro", help="download state house prices and unemployment")
    macro.add_argument("--macro-dir", help="where to store them (default: data/macro)")
    macro.set_defaults(handler=_data_macro)

    run = commands.add_parser("run", help="fit an experiment and store its metrics")
    experiments = run.add_subparsers(required=True, metavar="experiment")

    kmz = experiments.add_parser("kmz", help="market timing (Kelly, Malamud, Zhou 2024)")
    kmz.add_argument("--windows", type=int, nargs="+", default=TRAINING_WINDOWS)
    kmz.add_argument("--max-p", type=int, default=MAX_P)
    kmz.add_argument("--intercept", action="store_true", help="add an unpenalized intercept")
    kmz.add_argument("--save-predictions", action="store_true", help="also store every forecast")
    _add_run_options(kmz)
    kmz.set_defaults(handler=_run_kmz)

    figures = commands.add_parser("figures", help="draw figures and tables from a stored run")
    exhibits = figures.add_subparsers(required=True, metavar="experiment")
    kmz = exhibits.add_parser("kmz", help="complexity curves, cumulative returns, paper table")
    kmz.add_argument("--run-name", help="which run to draw (default: the latest)")
    kmz.add_argument("--out-dir", default="artifacts")
    kmz.set_defaults(handler=_figures_kmz)

    intercept = exhibits.add_parser(
        "kmz-intercept", help="Buncic's critique: intercept, linear benchmark, seed ensemble"
    )
    intercept.add_argument("--plain-run", help="run without intercept (default: the latest)")
    intercept.add_argument("--intercept-run", help="run with --intercept (default: the latest)")
    intercept.add_argument("--out-dir", default="artifacts")
    intercept.set_defaults(handler=_figures_intercept)

    eda = exhibits.add_parser("lgd-eda", help="exploratory figures of the defaulted loans")
    eda.add_argument("--data-dir", help="folder with the raw files (default: data/freddie-mac)")
    eda.add_argument("--out-dir", default="artifacts")
    eda.set_defaults(handler=_figures_lgd_eda)
    return parser


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """Flags every experiment has: seeds, output folder, compute settings."""
    parser.add_argument("--seeds", type=int, default=10, help="number of random weight draws")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--run-name", help="folder name of this run (default: date and time)")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float64", "float32"], default="auto")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (CPU only)")
    parser.add_argument("--chunk-splits", type=int, default=128)
    parser.add_argument("--chunk-half-features", type=int, default=1024)


def _compute_config(args: argparse.Namespace) -> ComputeConfig:
    return ComputeConfig(
        device=args.device,
        dtype=args.dtype,
        chunk_splits=args.chunk_splits,
        chunk_half_features=args.chunk_half_features,
        workers=args.workers,
    )


def _run_kmz(args: argparse.Namespace) -> None:
    config = KMZConfig(
        windows=tuple(args.windows),
        n_seeds=args.seeds,
        first_seed=args.first_seed,
        max_p=args.max_p,
        intercept=args.intercept,
        save_predictions=args.save_predictions,
        compute=_compute_config(args),
    )
    run_dir = create_run_dir(args.out_dir, "kmz", config, name=args.run_name)
    for path in run_kmz(config, run_dir):
        print(f"wrote {path}")


def _figures_kmz(args: argparse.Namespace) -> None:
    for path in write_kmz_report(find_run_dir(args.out_dir, "kmz", name=args.run_name)):
        print(f"wrote {path}")


def _figures_intercept(args: argparse.Namespace) -> None:
    def pick(name: str | None, *, intercept: bool) -> Path:
        if name is not None:
            return find_run_dir(args.out_dir, "kmz", name=name)
        return find_latest(args.out_dir, "kmz", intercept=intercept)

    centered = pick(args.intercept_run, intercept=True)
    plain = pick(args.plain_run, intercept=False)
    # Stored with the intercept run, which exists only for this comparison.
    for path in write_intercept_report(plain, centered, centered / "vs_no_intercept"):
        print(f"wrote {path}")


def _data_lgd(args: argparse.Namespace) -> None:
    path = build_defaults_cache(
        args.data_dir, macro_dir=args.macro_dir, with_macro=not args.without_macro
    )
    print(f"wrote {path}: {len(read_defaults(args.data_dir)):,} defaulted loans")


def _data_macro(args: argparse.Namespace) -> None:
    for path in download_macro(args.macro_dir):
        print(f"wrote {path}")


def _figures_lgd_eda(args: argparse.Namespace) -> None:
    defaults = read_defaults(args.data_dir)
    cutoff, months = propose_default_cutoff(defaults)
    for path in write_lgd_eda(defaults, Path(args.out_dir) / "lgd-eda"):
        print(f"wrote {path}")
    print(f"90% of workouts end within {months:.0f} months: keep defaults up to {cutoff}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
