"""Command line: `voc data`, `voc run`, `voc figures`, `voc report`.

Each experiment is a config dataclass plus a run function; this module only
translates flags into the config and prints where the results went.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from voc.constants import MAX_P, TRAINING_WINDOWS
from voc.core.compute import ComputeConfig
from voc.experiments.kmz import KMZConfig, run_kmz
from voc.experiments.lgd import LGDConfig, run_lgd
from voc.experiments.lgd_benchmarks import run_lgd_benchmarks
from voc.experiments.lgd_robustness import (
    median_default_date,
    robustness_variants,
    run_lgd_robustness,
)
from voc.lgd_data import build_defaults_cache, propose_default_cutoff, read_defaults
from voc.macro import UNEMPLOYMENT_URL, prepare_macro
from voc.reports.intercept import write_intercept_report
from voc.reports.kmz import write_kmz_report
from voc.reports.lgd import write_lgd_intercept_report, write_lgd_report
from voc.reports.lgd_benchmarks import write_lgd_benchmark_report
from voc.reports.lgd_eda import write_lgd_eda
from voc.reports.lgd_robustness import write_lgd_robustness_report
from voc.reports.thesis import REPORT_FOLDER, write_thesis_report
from voc.runs import find_latest, find_run_dir, recorded_run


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
    macro = datasets.add_parser("macro", help="state house prices and unemployment")
    macro.add_argument(
        "--unemployment-file",
        required=True,
        help=f"saved in a browser from {UNEMPLOYMENT_URL}; BLS refuses scripts",
    )
    macro.add_argument("--hpi-file", help="saved FHFA state file (default: download it)")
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

    lgd = experiments.add_parser("lgd", help="loss given default, 5-fold cross-validation")
    _add_lgd_options(lgd)
    lgd.add_argument("--no-intercept", action="store_true", help="KMZ's model, for comparison")
    _add_run_options(lgd)
    lgd.set_defaults(handler=_run_lgd)

    robust = experiments.add_parser(
        "lgd-robustness", help="LGD out of time and with a logit target, next to the main design"
    )
    _add_lgd_options(robust)
    robust.add_argument(
        "--cutoff", type=int, help="yyyymm of the out-of-time split (default: median default month)"
    )
    _add_run_options(robust)
    robust.set_defaults(handler=_run_lgd_robustness)

    benchmarks = experiments.add_parser(
        "lgd-benchmarks", help="standard LGD models on the same loans as `voc run lgd`"
    )
    _add_lgd_options(benchmarks)
    _add_run_options(benchmarks)
    benchmarks.set_defaults(handler=_run_lgd_benchmarks)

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

    lgd = exhibits.add_parser("lgd", help="redraw the figures and table of a stored LGD run")
    lgd.add_argument("--run-name", help="which run to draw (default: the latest)")
    lgd.add_argument("--out-dir", default="artifacts")
    lgd.set_defaults(handler=_figures_lgd)

    robust = exhibits.add_parser("lgd-robustness", help="redraw a stored robustness run")
    robust.add_argument("--run-name", help="which run to draw (default: the latest)")
    robust.add_argument("--out-dir", default="artifacts")
    robust.set_defaults(handler=_figures_lgd_robustness)

    benchmarks = exhibits.add_parser("lgd-benchmarks", help="RFF-ridge against standard models")
    benchmarks.add_argument("--run-name", help="benchmark run to draw (default: the latest)")
    benchmarks.add_argument("--curve-run", help="`voc run lgd` run to draw (default: the latest)")
    benchmarks.add_argument("--out-dir", default="artifacts")
    benchmarks.set_defaults(handler=_figures_lgd_benchmarks)

    intercept = exhibits.add_parser("lgd-intercept", help="LGD with and without the intercept")
    intercept.add_argument("--plain-run", help="run with --no-intercept (default: the latest)")
    intercept.add_argument("--intercept-run", help="run with intercept (default: the latest)")
    intercept.add_argument("--out-dir", default="artifacts")
    intercept.set_defaults(handler=_figures_lgd_intercept)

    eda = exhibits.add_parser("lgd-eda", help="exploratory figures of the defaulted loans")
    eda.add_argument("--data-dir", help="folder with the raw files (default: data/freddie-mac)")
    eda.add_argument("--out-dir", default="artifacts")
    eda.set_defaults(handler=_figures_lgd_eda)

    report = commands.add_parser(
        "report", help="every thesis figure and table from the latest runs"
    )
    report.add_argument("--data-dir", help="folder with the raw files (default: data/freddie-mac)")
    report.add_argument("--out-dir", default="artifacts")
    report.set_defaults(handler=_report)
    return parser


def _add_lgd_options(parser: argparse.ArgumentParser) -> None:
    """Flags every LGD experiment has: which loans, how many, how large a model."""
    defaults = LGDConfig()
    parser.add_argument(
        "--train-sizes", type=int, nargs="+", default=defaults.train_sizes, help="N, loans per fit"
    )
    parser.add_argument("--max-p", type=int, default=MAX_P)
    parser.add_argument("--bandwidth", type=float, default=defaults.bandwidth)
    parser.add_argument("--last-default", type=int, help="leave out defaults after this yyyymm")
    parser.add_argument("--data-dir", help="folder with the raw files (default: data/freddie-mac)")


def _lgd_config(args: argparse.Namespace, **settings) -> LGDConfig:
    return LGDConfig(
        train_sizes=tuple(args.train_sizes),
        n_seeds=args.seeds,
        first_seed=args.first_seed,
        max_p=args.max_p,
        bandwidth=args.bandwidth,
        last_default=args.last_default,
        data_dir=args.data_dir,
        compute=_compute_config(args),
        **settings,
    )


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
    with recorded_run(args.out_dir, "kmz", config, name=args.run_name) as run_dir:
        written = run_kmz(config, run_dir)
    for path in written:
        print(f"wrote {path}")


def _run_lgd(args: argparse.Namespace) -> None:
    config = _lgd_config(args, intercept=not args.no_intercept)
    with recorded_run(args.out_dir, "lgd", config, name=args.run_name) as run_dir:
        written = run_lgd(config, run_dir)
    for path in written + write_lgd_report(run_dir):
        print(f"wrote {path}")


def _run_lgd_robustness(args: argparse.Namespace) -> None:
    config = _lgd_config(args)
    cutoff = args.cutoff or median_default_date(config)
    variants = robustness_variants(config, cutoff=cutoff)
    # The out-of-time config is the one that also records the cutoff.
    with recorded_run(
        args.out_dir, "lgd-robustness", variants["out_of_time"], name=args.run_name
    ) as run_dir:
        written = run_lgd_robustness(variants, run_dir)
    for path in written + write_lgd_robustness_report(run_dir):
        print(f"wrote {path}")


def _run_lgd_benchmarks(args: argparse.Namespace) -> None:
    config = _lgd_config(args)
    with recorded_run(args.out_dir, "lgd-benchmarks", config, name=args.run_name) as run_dir:
        written = run_lgd_benchmarks(config, run_dir)
    for path in written + write_lgd_benchmark_report(run_dir, curve_run=None):
        print(f"wrote {path}")
    print("draw the figures with `voc figures lgd-benchmarks`")


def _figures_kmz(args: argparse.Namespace) -> None:
    for path in write_kmz_report(find_run_dir(args.out_dir, "kmz", name=args.run_name)):
        print(f"wrote {path}")


def _figures_lgd(args: argparse.Namespace) -> None:
    for path in write_lgd_report(find_run_dir(args.out_dir, "lgd", name=args.run_name)):
        print(f"wrote {path}")


def _figures_lgd_robustness(args: argparse.Namespace) -> None:
    run_dir = find_run_dir(args.out_dir, "lgd-robustness", name=args.run_name)
    for path in write_lgd_robustness_report(run_dir):
        print(f"wrote {path}")


def _figures_lgd_benchmarks(args: argparse.Namespace) -> None:
    run_dir = find_run_dir(args.out_dir, "lgd-benchmarks", name=args.run_name)
    if args.curve_run is not None:
        curve_run = find_run_dir(args.out_dir, "lgd", name=args.curve_run)
    else:
        curve_run = find_latest(args.out_dir, "lgd", intercept=True)
    for path in write_lgd_benchmark_report(run_dir, curve_run):
        print(f"wrote {path}")


def _intercept_pair(args: argparse.Namespace, experiment: str) -> tuple[Path, Path]:
    """The run without and the run with intercept: named ones, or the latest."""

    def pick(name: str | None, *, intercept: bool) -> Path:
        if name is not None:
            return find_run_dir(args.out_dir, experiment, name=name)
        return find_latest(args.out_dir, experiment, intercept=intercept)

    return pick(args.plain_run, intercept=False), pick(args.intercept_run, intercept=True)


def _figures_intercept(args: argparse.Namespace) -> None:
    plain, centered = _intercept_pair(args, "kmz")
    # Stored with the intercept run, which exists only for this comparison.
    for path in write_intercept_report(plain, centered, centered / "vs_no_intercept"):
        print(f"wrote {path}")


def _figures_lgd_intercept(args: argparse.Namespace) -> None:
    plain, centered = _intercept_pair(args, "lgd")
    # Here the run without intercept is the one made for the comparison.
    for path in write_lgd_intercept_report(plain, centered, plain / "vs_intercept"):
        print(f"wrote {path}")


def _data_lgd(args: argparse.Namespace) -> None:
    path = build_defaults_cache(
        args.data_dir, macro_dir=args.macro_dir, with_macro=not args.without_macro
    )
    print(f"wrote {path}: {len(read_defaults(args.data_dir)):,} defaulted loans")


def _data_macro(args: argparse.Namespace) -> None:
    for path in prepare_macro(
        args.unemployment_file, hpi_file=args.hpi_file, macro_dir=args.macro_dir
    ):
        print(f"wrote {path}")


def _figures_lgd_eda(args: argparse.Namespace) -> None:
    defaults = read_defaults(args.data_dir)
    cutoff, months = propose_default_cutoff(defaults)
    for path in write_lgd_eda(defaults, Path(args.out_dir) / "lgd-eda"):
        print(f"wrote {path}")
    print(f"90% of workouts end within {months:.0f} months: keep defaults up to {cutoff}")


def _report(args: argparse.Namespace) -> None:
    written, missing = write_thesis_report(Path(args.out_dir), data_dir=args.data_dir)
    print(f"wrote {len(written)} figures and tables to {Path(args.out_dir) / REPORT_FOLDER}")
    for title, reason in missing.items():
        print(f"left out: {title} ({reason})")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
