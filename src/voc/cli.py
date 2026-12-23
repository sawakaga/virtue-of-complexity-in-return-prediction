"""Command line: `voc run <experiment>`.

Each experiment is a config dataclass plus a run function; this module only
translates flags into the config and prints where the results went.
"""

from __future__ import annotations

import argparse

from voc.constants import MAX_P, TRAINING_WINDOWS
from voc.core.compute import ComputeConfig
from voc.experiments.kmz import KMZConfig, run_kmz
from voc.runs import create_run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voc", description="RFF-ridge complexity experiments.")
    commands = parser.add_subparsers(required=True, metavar="command")

    run = commands.add_parser("run", help="fit an experiment and store its metrics")
    experiments = run.add_subparsers(required=True, metavar="experiment")

    kmz = experiments.add_parser("kmz", help="market timing (Kelly, Malamud, Zhou 2024)")
    kmz.add_argument("--windows", type=int, nargs="+", default=TRAINING_WINDOWS)
    kmz.add_argument("--max-p", type=int, default=MAX_P)
    kmz.add_argument("--intercept", action="store_true", help="add an unpenalized intercept")
    kmz.add_argument("--save-predictions", action="store_true", help="also store every forecast")
    _add_run_options(kmz)
    kmz.set_defaults(handler=_run_kmz)
    return parser


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """Flags every experiment has: seeds, output folder, compute settings."""
    parser.add_argument("--seeds", type=int, default=10, help="number of random weight draws")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--run-name", help="folder name of this run (default: date and time)")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float64", "float32"], default="auto")
    parser.add_argument("--chunk-splits", type=int, default=128)
    parser.add_argument("--chunk-half-features", type=int, default=1024)


def _compute_config(args: argparse.Namespace) -> ComputeConfig:
    return ComputeConfig(
        device=args.device,
        dtype=args.dtype,
        chunk_splits=args.chunk_splits,
        chunk_half_features=args.chunk_half_features,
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


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
