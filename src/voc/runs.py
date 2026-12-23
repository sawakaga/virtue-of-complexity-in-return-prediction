"""Run folders: artifacts/<experiment>/<run name>/.

Each holds the config.json it was started with and, once every fit is done, a
finished.json. Looking for "the latest run" only considers finished ones.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from voc.data import project_root
from voc.device import resolve_device

CONFIG_FILE = "config.json"
FINISHED_FILE = "finished.json"


def git_commit() -> str | None:
    """Commit of the checkout, with "-dirty" when files differ from it."""
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=project_root(),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def create_run_dir(root: Path | str, experiment: str, config, *, name: str | None = None) -> Path:
    """Make the run folder and record the config and commit that produced it.

    An existing name is refused, so results of two configs never mix.
    """
    name = name or datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = Path(root) / experiment / name
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {"experiment": experiment, "git_commit": git_commit(), "config": asdict(config)}
    (run_dir / CONFIG_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return run_dir


@contextmanager
def recorded_run(
    root: Path | str, experiment: str, config, *, name: str | None = None
) -> Iterator[Path]:
    """Make a run folder and, if the body succeeds, record runtime and device."""
    run_dir = create_run_dir(root, experiment, config, name=name)
    start = time.perf_counter()
    yield run_dir
    record = {
        "seconds": round(time.perf_counter() - start, 1),
        "device": str(resolve_device(config.compute.device)),
        "workers": config.compute.workers,
    }
    (run_dir / FINISHED_FILE).write_text(json.dumps(record, indent=2) + "\n")


def find_run_dir(root: Path | str, experiment: str, *, name: str | None = None) -> Path:
    """The named run (finished or not), or the most recently started finished one."""
    if name is None:
        return find_latest(root, experiment)
    run_dir = Path(root) / experiment / name
    if not (run_dir / CONFIG_FILE).exists():
        raise FileNotFoundError(f"no run named {name!r} under {run_dir.parent}")
    return run_dir


def read_config(run_dir: Path) -> dict:
    """The config a run was started with."""
    return json.loads((run_dir / CONFIG_FILE).read_text())["config"]


def find_latest(root: Path | str, experiment: str, **settings) -> Path:
    """The most recently started finished run whose config has these settings."""
    parent = Path(root) / experiment
    finished = [path.parent for path in parent.glob(f"*/{FINISHED_FILE}")]
    finished.sort(key=lambda run_dir: (run_dir / CONFIG_FILE).stat().st_mtime, reverse=True)
    for run_dir in finished:
        config = read_config(run_dir)
        if all(config.get(key) == value for key, value in settings.items()):
            return run_dir
    wanted = f" with {settings}" if settings else ""
    raise FileNotFoundError(
        f"no finished {experiment} run{wanted} under {parent}; start one with `voc run {experiment}`"
    )
