"""Run folders: artifacts/<experiment>/<run name>/, each with its config.json."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from voc.data import project_root

CONFIG_FILE = "config.json"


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


def find_run_dir(root: Path | str, experiment: str, *, name: str | None = None) -> Path:
    """The named run, or the most recently started one."""
    parent = Path(root) / experiment
    if name is not None:
        run_dir = parent / name
        if not (run_dir / CONFIG_FILE).exists():
            raise FileNotFoundError(f"no run named {name!r} under {parent}")
        return run_dir
    configs = list(parent.glob(f"*/{CONFIG_FILE}"))
    if not configs:
        raise FileNotFoundError(f"no runs under {parent}; start one with `voc run {experiment}`")
    return max(configs, key=lambda path: path.stat().st_mtime).parent


def read_config(run_dir: Path) -> dict:
    """The config a run was started with."""
    return json.loads((run_dir / CONFIG_FILE).read_text())["config"]


def find_latest(root: Path | str, experiment: str, **settings) -> Path:
    """The most recently started run whose config has these settings."""
    configs = sorted(
        (Path(root) / experiment).glob(f"*/{CONFIG_FILE}"), key=lambda path: path.stat().st_mtime
    )
    for path in reversed(configs):
        config = read_config(path.parent)
        if all(config.get(key) == value for key, value in settings.items()):
            return path.parent
    raise FileNotFoundError(f"no {experiment} run with {settings} under {Path(root) / experiment}")
