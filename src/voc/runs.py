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
