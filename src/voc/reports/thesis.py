"""All thesis figures and tables from the latest finished runs, in one folder.

Each section names the runs it needs and the report that draws them. Every
PDF and .tex file a report writes is copied to artifacts/report/ as
fig_<section>_<topic>_<name>.pdf or tab_<section>_<topic>_<name>.tex, next to
a JSON with the config and commit behind it. No complexity model is refitted.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from voc.lgd_data import read_defaults
from voc.reports.intercept import write_intercept_report
from voc.reports.kmz import write_kmz_report
from voc.reports.lgd import write_lgd_intercept_report, write_lgd_report
from voc.reports.lgd_benchmarks import write_lgd_benchmark_report
from voc.reports.lgd_eda import write_lgd_eda
from voc.reports.lgd_robustness import write_lgd_robustness_report
from voc.runs import CONFIG_FILE, find_latest, git_commit

REPORT_FOLDER = "report"
PREFIXES = {".pdf": "fig", ".tex": "tab"}

# Report function: takes the runs in the order they are named, returns its files.
Draw = Callable[..., list[Path]]


@dataclass(frozen=True, slots=True)
class Section:
    """One group of exhibits. Change `number` here when the thesis is renumbered."""

    number: str
    title: str
    topic: str
    runs: tuple[tuple[str, dict], ...]  # (experiment, required settings)
    draw: Draw


SECTIONS = (
    Section("2-3", "KMZ replication", "kmz", (("kmz", {"intercept": False}),), write_kmz_report),
    Section(
        "2-4",
        "KMZ with an intercept",
        "kmz",
        (("kmz", {"intercept": False}), ("kmz", {"intercept": True})),
        lambda plain, main: write_intercept_report(plain, main, main / "vs_no_intercept"),
    ),
    Section(
        "4-3", "LGD complexity curves", "lgd", (("lgd", {"intercept": True}),), write_lgd_report
    ),
    Section(
        "4-3",
        "LGD without an intercept",
        "lgd",
        (("lgd", {"intercept": False}), ("lgd", {"intercept": True})),
        lambda plain, main: write_lgd_intercept_report(plain, main, plain / "vs_intercept"),
    ),
    Section("4-4", "LGD robustness", "lgd", (("lgd-robustness", {}),), write_lgd_robustness_report),
    Section(
        "4-5",
        "LGD benchmarks",
        "lgd",
        (("lgd-benchmarks", {}), ("lgd", {"intercept": True})),
        write_lgd_benchmark_report,
    ),
)
EDA_NUMBER, EDA_TITLE = "4-2", "LGD data"


def write_thesis_report(
    root: Path, *, data_dir: Path | str | None = None
) -> tuple[list[Path], dict[str, str]]:
    """Fill artifacts/report/. Returns the files and, per missing section, the reason."""
    out_dir = root / REPORT_FOLDER
    # Start empty: a leftover from an older run would look current.
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    written: list[Path] = []
    missing: dict[str, str] = {}
    try:
        files = write_lgd_eda(read_defaults(data_dir), root / "lgd-eda")
        written += _export(files, out_dir, EDA_NUMBER, "lgd", {"source": "voc data lgd"})
    except FileNotFoundError as error:
        missing[EDA_TITLE] = str(error)
    for section in SECTIONS:
        try:
            runs = [find_latest(root, name, **settings) for name, settings in section.runs]
            files = section.draw(*runs)
        except (FileNotFoundError, ValueError) as error:  # no run, or runs that do not match
            missing[section.title] = str(error)
            continue
        source = {
            "runs": {
                str(run.relative_to(root)): json.loads((run / CONFIG_FILE).read_text())
                for run in runs
            }
        }
        written += _export(files, out_dir, section.number, section.topic, source)
    return written, missing


def _export(files: list[Path], out_dir: Path, number: str, topic: str, source: dict) -> list[Path]:
    """Copy PDFs and .tex files under their thesis names, each with a JSON."""
    record = json.dumps({"drawn_at_commit": git_commit(), **source}, indent=2) + "\n"
    written = []
    for path in files:
        if path.suffix not in PREFIXES:
            continue
        name = path.stem.removeprefix(f"{topic}_")
        target = out_dir / f"{PREFIXES[path.suffix]}_{number}_{topic}_{name}{path.suffix}"
        if target.exists():
            raise RuntimeError(f"two exhibits are called {target.name}")
        shutil.copyfile(path, target)
        target.with_suffix(".json").write_text(record)
        written.append(target)
    return written
