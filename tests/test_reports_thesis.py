"""`voc report`: every exhibit under its thesis name, with its provenance."""

import json
import shutil

import pytest

from tests.lgd_sample import write_synthetic_cache
from voc.cli import main
from voc.reports.thesis import SECTIONS, write_thesis_report


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """The smallest set of runs that feeds every section."""
    data_dir = str(write_synthetic_cache(tmp_path_factory.mktemp("freddie"), n=300))
    root = tmp_path_factory.mktemp("artifacts")
    seeds = ["--seeds", "1", "--out-dir", str(root)]
    kmz = ["run", "kmz", "--windows", "12", "--max-p", "24", *seeds]
    lgd = ["--train-sizes", "60", "--max-p", "24", "--data-dir", data_dir, *seeds]
    main([*kmz, "--run-name", "plain"])
    main([*kmz, "--run-name", "intercept", "--intercept"])
    main(["run", "lgd", *lgd, "--run-name", "main"])
    main(["run", "lgd", *lgd, "--run-name", "plain", "--no-intercept"])
    main(["run", "lgd-robustness", *lgd, "--run-name", "all"])
    main(["run", "lgd-benchmarks", *lgd, "--run-name", "all"])
    return root, data_dir


@pytest.fixture(scope="module")
def report(artifacts):
    root, data_dir = artifacts
    written, missing = write_thesis_report(root, data_dir=data_dir)
    assert missing == {}
    return root / "report", written


def test_every_section_puts_its_exhibits_in_the_folder(report):
    folder, written = report
    names = {path.name for path in folder.iterdir()}

    assert {path.name for path in written} <= names
    for number in {section.number for section in SECTIONS} | {"4-2"}:
        assert any(name.startswith(f"fig_{number}_") for name in names)
    assert {
        "fig_2-3_kmz_r2_T12.pdf",
        "fig_2-4_kmz_intercept_r2_T12.pdf",
        "fig_4-2_lgd_distribution.pdf",
        "fig_4-3_lgd_r2_N60.pdf",
        "fig_4-3_lgd_intercept_r2_N60.pdf",
        "fig_4-4_lgd_out_of_time_r2_clipped_N60.pdf",
        "fig_4-5_lgd_benchmarks_r2_clipped_N60.pdf",
        "tab_4-5_lgd_leaderboard.tex",
    } <= names


def test_every_exhibit_has_its_config_and_commit(report):
    _, written = report

    for path in written:
        record = json.loads(path.with_suffix(".json").read_text())
        assert "drawn_at_commit" in record
        for run in record.get("runs", {}).values():
            assert run["config"]["n_seeds"] == 1
            assert "git_commit" in run


def test_runs_record_how_long_they_took(artifacts):
    record = json.loads((artifacts[0] / "lgd" / "main" / "finished.json").read_text())

    assert record["seconds"] > 0
    assert record["device"] in {"cpu", "mps", "cuda"}


def test_unfinished_and_absent_runs_are_reported_not_drawn(artifacts, tmp_path):
    root, _ = artifacts
    shutil.copytree(root / "kmz" / "plain", tmp_path / "kmz" / "plain")
    (tmp_path / "kmz" / "plain" / "finished.json").unlink()

    written, missing = write_thesis_report(tmp_path, data_dir=tmp_path)

    assert written == []
    assert "KMZ replication" in missing
    assert len(missing) == len(SECTIONS) + 1
