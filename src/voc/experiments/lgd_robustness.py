"""Robustness of the main LGD result: each variant changes one setting.

- out_of_time: train on loans resolved before a date, test on later defaults.
- logit_<eps>: fit the logit of LGD. LGD has mass at 0 and 1, where the logit
  is infinite, so it is first moved into [eps, 1 - eps]; eps decides how far
  out those loans end up.

The variants are ordinary LGD runs in subfolders of one run folder. `main` is
rerun with the same seeds, so every difference comes from the setting.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from voc.experiments.lgd import LGDConfig, load_sample, run_lgd

LOGIT_EPS = (0.001, 0.01, 0.05)


def median_default_date(config: LGDConfig) -> int:
    """Default month (yyyymm) that splits the loans in two halves."""
    return int(np.quantile(load_sample(config).default_date, 0.5, method="lower"))


def robustness_variants(config: LGDConfig, *, cutoff: int) -> dict[str, LGDConfig]:
    """Folder name -> config of every variant; `config` is the main design."""
    return {
        "main": config,
        "out_of_time": replace(config, out_of_time=cutoff),
        **{f"logit_{eps:g}": replace(config, logit_eps=eps) for eps in LOGIT_EPS},
    }


def run_lgd_robustness(variants: dict[str, LGDConfig], run_dir: Path) -> list[Path]:
    """Run every variant; returns the files written."""
    written = []
    for name, config in variants.items():
        print(f"variant: {name}")
        (run_dir / name).mkdir()
        written += run_lgd(config, run_dir / name)
    return written
