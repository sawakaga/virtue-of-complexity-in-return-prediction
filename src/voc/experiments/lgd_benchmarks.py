"""The standard LGD models on exactly the loans RFF-ridge is trained and scored on.

Folds and training draws come from the same `make_splits` call as
`voc run lgd`, so a seed means the same loans in both. RFF-ridge takes part
at the largest P with a tuned lambda, which is the fair entry for the
leaderboard: no setting is picked by looking at the test loans.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from voc.benchmarks import (
    OLS,
    BetaRegression,
    FractionalLogit,
    HistoricalMean,
    Model,
    RFFRidge,
    gradient_boosting,
    random_forest,
)
from voc.core.parallel import map_seeds
from voc.experiments.lgd import LGDConfig, load_sample, make_splits, split_data
from voc.lgd_metrics import lgd_metrics

RFF_NAME = "RFF-ridge"


def leaderboard_models(config: LGDConfig, seed: int) -> dict[str, Model]:
    """Fresh, unfitted models. `seed` drives the random ones."""
    return {
        "Historical mean": HistoricalMean(),
        "OLS": OLS(),
        "Fractional logit": FractionalLogit(),
        "Beta regression": BetaRegression(),
        "Random forest": random_forest(seed),
        "Gradient boosting": gradient_boosting(seed),
        RFF_NAME: RFFRidge(
            p=config.max_p,
            lambdas=config.lambdas,
            bandwidth=config.bandwidth,
            seed=seed,
            solver=config.compute.solver_kwargs(),
        ),
    }


def run_lgd_benchmarks(config: LGDConfig, run_dir: Path) -> list[Path]:
    """One row per seed and model in `benchmarks_N*.parquet`; returns the files."""
    written = []
    for n_train in config.train_sizes:
        scores = map_seeds(
            partial(_score_seed, config, n_train), config.seeds, workers=config.compute.workers
        )
        progress = tqdm(scores, desc=f"N={n_train}", unit="seed", total=config.n_seeds)
        frame = pd.concat(progress, ignore_index=True)
        frame.insert(0, "n_train", n_train)
        path = run_dir / f"benchmarks_N{n_train}.parquet"
        frame.to_parquet(path, index=False)
        written.append(path)
    return written


def _score_seed(config: LGDConfig, n_train: int, seed: int) -> pd.DataFrame:
    """Metrics of every model over all test loans of one seed."""
    sample = load_sample(config)
    splits = make_splits(config, sample, n_train=n_train, seed=seed)
    realized = sample.y[splits.test_rows]
    benchmark = sample.y[splits.train].mean(axis=1)[splits.test_split]

    forecasts: dict[str, list[np.ndarray]] = {}
    for x_train, y_train, x_test in split_data(sample, splits):
        for name, model in leaderboard_models(config, seed).items():
            forecasts.setdefault(name, []).append(model.fit(x_train, y_train).predict(x_test))

    rows = []
    for name, parts in forecasts.items():
        cube = np.concatenate(parts)[:, None, None]
        metrics = lgd_metrics(cube, realized, benchmark)
        rows.append({"seed": seed, "model": name, **{k: v.item() for k, v in metrics.items()}})
    return pd.DataFrame(rows)
