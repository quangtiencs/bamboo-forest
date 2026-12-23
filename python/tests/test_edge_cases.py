"""Degenerate inputs fail cleanly (ValueError / TypeError) or work: never a panic."""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import bamboo

_RNG = np.random.default_rng(0)
_N = 50

CASES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "one_row": (_RNG.normal(size=(1, 3)), np.array([1.0])),
    "two_rows": (_RNG.normal(size=(2, 3)), np.array([1.0, 2.0])),
    "constant_y": (_RNG.normal(size=(_N, 3)), np.ones(_N)),
    "constant_x": (np.ones((_N, 3)), _RNG.uniform(1, 2, _N)),
    "all_nan_column": (
        np.column_stack([np.full(_N, np.nan), _RNG.normal(size=_N)]),
        _RNG.uniform(1, 2, _N),
    ),
    "all_nan": (np.full((_N, 2), np.nan), _RNG.uniform(1, 2, _N)),
    "infinite": (np.array([[np.inf, 1.0]] * _N), _RNG.uniform(1, 2, _N)),
    "huge_values": (_RNG.normal(size=(_N, 2)) * 1e300, _RNG.uniform(1, 2, _N)),
    "no_columns": (np.empty((_N, 0)), _RNG.uniform(1, 2, _N)),
    "huge_codes": (_RNG.integers(0, 10**6, size=(_N, 1)), _RNG.uniform(1, 2, _N)),
}

ESTIMATORS: dict[str, Callable[[], Any]] = {
    "rf_regressor": lambda: bamboo.RandomForestRegressor(n_estimators=5),
    "rf_classifier": lambda: bamboo.RandomForestClassifier(n_estimators=5),
    "boost_regressor": lambda: bamboo.BoostRegressor(n_estimators=10),
    "boost_classifier": lambda: bamboo.BoostClassifier(n_estimators=10),
    "boost_leafwise": lambda: bamboo.BoostRegressor(n_estimators=10, growth="leafwise"),
    "probreg_normal": lambda: bamboo.ProbabilisticRegressor(n_estimators=10),
    "probreg_gamma": lambda: bamboo.ProbabilisticRegressor("gamma", n_estimators=10),
    "isolation": lambda: bamboo.IsolationForest(n_estimators=5),
    "embedding": lambda: bamboo.RandomTreesEmbedding(n_estimators=5),
    "density_tree": lambda: bamboo.DensityForest(n_estimators=1, sample_fraction=1.0),
    "density_forest": lambda: bamboo.DensityForest(n_estimators=5),
    "target_encoder": lambda: bamboo.OrderedTargetEncoder(),
    "frequency_encoder": lambda: bamboo.FrequencyEncoder(),
}
_UNSUPERVISED = {"isolation", "embedding", "density_tree", "density_forest", "frequency_encoder"}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", ESTIMATORS)
def test_degenerate_input_never_panics(name: str, case: str) -> None:
    x, y = CASES[case]
    if "classifier" in name:
        y = (y > np.median(y)).astype(int)
    est = ESTIMATORS[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if name in _UNSUPERVISED:
                est.fit(x)
            else:
                est.fit(x, y)
        except (ValueError, TypeError):
            return
        for method in ("predict", "transform", "score_samples"):
            if hasattr(est, method):
                with contextlib.suppress(ValueError, TypeError):
                    getattr(est, method)(x)
