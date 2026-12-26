"""Degenerate inputs fail cleanly (ValueError / TypeError) or work: never a panic."""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import bamboo_forest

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
    "rf_regressor": lambda: bamboo_forest.RandomForestRegressor(n_estimators=5),
    "rf_classifier": lambda: bamboo_forest.RandomForestClassifier(n_estimators=5),
    "boost_regressor": lambda: bamboo_forest.BoostRegressor(n_estimators=10),
    "boost_classifier": lambda: bamboo_forest.BoostClassifier(n_estimators=10),
    "boost_leafwise": lambda: bamboo_forest.BoostRegressor(n_estimators=10, growth="leafwise"),
    "probreg_normal": lambda: bamboo_forest.ProbabilisticRegressor(n_estimators=10),
    "probreg_gamma": lambda: bamboo_forest.ProbabilisticRegressor("gamma", n_estimators=10),
    "isolation": lambda: bamboo_forest.IsolationForest(n_estimators=5),
    "embedding": lambda: bamboo_forest.RandomTreesEmbedding(n_estimators=5),
    "spectral": lambda: bamboo_forest.ForestSpectralEmbedding(
        bamboo_forest.RandomTreesEmbedding(n_estimators=5)
    ),
    "spectral_supervised": lambda: bamboo_forest.ForestSpectralEmbedding(
        bamboo_forest.RandomForestRegressor(n_estimators=5)
    ),
    "density_tree": lambda: bamboo_forest.DensityForest(n_estimators=1, sample_fraction=1.0),
    "density_forest": lambda: bamboo_forest.DensityForest(n_estimators=5),
    "arf": lambda: bamboo_forest.AdversarialRandomForest(n_estimators=5, min_samples_leaf=2),
    "survival": lambda: bamboo_forest.SurvivalForest(n_estimators=5, min_samples_leaf=2),
    "target_encoder": lambda: bamboo_forest.OrderedTargetEncoder(),
    "frequency_encoder": lambda: bamboo_forest.FrequencyEncoder(),
}
_UNSUPERVISED = {
    "isolation",
    "embedding",
    "spectral",
    "density_tree",
    "density_forest",
    "arf",
    "frequency_encoder",
}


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


@pytest.mark.parametrize("case", CASES)
def test_degenerate_causal_input_never_panics(case: str) -> None:
    x, y = CASES[case]
    for treatment in (np.arange(len(y)) % 2, np.zeros(len(y)), y):
        est = bamboo_forest.CausalForest(n_estimators=4, min_samples_leaf=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                est.fit(x, y, treatment)
            except (ValueError, TypeError):
                continue
            with contextlib.suppress(ValueError, TypeError):
                est.predict(x, return_std=True)
            with contextlib.suppress(ValueError, TypeError):
                est.average_treatment_effect()


@pytest.mark.parametrize("kind", ["forest", "boost", "probreg", "isolation"])
@pytest.mark.parametrize("weights", [np.ones(7), -np.ones(_N), np.full(_N, np.nan), np.zeros(_N)])
def test_core_rejects_bad_sample_weights(kind: str, weights: np.ndarray) -> None:
    # The bindings check weights too; the core must not panic without them (wasm aborts).
    from bamboo_forest import _core
    from bamboo_forest._data import infer_schema, to_core_columns

    x = _RNG.normal(size=(_N, 3))
    columns = to_core_columns(x, infer_schema(x))
    y = None if kind == "isolation" else _RNG.uniform(1, 2, _N)
    with pytest.raises(ValueError, match="sample_weight"):
        _core.CoreModel.fit(kind, columns, "{}", y=y, sample_weight=weights)


def test_eval_set_weights_are_checked() -> None:
    x, y = _RNG.normal(size=(_N, 3)), _RNG.uniform(1, 2, _N)
    model = bamboo_forest.BoostRegressor(n_estimators=3)
    for wv in (np.ones(7), -np.ones(10)):
        with pytest.raises(ValueError, match="sample_weight"):
            model.fit(x, y, eval_set=(x[:10], y[:10], wv))
    # The core checks them as well, for callers that skip the Python layer.
    from bamboo_forest import _core
    from bamboo_forest._data import infer_schema, to_core_columns

    columns = to_core_columns(x, infer_schema(x))
    with pytest.raises(ValueError, match="eval sample_weight"):
        _core.CoreModel.fit(
            "boost",
            columns,
            "{}",
            y=y,
            eval_columns=columns,
            eval_y=y,
            eval_sample_weight=np.ones(7),
        )
