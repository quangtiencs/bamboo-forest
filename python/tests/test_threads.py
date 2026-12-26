"""ADR-6 / rule 5: results never depend on the number of threads."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import bamboo_forest

# Large enough for the chunked parallel paths (gradients, NLL, partitions).
N = 40_000


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, 5))
    x[rng.uniform(size=x.shape) < 0.02] = np.nan
    y = np.exp(0.3 * np.nan_to_num(x[:, 0]) + 0.2 * np.nan_to_num(x[:, 1])) * rng.gamma(2.0, 0.5, N)
    censored = rng.uniform(size=N) < 0.2
    return x, y, censored


CASES: list[tuple[str, Any, str]] = [
    (
        "rf",
        lambda j: bamboo_forest.RandomForestRegressor(n_estimators=8, max_depth=10, n_jobs=j),
        "predict",
    ),
    (
        "rf-clf",
        lambda j: bamboo_forest.RandomForestClassifier(n_estimators=8, n_jobs=j),
        "predict_proba",
    ),
    ("boost", lambda j: bamboo_forest.BoostRegressor(n_estimators=30, n_jobs=j), "predict"),
    (
        "boost-depthwise",
        lambda j: bamboo_forest.BoostClassifier(n_estimators=20, growth="depthwise", n_jobs=j),
        "predict_proba",
    ),
    (
        "probreg",
        lambda j: bamboo_forest.ProbabilisticRegressor("gamma", n_estimators=30, n_jobs=j),
        "predict",
    ),
    (
        "isolation",
        lambda j: bamboo_forest.IsolationForest(n_estimators=20, n_jobs=j),
        "score_samples",
    ),
    (
        "embedding",
        lambda j: bamboo_forest.RandomTreesEmbedding(n_estimators=10, n_jobs=j),
        "transform",
    ),
    ("density", lambda j: bamboo_forest.DensityForest(n_estimators=10, n_jobs=j), "score_samples"),
    (
        "arf",
        lambda j: bamboo_forest.AdversarialRandomForest(n_estimators=10, n_jobs=j),
        "score_samples",
    ),
    (
        "survival",
        lambda j: bamboo_forest.SurvivalForest(n_estimators=10, n_jobs=j),
        "predict",
    ),
    (
        "spectral",
        lambda j: bamboo_forest.ForestSpectralEmbedding(
            bamboo_forest.RandomForestRegressor(n_estimators=10, n_jobs=j), n_jobs=j
        ),
        "transform",
    ),
]


@pytest.mark.parametrize(("name", "make", "method"), CASES, ids=[c[0] for c in CASES])
def test_predictions_do_not_depend_on_threads(data, name, make, method):
    x, y, _ = data
    target = (y > np.median(y)).astype(int) if name.endswith("clf") or "depthwise" in name else y
    out = []
    for jobs in (1, 4):
        est = make(jobs)
        if name == "density":  # densities need complete rows
            est.fit(np.nan_to_num(x))
        elif name in ("isolation", "embedding", "arf"):
            est.fit(x)
        else:
            est.fit(x, target)
        probe = np.nan_to_num(x[:2000]) if name == "density" else x[:2000]
        out.append(getattr(est, method)(probe))
    np.testing.assert_array_equal(out[0], out[1])


def test_censored_probreg_and_shap_do_not_depend_on_threads(data):
    x, y, censored = data
    out = []
    for jobs in (1, 4):
        m = bamboo_forest.ProbabilisticRegressor("weibull", n_estimators=20, n_jobs=jobs)
        m.fit(x, y, censored=censored)
        out.append((m.predict(x[:500]), m.shap_values(x[:200])))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_causal_forest_does_not_depend_on_threads(data):
    x, y, censored = data
    treatment = censored.astype(float)
    out = []
    for jobs in (1, 4):
        m = bamboo_forest.CausalForest(n_estimators=10, n_jobs=jobs).fit(x, y, treatment)
        out.append((*m.predict(x[:500], return_std=True), m.oob_prediction_, m.y_hat_))
    for a, b in zip(out[0], out[1], strict=True):
        np.testing.assert_array_equal(a, b)
