"""bamboo_forest.ray on a local Ray instance (skipped without ray[data])."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from bamboo_forest import BoostClassifier, BoostRegressor, RandomForestRegressor

ray = pytest.importorskip("ray")
pytest.importorskip("ray.data")
pd = pytest.importorskip("pandas")

from bamboo_forest import ray as bf_ray  # noqa: E402


@pytest.fixture(scope="module")
def ray_local() -> Any:
    ray.init(num_cpus=4, include_dashboard=False, log_to_driver=False, configure_logging=False)
    ctx = ray.data.DataContext.get_current()
    ctx.execution_options.preserve_order = True
    ctx.enable_progress_bars = False
    yield ray
    ray.shutdown()


def _frame(n: int = 1200, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X[rng.random(n) < 0.05, 1] = np.nan
    code = rng.integers(0, 5, size=n)
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "code": code})
    df["y"] = X[:, 0] - np.nan_to_num(X[:, 1]) + (code == 3) + 0.2 * rng.normal(size=n)
    df["label"] = np.where(df["y"] > 0.5, "high", "low")
    df["w"] = rng.uniform(0.5, 2.0, size=n)
    return df


def test_boosting_matches_standalone_and_transform(ray_local):
    pdf = _frame()
    ds = ray.data.from_pandas(pdf).repartition(5)
    features = ["a", "b", "c", "code"]
    kw: dict[str, Any] = {"n_estimators": 30, "subsample": 1.0, "categorical_features": ["code"]}
    model: Any = bf_ray.fit(
        BoostRegressor(**kw),
        ds,
        label_col="y",
        features_col=features,
        weight_col="w",
        num_workers=3,
        cpus_per_worker=1,
    )
    ref = BoostRegressor(**kw).fit(pdf[features], pdf["y"], sample_weight=pdf["w"])
    np.testing.assert_allclose(model.predict(pdf[features]), ref.predict(pdf[features]), atol=1e-7)
    assert model.n_jobs == -1
    out = bf_ray.transform(model, ds).to_pandas()
    np.testing.assert_allclose(out["prediction"], model.predict(out[features]), atol=1e-12)


def test_string_labels_probabilities_and_early_stopping(ray_local):
    pdf = _frame(seed=1)
    train, valid = pdf.iloc[:900], pdf.iloc[900:]
    features = ["a", "b", "c"]
    kw: dict[str, Any] = {"n_estimators": 300, "subsample": 1.0, "early_stopping_rounds": 5}
    model: Any = bf_ray.fit(
        BoostClassifier(**kw),
        ray.data.from_pandas(train[[*features, "label"]]).repartition(4),
        features_col=features,
        eval_ds=ray.data.from_pandas(valid[[*features, "label"]]),
        num_workers=2,
        cpus_per_worker=1,
    )
    ref = BoostClassifier(**kw).fit(
        train[features], train["label"], eval_set=(valid[features], valid["label"])
    )
    assert model.classes_.tolist() == ["high", "low"]
    assert model.best_iteration_ == ref.best_iteration_
    proba = bf_ray.transform(
        model, ray.data.from_pandas(valid[features]), output_col="p", method="predict_proba"
    ).to_pandas()
    np.testing.assert_allclose(np.stack(proba["p"].to_numpy()), ref.predict_proba(valid[features]))


def test_sampled_fits_do_not_depend_on_the_number_of_workers(ray_local):
    pdf = _frame(900, seed=2)
    ds = ray.data.from_pandas(pdf).repartition(6).materialize()
    features = ["a", "b", "c"]
    kw: dict[str, Any] = {"n_estimators": 6, "oob_score": True, "min_samples_leaf": 10}
    fits: list[Any] = [
        bf_ray.fit(
            RandomForestRegressor(**kw),
            ds,
            label_col="y",
            features_col=features,
            num_workers=k,
            cpus_per_worker=1,
        )
        for k in (1, 3)
    ]
    # One block for three tasks: the Dataset is split, the model is the same.
    one_block: Any = bf_ray.fit(
        RandomForestRegressor(**kw),
        ray.data.from_pandas(pdf).repartition(1),
        label_col="y",
        features_col=features,
        num_workers=3,
        cpus_per_worker=1,
    )
    np.testing.assert_allclose(
        one_block.predict(pdf[features]), fits[0].predict(pdf[features]), atol=1e-9
    )
    a: Any = fits[0]
    b: Any = fits[1]
    np.testing.assert_allclose(a.predict(pdf[features]), b.predict(pdf[features]), atol=1e-9)
    assert a.oob_score_ == pytest.approx(b.oob_score_, abs=1e-12)


def test_errors(ray_local):
    pdf = _frame(300, seed=3)
    ds = ray.data.from_pandas(pdf)
    with pytest.raises(NotImplementedError, match="boosting_type"):
        bf_ray.fit(
            BoostRegressor(boosting_type="ordered"),
            ds,
            label_col="y",
            features_col=["a"],
            num_workers=1,
            cpus_per_worker=1,
        )
    with pytest.raises(TypeError, match="integer codes"):
        bf_ray.fit(BoostRegressor(), ds, label_col="y", features_col=["a", "label"])
    with pytest.raises(ValueError, match="memory_limit"):
        bf_ray.fit(
            RandomForestRegressor(n_estimators=4),
            ds,
            label_col="y",
            features_col=["a", "b"],
            num_workers=2,
            cpus_per_worker=1,
            memory_limit="1k",
        )
    with pytest.raises(RuntimeError, match="could not reserve"):
        bf_ray.fit(
            BoostRegressor(),
            ds,
            label_col="y",
            features_col=["a"],
            num_workers=8,
            cpus_per_worker=1,
            timeout=3,
        )
