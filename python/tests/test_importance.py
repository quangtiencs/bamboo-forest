"""bamboo_forest.importance: MDI, permutation importance and SHAP explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, mean_squared_error, r2_score, roc_auc_score

import bamboo_forest
from bamboo_forest import importance


@pytest.fixture
def regression() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.random((500, 4))
    y = 4.0 * x[:, 0] + 1.0 * x[:, 1] + 0.05 * rng.normal(size=500)
    return x, y


@pytest.fixture
def frame() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame(
        {
            "lat": rng.random(n),
            "lng": rng.random(n),
            "color": rng.choice(["red", "green", "blue"], n),
            "noise": rng.random(n),
        }
    )
    signal = df["lat"] + df["lng"] + (df["color"] == "red") * 1.5
    labels = np.where(signal > 1.6, "yes", "no")
    return df, labels


def test_permutation_ranks_columns_and_baseline_is_the_score(regression):
    x, y = regression
    model = bamboo_forest.RandomForestRegressor(n_estimators=30).fit(x, y)
    result = importance.permutation(model, x, y, n_repeats=4)
    assert result.method == "permutation"
    assert result.feature_names.tolist() == ["f0", "f1", "f2", "f3"]
    assert result.importances.shape == (4, 4)
    assert result.order().tolist()[:2] == [0, 1]
    assert result.importances_mean[0] > 1.0
    assert abs(result.importances_mean[3]) < 0.01
    np.testing.assert_allclose(result.importances_mean, result.importances.mean(axis=1))
    meta = result.metadata
    assert meta["scoring"] == "r2"
    assert meta["higher_is_better"] is True
    assert meta["baseline_score"] == pytest.approx(model.score(x, y), abs=1e-12)
    assert meta["n_repeats"] == 4
    assert "decrease in r2" in meta["label"]


def test_permutation_is_deterministic_and_independent_of_n_jobs(regression):
    x, y = regression
    model = bamboo_forest.BoostRegressor(n_estimators=30).fit(x, y)
    a = importance.permutation(model, x, y, random_state=3)
    model.set_params(n_jobs=1)
    b = importance.permutation(model, x, y, random_state=3)
    np.testing.assert_array_equal(a.importances, b.importances)
    c = importance.permutation(model, x, y, random_state=4)
    assert not np.array_equal(a.importances, c.importances)


def test_lower_is_better_scores_are_signed_as_increases(regression):
    x, y = regression
    model = bamboo_forest.BoostRegressor(n_estimators=30).fit(x, y)
    result = importance.permutation(model, x, y, scoring="rmse")
    baseline = np.sqrt(mean_squared_error(y, model.predict(x)))
    assert result.metadata["baseline_score"] == pytest.approx(baseline, rel=1e-12)
    assert result.metadata["higher_is_better"] is False
    assert result.importances_mean[0] > 0.5
    assert "increase in rmse" in result.metadata["label"]


def test_classifier_labels_scorings_and_groups(frame):
    df, labels = frame
    model = bamboo_forest.BoostClassifier(n_estimators=40).fit(df, labels)
    acc = importance.permutation(model, df, labels)
    assert acc.metadata["scoring"] == "accuracy"
    assert acc.metadata["baseline_score"] == pytest.approx(model.score(df, labels))
    assert acc.feature_names.tolist() == ["lat", "lng", "color", "noise"]
    proba = model.predict_proba(df)
    ll = importance.permutation(model, df, labels, scoring="log_loss")
    assert ll.metadata["baseline_score"] == pytest.approx(log_loss(labels, proba), rel=1e-9)
    auc = importance.permutation(model, df, labels, scoring="auc")
    expected = roc_auc_score(labels == "yes", proba[:, 1])
    assert auc.metadata["baseline_score"] == pytest.approx(expected, rel=1e-12)
    grouped = importance.permutation(
        model, df, labels, columns={"position": ["lat", "lng"], "color": "color"}
    )
    assert grouped.feature_names.tolist() == ["position", "color"]
    assert grouped.importances_mean[0] > acc.importances_mean[:2].max()
    some = importance.permutation(model, df, labels, columns=["noise", "lat"])
    assert some.feature_names.tolist() == ["noise", "lat"]
    with pytest.raises(ValueError, match="unknown input column 'height'"):
        importance.permutation(model, df, labels, columns=["height"])
    with pytest.raises(ValueError, match="unseen during fit"):
        importance.permutation(model, df, np.where(labels == "yes", "maybe", labels))
    with pytest.raises(ValueError, match="not a classification metric"):
        importance.permutation(model, df, labels, scoring="r2")


def test_multiclass_forest_and_auc_restriction():
    rng = np.random.default_rng(2)
    x = rng.random((300, 3))
    y = (x[:, 0] * 3).astype(int)
    model = bamboo_forest.RandomForestClassifier(n_estimators=20).fit(x, y)
    ll = importance.permutation(model, x, y, scoring="log_loss")
    expected = log_loss(y, model.predict_proba(x), labels=[0, 1, 2])
    assert ll.metadata["baseline_score"] == pytest.approx(expected, rel=1e-9)
    assert ll.order()[0] == 0
    with pytest.raises(ValueError, match="binary"):
        importance.permutation(model, x, y, scoring="auc")


def test_multi_output_regression_averages_outputs(regression):
    x, y = regression
    y2 = np.column_stack([y, x[:, 2] * 3])
    model = bamboo_forest.RandomForestRegressor(n_estimators=20).fit(x, y2)
    result = importance.permutation(model, x, y2)
    assert result.metadata["baseline_score"] == pytest.approx(
        r2_score(y2, model.predict(x)), rel=1e-12
    )
    assert set(result.order()[:3].tolist()) == {0, 1, 2}


def test_ranker_needs_groups():
    rng = np.random.default_rng(3)
    x = rng.random((400, 3))
    group = np.repeat(np.arange(40), 10)
    rel = np.clip((x[:, 0] * 4).astype(int), 0, 3).astype(float)
    model = bamboo_forest.BoostRanker(n_estimators=30).fit(x, rel, group)
    result = importance.permutation(model, x, rel, group=group)
    assert result.metadata["scoring"] == "ndcg@10"
    assert result.metadata["baseline_score"] == pytest.approx(model.score(x, rel, group))
    assert result.order()[0] == 0
    with pytest.raises(ValueError, match="query group"):
        importance.permutation(model, x, rel)


def test_probabilistic_regression_scores(regression):
    x, y = regression
    model = bamboo_forest.ProbabilisticRegressor(n_estimators=60).fit(x, y)
    ll = importance.permutation(model, x, y)
    assert ll.metadata["scoring"] == "log_likelihood"
    assert ll.metadata["baseline_score"] == pytest.approx(model.score(x, y), rel=1e-9)
    crps = importance.permutation(model, x, y, scoring="crps")
    assert crps.metadata["baseline_score"] == pytest.approx(model.crps(x, y).mean(), rel=1e-9)
    assert crps.order()[0] == 0
    assert ll.order()[0] == 0


def test_text_and_vector_columns_move_as_a_whole():
    rng = np.random.default_rng(4)
    n = 200
    words = np.array(["cheap pills", "team meeting", "cheap watches", "meeting notes"] * 50)
    emb = rng.random((n, 3))
    data = {"title": words.astype(object), "emb": emb, "x": rng.random(n)}
    y = np.array([1, 0, 1, 0] * 50)
    model = bamboo_forest.RandomForestClassifier(n_estimators=10, text_features=["title"])
    model.fit(data, y)
    result = importance.permutation(model, data, y)
    assert result.feature_names.tolist() == ["title", "emb", "x"]
    assert result.importances_mean[0] > 0.3
    assert len(model.feature_names_) > 3


def test_sample_weight_changes_the_score(regression):
    x, y = regression
    model = bamboo_forest.RandomForestRegressor(n_estimators=10).fit(x, y)
    w = np.where(x[:, 0] > 0.5, 5.0, 0.1)
    plain = importance.permutation(model, x, y, n_repeats=1)
    weighted = importance.permutation(model, x, y, n_repeats=1, sample_weight=w)
    expected = r2_score(y, model.predict(x), sample_weight=w)
    assert weighted.metadata["baseline_score"] == pytest.approx(expected, rel=1e-9)
    assert weighted.metadata["baseline_score"] != plain.metadata["baseline_score"]


def test_input_checks(regression):
    x, y = regression
    model = bamboo_forest.RandomForestRegressor(n_estimators=5).fit(x, y)
    with pytest.raises(ValueError, match="n_repeats"):
        importance.permutation(model, x, y, n_repeats=0)
    with pytest.raises(ValueError, match="one row per sample"):
        importance.permutation(model, x, y[:10])
    with pytest.raises(TypeError, match="Bamboo Forest estimator"):
        importance.permutation(object(), x, y)
    with pytest.raises(bamboo_forest.NotFittedError):
        importance.mdi(bamboo_forest.RandomForestRegressor())
    iso = bamboo_forest.IsolationForest(n_estimators=5).fit(x)
    with pytest.raises(ValueError, match="supervised"):
        importance.permutation(iso, x, y)
    with pytest.raises(ValueError, match="supervised"):
        importance.mdi(iso)


@pytest.mark.parametrize("cls", [bamboo_forest.RandomForestRegressor, bamboo_forest.BoostRegressor])
def test_mdi_matches_feature_importances(regression, cls):
    x, y = regression
    model = cls(n_estimators=25).fit(x, y)
    result = importance.mdi(model)
    np.testing.assert_allclose(result.importances_mean, model.feature_importances_, atol=1e-12)
    assert result.importances.shape == (4, 25)
    np.testing.assert_allclose(result.importances.mean(axis=1), result.importances_mean)
    assert result.metadata["n_trees"] == 25
    assert result.feature_names.tolist() == model.feature_names_.tolist()


def test_mdi_credits_categorical_combinations_to_their_features(frame):
    df, labels = frame
    df = df.assign(shape=np.random.default_rng(5).choice(["round", "square"], len(df)))
    model = bamboo_forest.BoostClassifier(n_estimators=30, cat_combinations=2).fit(df, labels)
    result = importance.mdi(model)
    np.testing.assert_allclose(result.importances_mean, model.feature_importances_, atol=1e-12)
    assert result.feature_names.tolist() == ["lat", "lng", "color", "noise", "shape"]


def test_shap_explanation(frame):
    df, labels = frame
    model = bamboo_forest.BoostClassifier(n_estimators=30).fit(df, labels)
    rows = df.iloc[:50]
    ex = importance.shap(model, rows)
    raw = model.shap_values(rows)
    np.testing.assert_array_equal(ex.values, raw[:, :-1])
    np.testing.assert_array_equal(ex.base_values, raw[:, -1])
    np.testing.assert_allclose(
        ex.base_values + ex.values.sum(axis=1), model.decision_function(rows), atol=1e-9
    )
    assert ex.data.shape == (50, 4)
    np.testing.assert_array_equal(ex.data[:, 0], rows["lat"].to_numpy())
    assert ex.metadata["categories"]["color"] == sorted(["red", "green", "blue"])
    assert ex.metadata["output_label"] == "log-odds"
    assert ex.output_names is None
    assert ex.n_outputs == 1
    imp = ex.importance()
    np.testing.assert_allclose(imp.importances_mean, np.abs(ex.values).mean(axis=0))
    assert imp.importances.shape == (4, 50)
    inter = importance.shap(model, rows, interactions=True)
    assert inter.interactions is not None
    assert inter.interactions.shape == (50, 4, 4)
    np.testing.assert_allclose(inter.interactions.sum(axis=2), ex.values, atol=1e-9)
    interv = importance.shap(model, rows, background=df.iloc[100:150])
    assert interv.metadata["algorithm"] == "interventional"
    assert interv.metadata["n_background"] == 50
    with pytest.raises(ValueError, match="path-dependent"):
        importance.shap(model, rows, background=df, interactions=True)


def test_shap_outputs_of_multiclass_and_probreg(regression):
    x, y = regression
    labels = np.array(["a", "b", "c"])[(x[:, 0] * 3).astype(int)]
    clf = bamboo_forest.RandomForestClassifier(n_estimators=10).fit(x, labels)
    ex = importance.shap(clf, x[:20])
    assert ex.n_outputs == 3
    assert ex.output_names is not None
    assert ex.output_names.tolist() == ["a", "b", "c"]
    values, base = ex.select("b")
    np.testing.assert_allclose(
        base + values.sum(axis=1), clf.predict_proba(x[:20])[:, 1], atol=1e-12
    )
    np.testing.assert_array_equal(ex.select(1)[0], values)
    with pytest.raises(ValueError, match="choose one with output="):
        ex.select()
    with pytest.raises(ValueError, match="unknown output"):
        ex.select("z")
    total = ex.importance()
    np.testing.assert_allclose(total.importances_mean, np.abs(ex.values).sum(axis=2).mean(axis=0))
    assert "summed over outputs" in total.metadata["label"]
    reg = bamboo_forest.ProbabilisticRegressor(n_estimators=20).fit(x, y)
    pex = importance.shap(reg, x[:10])
    assert pex.output_names is not None
    assert pex.output_names.tolist() == reg.param_names_
    assert pex.metadata["output_label"] == "raw distribution parameter"


def test_shap_data_includes_derived_text_features():
    words = np.array(["cheap pills", "team meeting", "cheap watches", "meeting notes"] * 10)
    data = {"title": words.astype(object)}
    y = np.array([1, 0, 1, 0] * 10)
    model = bamboo_forest.RandomForestClassifier(n_estimators=5, text_features=["title"])
    model.fit(data, y)
    ex = importance.shap(model, data)
    names = ex.feature_names.tolist()
    assert names == model.feature_names_.tolist()
    assert ex.data[0, names.index("title:cheap")] == 1.0
    assert ex.data[1, names.index("title:cheap")] == 0.0


def test_results_repr_frame_and_loaded_models(regression, tmp_path):
    x, y = regression
    model = bamboo_forest.RandomForestRegressor(n_estimators=10).fit(x, y)
    result = importance.permutation(model, x, y)
    text = repr(result)
    assert text.splitlines()[1].strip().startswith("f0")
    frame_ = result.to_frame()
    assert frame_["feature"].tolist()[0] == "f0"
    assert len(result) == 4
    model.save(tmp_path / "m.bamboo_forest")
    loaded: Any = bamboo_forest.load(tmp_path / "m.bamboo_forest")
    again = importance.permutation(loaded, x, y)
    np.testing.assert_array_equal(again.importances, result.importances)
    np.testing.assert_array_equal(
        importance.mdi(loaded).importances, importance.mdi(model).importances
    )
