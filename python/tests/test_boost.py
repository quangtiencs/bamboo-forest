import pickle
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_friedman1
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from bamboo_forest import BoostClassifier, BoostRanker, BoostRegressor


def test_regression_competitive_with_hgb():
    X, y = make_friedman1(n_samples=3000, noise=1.0, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
    ours = BoostRegressor().fit(Xtr, ytr).score(Xte, yte)
    ref = HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.02, (ours, ref)


def test_binary_classification_competitive():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0, stratify=y)
    ours = BoostClassifier().fit(Xtr, ytr).score(Xte, yte)
    ref = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert ours >= ref - 0.03, (ours, ref)


def test_multiclass_and_decision_function():
    X, y = make_classification(n_samples=900, n_classes=3, n_informative=6, random_state=0)
    clf = BoostClassifier(n_estimators=100).fit(X, y)
    assert clf.predict_proba(X).shape == (900, 3)
    assert clf.decision_function(X).shape == (900, 3)
    assert clf.score(X, y) > 0.9


@pytest.mark.parametrize("growth", ["oblivious", "depthwise", "leafwise"])
def test_early_stopping(growth):
    X, y = make_friedman1(n_samples=1500, noise=1.0, random_state=1)
    Xtr, Xva, ytr, yva = train_test_split(X, y, random_state=1)
    kw: dict[str, Any] = {"max_leaf_nodes": 31} if growth == "leafwise" else {}
    reg = BoostRegressor(
        n_estimators=3000, learning_rate=0.3, early_stopping_rounds=30, growth=growth, **kw
    ).fit(Xtr, ytr, eval_set=(Xva, yva))
    assert reg.best_iteration_ is not None
    assert reg.n_trees_ == reg.best_iteration_ + 1 < 3000
    assert len(reg.evals_result_["validation"]["rmse"]) >= reg.n_trees_


def test_validation_fraction():
    X, y = make_friedman1(n_samples=800, random_state=2)
    reg = BoostRegressor(
        n_estimators=2000, learning_rate=0.3, early_stopping_rounds=20, validation_fraction=0.2
    )
    reg.fit(X, y)
    assert reg.n_trees_ < 2000
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        BoostRegressor(n_estimators=100, early_stopping_rounds=5).fit(X, y)


def test_auto_number_of_trees():
    X, y = make_friedman1(n_samples=1000, noise=3.0, random_state=0)
    # Held-out rows choose the number of trees; the refit keeps no eval history.
    reg = BoostRegressor(early_stopping_rounds=20).fit(X, y)
    assert reg.get_params()["n_estimators"] == "auto"
    assert 1 <= reg.n_trees_ < 1000
    assert reg.best_iteration_ is None
    assert "validation" not in reg.evals_result_
    again = BoostRegressor(early_stopping_rounds=20, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(reg.predict(X), again.predict(X))
    # With validation data: early stopping on it, best iteration kept.
    Xv, yv = make_friedman1(n_samples=300, noise=3.0, random_state=1)
    ev = BoostRegressor(early_stopping_rounds=20).fit(X, y, eval_set=(Xv, yv))
    assert ev.best_iteration_ is not None
    assert ev.n_trees_ == ev.best_iteration_ + 1
    # Classification holds out every class; tiny data grows a fixed 500.
    Xc, yc = make_classification(n_samples=600, weights=[0.9], random_state=0)
    clf = BoostClassifier().fit(Xc, yc)
    assert 1 <= clf.n_trees_ <= 5000
    assert BoostClassifier().fit(Xc[:150], yc[:150]).n_trees_ == 500


@pytest.mark.parametrize(
    "loss", ["absolute_error", "huber", "quantile", "poisson", "gamma", "tweedie"]
)
def test_regression_losses(loss, rng):
    X = rng.uniform(size=(1000, 3))
    mu = np.exp(1 + X[:, 0])
    y = rng.poisson(mu).astype(float) + (0.5 if loss == "gamma" else 0.0)
    reg = BoostRegressor(loss=loss, n_estimators=100).fit(X, y)
    pred = reg.predict(X)
    assert np.all(np.isfinite(pred))
    assert np.corrcoef(pred, mu)[0, 1] > 0.8


def test_quantile_loss_coverage(rng):
    X = rng.uniform(size=(3000, 1))
    y = X[:, 0] + rng.normal(size=3000)
    q90 = BoostRegressor(loss="quantile", alpha=0.9, n_estimators=200).fit(X, y)
    coverage = np.mean(y <= q90.predict(X))
    assert 0.85 < coverage < 0.95


def test_sample_weight_changes_model(rng):
    X = rng.normal(size=(400, 2))
    y = X[:, 0] + rng.normal(scale=0.1, size=400)
    w = np.where(X[:, 0] > 0, 10.0, 0.1)
    a = BoostRegressor(n_estimators=20).fit(X, y).predict(X)
    b = BoostRegressor(n_estimators=20).fit(X, y, sample_weight=w).predict(X)
    assert not np.allclose(a, b)


@pytest.mark.parametrize("growth", ["oblivious", "depthwise", "leafwise"])
def test_results_do_not_depend_on_threads(growth: str) -> None:
    # Large enough to take the parallel histogram and split-search paths.
    rng = np.random.default_rng(3)
    X = rng.normal(size=(6000, 25))
    X[rng.uniform(size=X.shape) < 0.05] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.sin(np.nan_to_num(X[:, 1])) + rng.normal(size=6000)
    preds = [
        BoostRegressor(n_estimators=20, growth=growth, n_jobs=n_jobs).fit(X, y).predict(X)
        for n_jobs in (1, 3, -1)
    ]
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])


def test_target_statistics_help_high_cardinality_categoricals() -> None:
    rng = np.random.default_rng(0)
    n, card = 12000, 2000
    effect = rng.normal(size=card)
    codes = rng.integers(0, card, n)
    x = rng.normal(size=n)
    logit = 1.5 * effect[codes] + x
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    data = {"city": np.array([f"c{c}" for c in codes], dtype=object), "x": x}
    test = {k: v[9000:] for k, v in data.items()}
    train = {k: v[:9000] for k, v in data.items()}
    aucs = {}
    for enc in ("native", "auto"):
        m = BoostClassifier(n_estimators=200, cat_encoding=enc).fit(train, y[:9000])
        p = m.predict_proba(test)[:, 1]
        pos, neg = p[y[9000:] == 1], p[y[9000:] == 0]
        aucs[enc] = float((pos[:, None] > neg[None, :]).mean())
        assert m.feature_importances_.shape == (2,)
        again = BoostClassifier.from_bytes(m.to_bytes())
        assert isinstance(again, BoostClassifier)
        np.testing.assert_array_equal(again.predict_proba(test), m.predict_proba(test))
    assert aucs["auto"] > aucs["native"] + 0.02


def test_cat_encoding_validation() -> None:
    with pytest.raises(ValueError, match="cat_encoding"):
        BoostRegressor(cat_encoding="onehot").fit(np.zeros((10, 1)), np.zeros(10))


def test_minimal_variance_sampling():
    X, y = make_friedman1(n_samples=4000, noise=1.0, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
    a = BoostRegressor(sampling="mvs", subsample=0.2).fit(Xtr, ytr)
    b = BoostRegressor(sampling="mvs", subsample=0.2).fit(Xtr, ytr)
    np.testing.assert_array_equal(a.predict(Xte), b.predict(Xte))
    assert a.score(Xte, yte) > 0.9
    with pytest.raises(ValueError, match="unknown sampling"):
        BoostRegressor(sampling="goss").fit(Xtr, ytr)


def test_multi_output_regression():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(3000, 4))
    y = np.column_stack(
        [3 * x[:, 0] + x[:, 1], np.sin(6 * x[:, 0]) - 2 * x[:, 2], x[:, 3] ** 2]
    ) + rng.normal(scale=0.05, size=(3000, 3))
    xt, yt, xv, yv = x[:2500], y[:2500], x[2500:], y[2500:]
    joint = BoostRegressor(n_estimators=300).fit(xt, yt)
    assert joint.n_outputs_ == 3
    pred = joint.predict(xv)
    assert pred.shape == (500, 3)
    assert joint.score(xv, yv) > 0.97
    # Close to one model per target, with a third of the trees.
    single = np.column_stack(
        [BoostRegressor(n_estimators=300).fit(xt, yt[:, j]).predict(xv) for j in range(3)]
    )
    rmse = lambda p: np.sqrt(np.mean((p - yv) ** 2, axis=0))  # noqa: E731
    assert np.all(rmse(pred) < 1.5 * rmse(single))
    # Early stopping pools the targets; SHAP explains every output.
    es = BoostRegressor(n_estimators=2000, early_stopping_rounds=20)
    es.fit(xt, yt, eval_set=(xv, yv))
    assert es.best_iteration_ is not None
    assert len(es.evals_result_["validation"]["rmse"]) < 2000
    phi = joint.shap_values(xv[:5])
    np.testing.assert_allclose(phi.sum(axis=1), joint.predict(xv[:5]), atol=1e-8)
    # Persistence keeps the shape.
    again = pickle.loads(pickle.dumps(joint))
    np.testing.assert_array_equal(again.predict(xv), pred)
    with pytest.raises(ValueError, match="single output"):
        BoostRegressor(loss="poisson", n_estimators=5).fit(xt, np.abs(yt))
    with pytest.raises(ValueError, match="outputs"):
        BoostRegressor(n_estimators=5).fit(xt, yt, eval_set=(xv, yv[:, 0]))


@pytest.mark.parametrize(("loss", "alpha"), [("absolute_error", 0.5), ("quantile", 0.9)])
def test_leaf_refit_follows_large_scale_targets(loss, alpha):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 3))
    y = 1000 * np.sin(X[:, 0]) + 500 * X[:, 1] + 200 * rng.standard_t(2, size=6000)
    Xt, yt, Xv, yv = X[:4500], y[:4500], X[4500:], y[4500:]

    def pinball(refit):
        m = BoostRegressor(loss=loss, alpha=alpha, leaf_refit=refit, n_estimators=200)
        r = yv - m.fit(Xt, yt).predict(Xv)
        return np.mean(np.maximum(alpha * r, (alpha - 1) * r))

    # Newton steps of absolute-error / quantile losses move by at most the
    # learning rate per iteration; refitted leaves follow the residuals.
    assert pinball(True) < 0.6 * pinball(False)


def test_ordered_boosting():
    X, y = make_friedman1(n_samples=800, noise=1.0, random_state=0)
    plain = BoostRegressor(n_estimators=100).fit(X[:600], y[:600])
    ordered = BoostRegressor(n_estimators=100, boosting_type="ordered").fit(X[:600], y[:600])
    # Different structures, similar accuracy; deterministic.
    assert not np.allclose(plain.predict(X[600:]), ordered.predict(X[600:]))
    assert ordered.score(X[600:], y[600:]) > plain.score(X[600:], y[600:]) - 0.05
    again = BoostRegressor(n_estimators=100, boosting_type="ordered", n_jobs=1).fit(
        X[:600], y[:600]
    )
    np.testing.assert_array_equal(again.predict(X[600:]), ordered.predict(X[600:]))
    Xc, yc = make_classification(n_samples=600, n_classes=3, n_informative=5, random_state=0)
    clf = BoostClassifier(n_estimators=50, boosting_type="ordered", n_permutations=2).fit(Xc, yc)
    assert clf.score(Xc, yc) > 0.9
    restored = pickle.loads(pickle.dumps(clf))
    np.testing.assert_array_equal(restored.predict_proba(Xc), clf.predict_proba(Xc))
    with pytest.raises(ValueError, match="monotone"):
        BoostRegressor(boosting_type="ordered", monotone_constraints=[1] + [0] * 9).fit(X, y)
    with pytest.raises(ValueError, match="uniform sampling"):
        BoostRegressor(boosting_type="ordered", sampling="mvs", subsample=0.5).fit(X, y)
    with pytest.raises(ValueError, match="boosting_type"):
        BoostRegressor(boosting_type="sorted").fit(X, y)


def test_categorical_combinations(tmp_path):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 3000
    a, b = rng.integers(0, 20, n), rng.integers(0, 15, n)
    effect = rng.normal(size=(20, 15))
    y = 2 * effect[a, b] + 0.3 * rng.normal(size=n)
    X = pd.DataFrame({"a": pd.Categorical(a), "b": pd.Categorical(b), "x": rng.normal(size=n)})
    Xt, yt, Xv, yv = X.iloc[:2000], y[:2000], X.iloc[2000:], y[2000:]
    plain = BoostRegressor(n_estimators=200).fit(Xt, yt)
    pairs = BoostRegressor(n_estimators=200, cat_combinations=2).fit(Xt, yt)
    # The pair's target statistics capture the interaction directly.
    assert pairs.score(Xv, yv) > plain.score(Xv, yv) + 0.1
    # Importances and SHAP values share the pair between its two features and
    # still add up to the raw prediction.
    imp = pairs.feature_importances_
    assert imp.shape == (3,)
    assert imp[0] > imp[2]
    assert imp[1] > imp[2]
    phi = pairs.shap_values(Xv.iloc[:50])
    assert phi.shape == (50, 4)
    np.testing.assert_allclose(phi.sum(axis=1), pairs.predict(Xv.iloc[:50]), atol=1e-8)
    inter = pairs.shap_interaction_values(Xv.iloc[:20])
    np.testing.assert_allclose(inter.sum(axis=(1, 2)), pairs.predict(Xv.iloc[:20]), atol=1e-8)
    np.testing.assert_allclose(inter.sum(axis=2), phi[:20], atol=1e-8)
    background = pairs.shap_values(Xv.iloc[:10], background=Xt.iloc[:30])
    np.testing.assert_allclose(background.sum(axis=1), pairs.predict(Xv.iloc[:10]), atol=1e-8)
    restored = pickle.loads(pickle.dumps(pairs))
    np.testing.assert_array_equal(restored.predict(Xv), pairs.predict(Xv))
    coded = np.column_stack([a, b]).astype(np.float64)
    m = BoostRegressor(n_estimators=5, categorical_features=[0, 1], cat_combinations=2)
    with pytest.raises(Exception, match="combinations"):
        m.fit(coded, y).to_onnx()
    with pytest.raises(ValueError, match="cat_combinations"):
        BoostRegressor(cat_combinations=0).fit(Xt, yt)


def test_auto_combinations_join_high_cardinality_features():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(2)
    n = 4000
    a, b, c = rng.integers(0, 40, n), rng.integers(0, 30, n), rng.integers(0, 5, n)
    effect = rng.normal(size=(40, 30))
    y = (effect[a, b] + 0.3 * rng.normal(size=n) > 0).astype(int)
    X = pd.DataFrame({"a": pd.Categorical(a), "b": pd.Categorical(b), "c": pd.Categorical(c)})
    Xt, yt, Xv, yv = X.iloc[:3000], y[:3000], X.iloc[3000:], y[3000:]
    auto = BoostClassifier(n_estimators=150).fit(Xt, yt)
    assert auto.cat_combinations == "auto"
    plain = BoostClassifier(n_estimators=150, cat_combinations=1).fit(Xt, yt)
    # a and b (above 16 categories) are encoded by target statistics, which
    # hide their interaction; their pair brings it back.
    assert auto.score(Xv, yv) > plain.score(Xv, yv) + 0.1
    # Combinations have no ONNX operator.
    coded = np.column_stack([a, b, c]).astype(np.float64)
    kw: dict[str, Any] = {"n_estimators": 5, "categorical_features": [0, 1, 2]}
    with pytest.raises(Exception, match="combinations"):
        BoostClassifier(**kw).fit(coded, y).to_onnx()
    BoostClassifier(cat_combinations=1, **kw).fit(coded, y).to_onnx()
    assert BoostRanker().cat_combinations == 1


def test_catboost_statistics_and_higher_order_combinations():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1)
    n = 3000
    cols = {c: rng.integers(0, k, n) for c, k in zip("abc", (12, 9, 7), strict=True)}
    effect = rng.normal(size=(12, 9, 7))
    y = (effect[cols["a"], cols["b"], cols["c"]] + 0.3 * rng.normal(size=n) > 0).astype(int)
    X = pd.DataFrame({c: pd.Categorical(v) for c, v in cols.items()})
    Xt, yt, Xv, yv = X.iloc[:2000], y[:2000], X.iloc[2000:], y[2000:]
    kw: dict[str, Any] = {"n_estimators": 150, "cat_encoding": "target"}
    pairs = BoostClassifier(cat_combinations=2, **kw).fit(Xt, yt)
    triples = BoostClassifier(cat_combinations=3, **kw).fit(Xt, yt)
    # The target depends on the triple: its statistics carry the signal.
    assert triples.score(Xv, yv) > pairs.score(Xv, yv) + 0.03
    stats = BoostClassifier(cat_priors=(0, 0.5, 1), cat_counter=True, **kw).fit(Xt, yt)
    assert stats.get_params()["cat_priors"] == (0, 0.5, 1)
    restored = pickle.loads(pickle.dumps(stats))
    np.testing.assert_array_equal(restored.predict_proba(Xv), stats.predict_proba(Xv))
    phi = stats.shap_values(Xv.iloc[:20])
    np.testing.assert_allclose(phi.sum(axis=1), stats.decision_function(Xv.iloc[:20]), atol=1e-8)
    with pytest.raises(ValueError, match="cat_combinations"):
        BoostClassifier(cat_combinations=5).fit(Xt, yt)


@pytest.mark.parametrize("growth", ["oblivious", "depthwise", "leafwise"])
def test_leaf_size_limits_hold_for_every_growth(growth: str) -> None:
    X, y = make_friedman1(n_samples=2000, noise=1.0, random_state=0)
    params: dict[str, Any] = {"n_estimators": 10, "subsample": 1.0, "growth": growth}
    if growth == "leafwise":
        params["max_leaf_nodes"] = 31
    for limits in ({"min_samples_leaf": 150}, {"min_child_weight": 150.0}):
        model = BoostRegressor(**params, **limits).fit(X, y)
        leaves = model.apply(X)
        for t in range(leaves.shape[1]):
            counts = np.bincount(leaves[:, t])
            assert int(np.min(counts[counts > 0])) >= 150, (growth, limits, t)
    # A huge minimum hessian leaves only the root: the prediction is constant.
    flat = BoostRegressor(**params, min_child_weight=1e6).fit(X, y)
    assert np.ptp(flat.predict(X)) == 0.0


def test_all_zero_monotone_constraints_are_no_constraints() -> None:
    X, y = make_friedman1(n_samples=600, noise=1.0, random_state=0)
    zeros = [0] * X.shape[1]
    cases: list[dict[str, Any]] = [{"loss": "absolute_error"}, {"boosting_type": "ordered"}]
    for params in cases:
        free = BoostRegressor(n_estimators=20, **params).fit(X, y).predict(X)
        zero = BoostRegressor(n_estimators=20, monotone_constraints=zeros, **params).fit(X, y)
        np.testing.assert_array_equal(zero.predict(X), free)
