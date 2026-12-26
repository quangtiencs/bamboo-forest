"""scikit-learn's own estimator checks (API conventions, input validation)."""

import warnings
from typing import Any

import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

import bamboo_forest

# Bootstrap / row subsampling make integer weights differ from repeated rows, as
# for scikit-learn's own random forests.
_STOCHASTIC = {
    "check_sample_weight_equivalence_on_dense_data": "bootstrap / subsampling",
}

ESTIMATORS: list[Any] = [
    bamboo_forest.RandomForestClassifier(n_estimators=5),
    bamboo_forest.RandomForestRegressor(n_estimators=5),
    bamboo_forest.BoostClassifier(n_estimators=50),
    bamboo_forest.BoostRegressor(n_estimators=100),
    bamboo_forest.ProbabilisticRegressor(n_estimators=50),
    bamboo_forest.IsolationForest(n_estimators=5),
    bamboo_forest.RandomTreesEmbedding(n_estimators=5),
    bamboo_forest.ForestSpectralEmbedding(bamboo_forest.RandomTreesEmbedding(n_estimators=5)),
    bamboo_forest.OrderedTargetEncoder(),
    bamboo_forest.FrequencyEncoder(),
    bamboo_forest.AdversarialRandomForest(n_estimators=5, min_samples_leaf=2),
]


# fit_transform returns ordered (leakage-free) statistics, unlike transform: the
# same design as scikit-learn's TargetEncoder.
_ORDERED = "fit_transform returns ordered target statistics by design"
_ENCODER = {
    "check_transformer_general": _ORDERED,
    "check_transformer_data_not_an_array": _ORDERED,
}


# Weighted subsampling draws different random subsamples than the unweighted
# sampler on the reduced data (scikit-learn's IsolationForest has the same xfail).
_ISOLATION = {
    "check_sample_weight_equivalence_on_dense_data": "weights change the random subsamples",
}


def _expected_failures(estimator: Any) -> dict[str, str]:
    if isinstance(estimator, bamboo_forest.OrderedTargetEncoder):
        return _ENCODER
    if isinstance(estimator, bamboo_forest.IsolationForest):
        return _ISOLATION
    deterministic = (bamboo_forest.RandomTreesEmbedding, bamboo_forest.ForestSpectralEmbedding)
    return {} if isinstance(estimator, deterministic) else _STOCHASTIC


# Bamboo Forest deliberately does not inherit from sklearn.base.BaseEstimator (no
# dependency); the checks verify that it behaves like one. The warning about it is
# raised while the checks are generated.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "Estimator .* does not inherit", UserWarning)
    _all_checks = parametrize_with_checks(ESTIMATORS, expected_failed_checks=_expected_failures)


@_all_checks
def test_sklearn_compatible(estimator: Any, check: Any) -> None:
    check(estimator)


def test_is_classifier_and_regressor() -> None:
    from sklearn.base import is_classifier, is_outlier_detector, is_regressor

    assert is_classifier(bamboo_forest.BoostClassifier())
    assert is_regressor(bamboo_forest.RandomForestRegressor())
    assert is_outlier_detector(bamboo_forest.IsolationForest())
    with pytest.raises(bamboo_forest.NotFittedError):
        bamboo_forest.BoostRegressor().predict([[0.0]])


def test_causal_and_survival_forests_clone_and_cross_validate() -> None:
    # Their fit signatures (a treatment; non-negative durations and censoring)
    # are outside scikit-learn's checks; parameters, cloning and cross-validation
    # with routed fit parameters still work.
    import numpy as np
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    for est in (
        bamboo_forest.CausalForest(n_estimators=10),
        bamboo_forest.SurvivalForest(n_estimators=10),
    ):
        twin = clone(est.set_params(min_samples_leaf=3))
        assert twin.get_params() == est.get_params()
    y = rng.exponential(np.exp(-x[:, 0]))
    censored = rng.uniform(size=200) < 0.3
    scores = cross_val_score(
        bamboo_forest.SurvivalForest(n_estimators=20), x, y, cv=3, params={"censored": censored}
    )
    assert np.all(scores > 0.55)
