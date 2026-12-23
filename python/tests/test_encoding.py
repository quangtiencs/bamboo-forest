"""OrderedTargetEncoder: statistics, leakage-free training encoding, persistence."""

from __future__ import annotations

import numpy as np
import pytest

import bamboo_forest


def test_full_statistics_and_unseen_categories():
    x = np.array([[0], [0], [1], [1]])
    enc = bamboo_forest.OrderedTargetEncoder(prior_weight=2.0).fit(x, [1.0, 3.0, 10.0, 12.0])
    prior = 6.5
    expected = [(4 + 2 * prior) / 4, (22 + 2 * prior) / 4, prior]
    np.testing.assert_allclose(enc.transform(np.array([[0], [1], [5]])).ravel(), expected)


def test_ordered_encoding_does_not_leak_the_target():
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.integers(0, 2000, size=(n, 1))  # high cardinality, no signal
    y = rng.normal(size=n)
    enc = bamboo_forest.OrderedTargetEncoder()
    ordered = enc.fit_transform(x, y)[:, 0]
    leaky = enc.transform(x)[:, 0]
    assert abs(np.corrcoef(ordered, y)[0, 1]) < 0.05
    assert np.corrcoef(leaky, y)[0, 1] > 0.3
    # Deterministic for a given random_state, different for another one.
    np.testing.assert_array_equal(ordered, enc.fit_transform(x, y)[:, 0])
    other = bamboo_forest.OrderedTargetEncoder(random_state=1).fit_transform(x, y)[:, 0]
    assert not np.array_equal(ordered, other)


def test_dataframe_labels_and_round_trip():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {"city": ["a", "b", "a", "c", "b", "a"], "size": ["s", "l", "l", "s", "s", "l"]}
    )
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    enc = bamboo_forest.OrderedTargetEncoder().fit(df, y)
    out = enc.transform(df)
    assert out.shape == (6, 2)
    assert list(enc.get_feature_names_out()) == ["city", "size"]
    again = bamboo_forest.OrderedTargetEncoder.from_bytes(enc.to_bytes())
    assert isinstance(again, bamboo_forest.OrderedTargetEncoder)
    np.testing.assert_array_equal(again.transform(df), out)


def test_pipeline_with_a_linear_model():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(1)
    codes = rng.integers(0, 300, size=(4000, 1))
    effect = rng.normal(size=300)
    y = effect[codes[:, 0]] + 0.1 * rng.normal(size=4000)
    model = make_pipeline(bamboo_forest.OrderedTargetEncoder(), Ridge()).fit(codes[:3000], y[:3000])
    assert model.score(codes[3000:], y[3000:]) > 0.8


def test_target_must_be_numeric():
    with pytest.raises(ValueError, match="could not convert"):
        bamboo_forest.OrderedTargetEncoder().fit(np.array([[0], [1]]), ["a", "b"])


def test_numeric_labels_that_are_not_codes():
    # Fractions, infinities and huge ids are labels, not category codes.
    x = np.array([[0.5], [1.5], [np.inf], [1e300], [2**40]] * 20)
    y = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], 20)
    enc = bamboo_forest.OrderedTargetEncoder(prior_weight=1e-9).fit(x, y)
    np.testing.assert_allclose(enc.transform(x[:5]).ravel(), [0, 1, 2, 3, 4], atol=1e-6)
    assert enc.transform(np.array([[7.25]]))[0, 0] == pytest.approx(2.0)  # unseen: prior


def test_frequency_encoder() -> None:
    x = np.array([["a"], ["a"], ["a"], ["b"]])
    enc = bamboo_forest.FrequencyEncoder().fit(x)
    np.testing.assert_allclose(
        enc.transform(np.array([["b"], ["a"], ["z"]]))[:, 0], [0.25, 0.75, 0.0]
    )
    counts = bamboo_forest.FrequencyEncoder(normalize=False).fit_transform(x)[:, 0]
    np.testing.assert_array_equal(counts, [3.0, 3.0, 3.0, 1.0])
    again = bamboo_forest.FrequencyEncoder.from_bytes(enc.to_bytes())
    assert isinstance(again, bamboo_forest.FrequencyEncoder)
    np.testing.assert_array_equal(again.transform(x), enc.transform(x))
    with pytest.raises(ValueError, match="sample weights"):
        enc._fit_core(enc._prepare_fit(x, None)[0], None, np.ones(4))
