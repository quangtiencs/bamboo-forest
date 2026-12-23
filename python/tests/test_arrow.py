"""Arrow input through the PyCapsule interface (``__arrow_c_stream__``)."""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest

from bamboo_forest import BoostClassifier, IsolationForest, RandomForestRegressor, _core
from bamboo_forest._data import _ARROW_CACHE

pl = pytest.importorskip("polars")


class Stream:
    """A minimal Arrow producer: only the stream half of the PyCapsule interface."""

    def __init__(self, df: Any) -> None:
        self.df = df

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.df.__arrow_c_stream__(requested_schema)


def _frame(n: int = 400, seed: int = 0) -> tuple[Any, np.ndarray]:
    rng = np.random.default_rng(seed)
    df = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "count": rng.integers(0, 5, n).astype(np.int8),
            "city": pl.Series(rng.choice(["hn", "hcm", "dn"], n), dtype=pl.Categorical),
            "note": rng.choice(["good day", "bad day", "long note about nothing at all"], n),
            "emb": pl.Series(rng.normal(size=(n, 3)).tolist(), dtype=pl.Array(pl.Float64, 3)),
        }
    )
    y = ((df["x"] > 0) ^ (df["city"] == "hn")).to_numpy().astype(int)
    return df, y


def test_arrow_tables_train_like_the_dataframe() -> None:
    df, y = _frame()
    kw: dict[str, Any] = {"n_estimators": 30, "text_features": ["note"]}
    ref = BoostClassifier(**kw).fit(df, y)
    clf = BoostClassifier(**kw).fit(Stream(df), y)
    assert clf._schema.feature_names == ref._schema.feature_names
    assert list(clf.feature_names_in_) == ["x", "count", "city", "note", "emb"]
    np.testing.assert_allclose(clf.predict_proba(Stream(df)), ref.predict_proba(df))
    # Columns are matched by name, and a fitted model reads any input kind.
    np.testing.assert_allclose(clf.predict_proba(df), ref.predict_proba(df))


def test_numerical_columns_without_nulls_are_not_copied() -> None:
    df, _ = _frame(10)
    cols = {n: np.asarray(c) for n, c in _core.arrow_columns(df.select("x", "emb"))}
    for name, arr in _core.arrow_columns(df.select("x", "emb")):
        assert isinstance(arr, np.ndarray), name
        assert type(arr.base).__name__ == "ArrowOwner"
        assert not arr.flags.writeable
    assert cols["emb"].shape == (10, 3)
    x = cols["x"]
    del cols, df
    gc.collect()
    assert np.isfinite(x).all()  # the view keeps the Arrow buffers alive


def test_nulls_chunks_offsets_and_types() -> None:
    a = pl.DataFrame(
        {
            "f": [1.0, None, 3.0],
            "b": [True, None, False],
            "s": ["short", None, "a string longer than twelve bytes"],
            "c": pl.Series(["u", None, "v"], dtype=pl.Categorical),
            "v": pl.Series([[1.0, 2.0], None, [5.0, 6.0]], dtype=pl.Array(pl.Float64, 2)),
        }
    )
    t = pl.concat([a, a.slice(1, 2)], rechunk=False)
    assert t.n_chunks() == 2
    cols = dict(_core.arrow_columns(Stream(t)))
    np.testing.assert_array_equal(cols["f"], [1.0, np.nan, 3.0, np.nan, 3.0])
    np.testing.assert_array_equal(cols["b"], [1.0, np.nan, 0.0, np.nan, 0.0])
    long = "a string longer than twelve bytes"
    assert cols["s"] == ["short", None, long, None, long]
    assert cols["c"] == ["u", None, "v", None, "v"]
    np.testing.assert_array_equal(cols["v"][1], [np.nan, np.nan])
    np.testing.assert_array_equal(cols["v"][4], [5.0, 6.0])


def test_unsupported_arrow_types_are_named() -> None:
    df = pl.DataFrame({"d": pl.Series([[1, 2], [3]], dtype=pl.List(pl.Int64))})
    with pytest.raises(ValueError, match=r"column 'd': unsupported Arrow type \(format '\+L'\)"):
        RandomForestRegressor().fit(Stream(df), [0.0, 1.0])


def test_validation_split_and_row_counts_on_arrow_input() -> None:
    df, y = _frame(300)
    t = Stream(df.drop("note"))
    clf = BoostClassifier(n_estimators=500, early_stopping_rounds=5, validation_fraction=0.2).fit(
        t, y
    )
    assert clf.n_trees_ < 500
    iso = IsolationForest(n_estimators=10).fit(t)
    assert iso.predict(t).shape == (300,)


def test_cache_entries_leave_with_their_table() -> None:
    df, y = _frame(50)
    t = Stream(df.drop("note"))
    RandomForestRegressor(n_estimators=2).fit(t, y)
    assert id(t) in _ARROW_CACHE
    key = id(t)
    del t
    gc.collect()
    assert key not in _ARROW_CACHE


def test_pyarrow_tables_and_record_batches() -> None:
    pa = pytest.importorskip("pyarrow")
    df, y = _frame(200)
    table = pa.table(df.drop("emb").to_dict(as_series=False))
    batch = table.combine_chunks().to_batches()[0]
    ref = RandomForestRegressor(n_estimators=5).fit(df.drop("emb"), y)
    for data in (table, batch):
        clf = RandomForestRegressor(n_estimators=5).fit(data, y)
        np.testing.assert_allclose(clf.predict(data), ref.predict(df.drop("emb")))
