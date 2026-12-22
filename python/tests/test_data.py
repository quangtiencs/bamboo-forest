import numpy as np
import pandas as pd
import polars as pl
import pytest

from bamboo import BoostClassifier, RandomForestClassifier, RandomForestRegressor
from bamboo._data import infer_schema, to_core_columns


def test_numpy_columns_are_zero_copy(rng):
    for order in ("C", "F"):
        X = np.asarray(rng.normal(size=(100, 3)), order=order)
        cols = to_core_columns(X, infer_schema(X))
        assert all(np.shares_memory(c[2], X) for c in cols), order
    X32 = rng.normal(size=(10, 2)).astype(np.float32)
    assert all(np.shares_memory(c[2], X32) for c in to_core_columns(X32, infer_schema(X32)))


def test_pandas_and_polars_numeric_zero_copy(rng):
    a = rng.normal(size=50)
    df = pd.DataFrame({"a": a, "b": rng.integers(0, 5, 50)})
    cols = to_core_columns(df, infer_schema(df))
    assert np.shares_memory(cols[0][2], df["a"].to_numpy())
    pdf = pl.DataFrame({"a": a})
    pcols = to_core_columns(pdf, infer_schema(pdf))
    assert pcols[0][2].dtype == np.float64


def _cat_frame(rng, n=600):
    color = rng.choice(["red", "green", "blue", "black"], n)
    x = rng.normal(size=n)
    y = ((color == "red") | (color == "blue")).astype(int) ^ (x > 1.5)
    return color, x, y


def test_pandas_categorical_and_strings(rng):
    color, x, y = _cat_frame(rng)
    variants = (
        pd.Series(color, dtype="category"),
        pd.Series(color, dtype=object),
        pd.Series(color, dtype="string"),
        pd.Series(list(color)),  # pandas' default string dtype
    )
    for col in variants:
        df = pd.DataFrame({"color": col, "x": x, "label": y})
        clf = RandomForestClassifier(n_estimators=20).fit(df, "label")
        assert clf.feature_names_in_.tolist() == ["color", "x"]
        assert clf.score(df, y) > 0.95
        # Different category order / unseen category at prediction time.
        test = pd.DataFrame({"color": pd.Series(["blue", "purple"]), "x": [0.0, 0.0]})
        assert clf.predict(test).shape == (2,)


def test_polars_categorical(rng):
    color, x, y = _cat_frame(rng)
    df = pl.DataFrame({"color": pl.Series(color).cast(pl.Categorical), "x": x})
    clf = BoostClassifier(n_estimators=50).fit(df, y)
    assert clf.score(df, y) > 0.95
    df2 = pl.DataFrame({"color": color, "x": x})  # plain strings
    clf2 = RandomForestClassifier(n_estimators=20).fit(df2, y)
    assert clf2.score(df2, y) > 0.95


def test_integer_codes_as_categorical(rng):
    codes = rng.integers(0, 30, 2000)
    y = (codes % 3 == 0).astype(int)
    X = np.column_stack([codes, rng.normal(size=2000)])
    clf = BoostClassifier(n_estimators=60, categorical_features=[0]).fit(X, y)
    assert clf.score(X, y) > 0.98


def test_mapping_with_vector_feature(rng):
    emb = rng.normal(size=(300, 4))
    y = emb[:, 2] * 3
    data = {"emb": emb, "z": rng.normal(size=300)}
    reg = RandomForestRegressor(n_estimators=30).fit(data, y)
    assert reg.n_features_in_ == 2
    assert reg.score(data, y) > 0.9
    cols = to_core_columns(data, reg._schema)
    assert [c[0] for c in cols] == ["emb[0]", "emb[1]", "emb[2]", "emb[3]", "z"]
    assert np.shares_memory(cols[2][2], emb)


def test_column_selection_by_name(rng):
    df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    clf = RandomForestRegressor(n_estimators=5).fit(df, df["a"].to_numpy())
    shuffled = df[["b", "a"]]
    np.testing.assert_allclose(clf.predict(shuffled), clf.predict(df))
    with pytest.raises(ValueError, match="missing columns"):
        clf.predict(df[["a"]])


def test_text_features_become_token_indicators() -> None:
    texts = ["Cheap pills, buy now!", "meeting notes", "BUY cheap watches", None, "notes"] * 20
    y = np.array([1, 0, 1, 0, 0] * 20)
    data = {"msg": np.array(texts, dtype=object), "len": np.arange(100.0)}
    clf = RandomForestClassifier(n_estimators=10, text_features=["msg"]).fit(data, y)
    names = clf._schema.feature_names
    assert {"msg:cheap", "msg:buy", "len"} <= set(names)
    assert clf.score(data, y) == 1.0
    # Unseen tokens are ignored; the vocabulary is reused at prediction time.
    new = {"msg": np.array(["buy CHEAP now", "unknown words"], dtype=object), "len": np.zeros(2)}
    assert clf.predict(new).tolist() == [1, 0]
    # Saved with the model.
    again = RandomForestClassifier.from_bytes(clf.to_bytes())
    assert isinstance(again, RandomForestClassifier)
    assert again.predict(new).tolist() == [1, 0]


def test_text_and_categorical_conflict() -> None:
    data = {"a": np.array(["x y", "y z"], dtype=object)}
    with pytest.raises(ValueError, match="both categorical and text"):
        RandomForestClassifier(categorical_features=["a"], text_features=["a"]).fit(data, [0, 1])
