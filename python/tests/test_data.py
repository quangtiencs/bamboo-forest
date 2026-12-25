import numpy as np
import pandas as pd
import polars as pl
import pytest

from bamboo_forest import (
    BoostClassifier,
    BoostRegressor,
    NotFittedError,
    RandomForestClassifier,
    RandomForestRegressor,
)
from bamboo_forest._data import infer_schema, to_core_columns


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


def test_text_features_come_after_the_inputs_and_follow_text_processing() -> None:
    texts = ["b a", "a c", "a b", "d", "c"] * 4
    data = pl.DataFrame({"msg": texts, "x": np.arange(20.0)})
    y = np.arange(20) % 2
    clf = RandomForestClassifier(
        n_estimators=2, text_features=["msg"], text_processing={"max_tokens": 2, "min_count": 5}
    ).fit(data, y)
    # a: 12 rows, b: 8, c: 8 (b before c), d: 4 (below min_count).
    assert clf.feature_names_.tolist() == ["x", "msg:a", "msg:b"]
    assert len(clf.feature_names_) == len(clf.feature_importances_)
    assert RandomForestClassifier.from_bytes(clf.to_bytes()).feature_names_.tolist() == [
        "x",
        "msg:a",
        "msg:b",
    ]
    assert clf.n_features_in_ == 2
    assert list(clf.feature_names_in_) == ["msg", "x"]
    assert clf.shap_values(data).shape == (20, 4, 2)  # x, msg:a, msg:b, expected; 2 classes
    with pytest.raises(ValueError, match="needs text_features"):
        RandomForestClassifier(text_processing={"max_tokens": 5}).fit(data.drop("msg"), y)
    with pytest.raises(ValueError, match="unknown key 'ngram'"):
        RandomForestClassifier(text_features=["msg"], text_processing={"ngram": 2}).fit(data, y)


def test_models_saved_with_python_tokenisation_still_load() -> None:
    """Before the core pipeline, Python tokenised text into ``column:token`` features."""
    import json

    from bamboo_forest._data import FeatureInfo

    texts = np.array(
        ["cheap pills", "team meeting", "cheap watches", "meeting notes"] * 10, dtype=object
    )
    y = np.array([1, 0, 1, 0] * 10)
    tokens = ["cheap", "meeting"]
    columns = {f"msg:{t}": np.array([t in s.split() for s in texts], dtype=float) for t in tokens}
    clf = RandomForestClassifier(n_estimators=5).fit(columns, y)
    meta = json.loads(clf._metadata())
    meta["schema"] = {
        "input_kind": "mapping",
        "features": [vars(FeatureInfo(f"msg:{t}", "numerical", "msg", token=t)) for t in tokens],
    }
    meta["params"]["text_features"] = ["msg"]
    legacy = RandomForestClassifier.from_bytes(clf._model.to_bytes(json.dumps(meta)))
    assert isinstance(legacy, RandomForestClassifier)
    assert legacy.n_features_in_ == 1
    new = {"msg": np.array(["Cheap stuff", "MEETING"], dtype=object)}
    assert legacy.predict(new).tolist() == [1, 0]


def test_text_ngrams_capture_word_order() -> None:
    # Same words, different order: only bigrams tell the classes apart.
    texts = np.array(["dog bites man", "man bites dog"] * 50, dtype=object)
    y = np.array([0, 1] * 50)
    data = {"t": texts}
    words = RandomForestClassifier(n_estimators=5, text_features=["t"]).fit(data, y)
    assert words.score(data, y) == 0.5
    pairs = RandomForestClassifier(
        n_estimators=5, text_features=["t"], text_processing={"ngrams": 2}
    ).fit(data, y)
    assert {"t:dog bites", "t:man bites", "t:dog"} <= set(pairs._schema.feature_names)
    assert pairs.score(data, y) == 1.0
    # Case and punctuation are normalised: both bigrams of class 1, none of class 0.
    new = {"t": np.array(["MAN bites, DOG!"], dtype=object)}
    assert pairs.predict(new).tolist() == [1]


def _unaligned(a: np.ndarray) -> np.ndarray:
    """A copy of ``a`` whose data starts one byte past an aligned address."""
    buf = np.zeros(a.nbytes + 1, dtype=np.uint8)
    out = np.frombuffer(buf[1:].data, dtype=a.dtype).reshape(a.shape)
    out[...] = a
    assert not out.flags.aligned
    return out


def test_unaligned_arrays_give_the_same_model(rng):
    # Unpickled buffers (e.g. Dask partitions) can be unaligned: the binding
    # copies them instead of reading misaligned memory.
    X = rng.normal(size=(300, 3))
    y = X[:, 0] + rng.normal(size=300)
    w = rng.uniform(0.5, 2.0, size=300)
    ref = BoostRegressor(n_estimators=10).fit(X, y, sample_weight=w)
    got = BoostRegressor(n_estimators=10).fit(
        _unaligned(X), _unaligned(y), sample_weight=_unaligned(w)
    )
    np.testing.assert_array_equal(got.predict(_unaligned(X)), ref.predict(X))


def test_feature_names_need_a_fitted_model_and_default_to_f_indices() -> None:
    with pytest.raises(NotFittedError):
        _ = RandomForestClassifier().feature_names_
    x = np.random.default_rng(0).random((20, 3))
    clf = RandomForestClassifier(n_estimators=2).fit(x, np.arange(20) % 2)
    assert clf.feature_names_.tolist() == ["f0", "f1", "f2"]
    assert not hasattr(clf, "feature_names_in_")
