"""bamboo_forest.spark on a local Spark session (skipped without pyspark or Java)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from bamboo_forest import (
    BoostClassifier,
    BoostRanker,
    BoostRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

pyspark = pytest.importorskip("pyspark")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


def _java_works() -> bool:
    home = os.environ.get("JAVA_HOME")
    java = os.path.join(home, "bin", "java") if home else shutil.which("java")
    if not java:
        return False
    try:
        return subprocess.run([java, "-version"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


if not _java_works():
    pytest.skip("Spark needs a Java runtime", allow_module_level=True)

from bamboo_forest import spark as bf_spark  # noqa: E402


@pytest.fixture(scope="module")
def spark() -> Any:
    from pyspark.sql import SparkSession

    # Python workers must import this build of bamboo_forest.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master("local[4]")
        .appName("bamboo_forest-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    yield session
    session.stop()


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


def test_boosting_on_spark_matches_standalone(spark):
    pdf = _frame()
    df = spark.createDataFrame(pdf).repartition(3)
    features = ["a", "b", "c", "code"]
    kw: dict[str, Any] = {"n_estimators": 30, "subsample": 1.0, "categorical_features": ["code"]}
    model: Any = bf_spark.fit(
        BoostRegressor(**kw), df, label_col="y", features_col=features, num_workers=3
    )
    ref = BoostRegressor(**kw).fit(pdf[features], pdf["y"])
    np.testing.assert_allclose(model.predict(pdf[features]), ref.predict(pdf[features]), atol=1e-7)
    assert model.n_jobs == -1
    out = bf_spark.transform(model, df).toPandas()
    np.testing.assert_allclose(
        out["prediction"].to_numpy(), model.predict(out[features]), atol=1e-12
    )


def test_weighted_string_labels_and_probabilities(spark):
    pdf = _frame(seed=1)
    df = spark.createDataFrame(pdf)
    features = ["a", "b", "c"]
    kw: dict[str, Any] = {"n_estimators": 8, "bootstrap": False, "min_samples_leaf": 20}
    model: Any = bf_spark.fit(
        RandomForestClassifier(**kw),
        df,
        label_col="label",
        features_col=features,
        weight_col="w",
        num_workers=2,
    )
    # Distributed fits grow adaptive leaves; standalone classifiers are honest.
    ref = RandomForestClassifier(**kw, honest=False).fit(
        pdf[features], pdf["label"], sample_weight=pdf["w"]
    )
    assert model.classes_.tolist() == ["high", "low"]
    np.testing.assert_allclose(
        model.predict_proba(pdf[features]), ref.predict_proba(pdf[features]), atol=1e-9
    )
    out = bf_spark.transform(model, df, method="predict").toPandas()
    assert out["prediction"].tolist() == model.predict(out[features]).tolist()
    proba = bf_spark.transform(model, df, output_col="p", method="predict_proba").toPandas()
    np.testing.assert_allclose(
        np.stack(proba["p"].to_numpy()), model.predict_proba(proba[features])
    )


def test_vector_columns_and_early_stopping(spark):
    from pyspark.ml.feature import VectorAssembler

    pdf = _frame(seed=2)
    train, valid = pdf.iloc[:900], pdf.iloc[900:]
    assembler = VectorAssembler(inputCols=["a", "b", "c"], outputCol="v", handleInvalid="keep")
    df = assembler.transform(spark.createDataFrame(train)).select("v", "y")
    ev = assembler.transform(spark.createDataFrame(valid)).select("v", "y")
    kw: dict[str, Any] = {"n_estimators": 400, "subsample": 1.0, "early_stopping_rounds": 5}
    model: Any = bf_spark.fit(BoostRegressor(**kw), df, label_col="y", eval_df=ev, num_workers=2)
    assert model.feature_names_in_.tolist() == ["v[0]", "v[1]", "v[2]"]
    names = {"a": "v[0]", "b": "v[1]", "c": "v[2]"}
    ref = BoostRegressor(**kw).fit(
        train[["a", "b", "c"]].rename(columns=names),
        train["y"],
        eval_set=(valid[["a", "b", "c"]].rename(columns=names), valid["y"]),
    )
    assert model.best_iteration_ == ref.best_iteration_
    out = bf_spark.transform(model, ev).toPandas()
    expected = ref.predict(valid[["a", "b", "c"]].rename(columns=names))
    np.testing.assert_allclose(out["prediction"].to_numpy(), expected, atol=1e-7)


def test_errors_reach_the_driver_without_retries(spark):
    pdf = _frame(400, seed=3)
    df = spark.createDataFrame(pdf)
    with pytest.raises(NotImplementedError, match="boosting_type"):
        bf_spark.fit(
            BoostRegressor(boosting_type="ordered"), df, label_col="y", features_col=["a", "b"]
        )
    with pytest.raises(TypeError, match="StringIndexer"):
        bf_spark.fit(BoostRegressor(), df, label_col="y", features_col=["a", "label"])
    with pytest.raises(ValueError, match="memory_limit"):
        bf_spark.fit(
            RandomForestRegressor(n_estimators=4),
            df,
            label_col="y",
            features_col=["a", "b"],
            num_workers=2,
            memory_limit="1k",
        )
    bad = spark.createDataFrame(pdf.assign(y=np.where(pdf.index == 7, np.nan, pdf["y"])))
    with pytest.raises(ValueError, match="NaN"):
        bf_spark.fit(BoostRegressor(), bad, label_col="y", features_col=["a"], num_workers=2)


def test_classifier_labels_come_from_every_row(spark):
    pdf = _frame(800, seed=4)
    pdf.loc[pdf.index[-3:], "label"] = "rare"
    df = spark.createDataFrame(pdf)
    model: Any = bf_spark.fit(
        BoostClassifier(n_estimators=5),
        df,
        label_col="label",
        features_col=["a", "b", "c"],
        num_workers=2,
        sample_rows=100,
    )
    assert model.classes_.tolist() == ["high", "low", "rare"]


def test_sampled_fits_do_not_depend_on_the_number_of_tasks(spark):
    pdf = _frame(900, seed=5)
    df = spark.createDataFrame(pdf).repartition(4).cache()
    features = ["a", "b", "c"]
    kw: dict[str, Any] = {"n_estimators": 6, "oob_score": True, "min_samples_leaf": 10}
    two: Any = bf_spark.fit(
        RandomForestRegressor(**kw), df, label_col="y", features_col=features, num_workers=2
    )
    three: Any = bf_spark.fit(
        RandomForestRegressor(**kw), df, label_col="y", features_col=features, num_workers=3
    )
    np.testing.assert_allclose(two.predict(pdf[features]), three.predict(pdf[features]), atol=1e-9)
    assert two.oob_score_ == pytest.approx(three.oob_score_, abs=1e-12)
    sub: dict[str, Any] = {"n_estimators": 10, "subsample": 0.7, "sampling": "mvs"}
    a: Any = bf_spark.fit(
        BoostRegressor(**sub), df, label_col="y", features_col=features, num_workers=4
    )
    b: Any = bf_spark.fit(
        BoostRegressor(**sub), df, label_col="y", features_col=features, num_workers=3
    )
    np.testing.assert_allclose(a.predict(pdf[features]), b.predict(pdf[features]), atol=1e-7)


def test_float_coded_categories_with_dotted_names(spark):
    # Codes stored as doubles in a column whose name has a dot; the rare code 9
    # is (almost surely) missing from the 50 sampled rows, so the cardinality
    # must come from every row.
    rng = np.random.default_rng(6)
    n = 900
    code = rng.integers(0, 9, size=n).astype(float)
    code[[10, 400, 800]] = 9.0
    pdf = pd.DataFrame({"x.a": rng.normal(size=n), "c.code": code})
    pdf["y"] = pdf["x.a"] + (pdf["c.code"] == 9.0) * 3 + 0.1 * rng.normal(size=n)
    df = spark.createDataFrame(pdf)
    model: Any = bf_spark.fit(
        BoostRegressor(n_estimators=5, categorical_features=["c.code"]),
        df,
        label_col="y",
        num_workers=2,
        sample_rows=50,
    )
    assert model.feature_names_in_.tolist() == ["x.a", "c.code"]
    out = bf_spark.transform(model, df).toPandas()
    np.testing.assert_allclose(out["prediction"], model.predict(pdf[["x.a", "c.code"]]))


def _ranking_frame(groups: int = 60, size: int = 15, seed: int = 6) -> Any:
    """Relevance 0..3 from a and b; string query ids, groups interleaved."""
    rng = np.random.default_rng(seed)
    n = groups * size
    X = rng.normal(size=(n, 3))
    pdf = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2]})
    s = pdf["a"] + 0.5 * pdf["b"] + 0.3 * rng.normal(size=n)
    pdf["rel"] = np.clip(np.floor(s + 1.5), 0, 3)
    pdf["qid"] = [f"q{i % groups}" for i in range(n)]
    return pdf


def test_rankers_get_whole_groups_on_spark(spark):
    pdf = _ranking_frame()
    features = ["a", "b", "c"]
    train, valid = pdf.iloc[:600], pdf.iloc[600:]
    # Rows keep their order (row numbers follow the pandas index): the random
    # draws of YetiRank, seeded by row numbers, are the standalone ones.
    df, ev = spark.createDataFrame(train), spark.createDataFrame(valid)
    kw: dict[str, Any] = {"n_estimators": 20, "subsample": 1.0, "eval_metric": "ndcg@5"}
    model: Any = bf_spark.fit(
        BoostRanker(**kw),
        df,
        label_col="rel",
        features_col=features,
        group_col="qid",
        eval_df=ev,
        num_workers=3,
    )
    ref = BoostRanker(**kw).fit(
        train[features],
        train["rel"],
        train["qid"],
        eval_set=(valid[features], valid["rel"], valid["qid"]),
    )
    np.testing.assert_allclose(model.predict(pdf[features]), ref.predict(pdf[features]), atol=1e-9)
    for part, curves in ref.evals_result_.items():
        for name, values in curves.items():
            np.testing.assert_allclose(model.evals_result_[part][name], values, atol=1e-12)
    # Integer ids, rows shuffled over the input partitions. Ties in the first
    # ranking are broken by row number: the reference fit takes the rows in the
    # order Spark numbers them.
    from pyspark.sql import functions as F  # noqa: N812

    ints = train.assign(qid=train["qid"].str[1:].astype("int64") * 1_000_003)
    shuffled = spark.createDataFrame(ints).repartition(4).cache()
    order = shuffled.withColumn("_row", F.monotonically_increasing_id()).orderBy("_row").toPandas()
    lk: dict[str, Any] = {"loss": "lambdarank", "n_estimators": 20, "subsample": 1.0}
    lam: Any = bf_spark.fit(
        BoostRanker(**lk),
        shuffled,
        label_col="rel",
        features_col=features,
        group_col="qid",
        num_workers=2,
    )
    lref = BoostRanker(**lk).fit(order[features], order["rel"], order["qid"])
    np.testing.assert_allclose(lam.predict(pdf[features]), lref.predict(pdf[features]), atol=1e-9)
    shuffled.unpersist()


def test_ranking_errors_on_spark(spark):
    pdf = _ranking_frame(20, 10)
    df = spark.createDataFrame(pdf)
    features = ["a", "b", "c"]
    with pytest.raises(ValueError, match="needs group_col"):
        bf_spark.fit(BoostRanker(), df, label_col="rel", features_col=features)
    with pytest.raises(ValueError, match="only used by rankers"):
        bf_spark.fit(BoostRegressor(), df, label_col="rel", features_col=features, group_col="qid")
    with pytest.raises(ValueError, match="no group column"):
        bf_spark.fit(BoostRanker(), df, label_col="rel", features_col=features, group_col="q")
    with pytest.raises(ValueError, match="cannot be features"):
        bf_spark.fit(
            BoostRanker(),
            spark.createDataFrame(pdf.assign(qid=pdf.index // 10)),
            label_col="rel",
            features_col=[*features, "qid"],
            group_col="qid",
        )
    # A missing id is no group: it is rejected, not hashed into one.
    for col in (
        pdf["qid"].where(pdf.index != 7, None),
        pdf["qid"].str[1:].astype(float).where(pdf.index != 7, np.nan),
    ):
        bad = spark.createDataFrame(pdf.assign(qid=col))
        with pytest.raises(ValueError, match="missing values"):
            bf_spark.fit(
                BoostRanker(n_estimators=2),
                bad,
                label_col="rel",
                features_col=features,
                group_col="qid",
                num_workers=2,
            )
