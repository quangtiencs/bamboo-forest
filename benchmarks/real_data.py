"""Default-parameter benchmark on real OpenML datasets against other tree libraries.

Every library runs with its default hyper-parameters (no tuning, no eval set; Bamboo
Forest's booster chooses its number of trees on 10% of the training rows by default),
all threads, on three random 75 / 25 splits per dataset. Categorical columns are
given to each library in its native form: pandas categories for Bamboo Forest,
LightGBM, XGBoost (``enable_categorical``) and scikit-learn's HistGradientBoosting
(columns with more than 255 categories, which it rejects, as integer codes), strings
for CatBoost (``cat_features``) and ordinal codes for scikit-learn's random forest.
Probabilistic regression compares the normal distribution of both libraries.

Usage::

    .venv/bin/python benchmarks/real_data.py [--only NAME ...] [--no-probabilistic]

Results go to ``benchmarks/results/real_data.json``; ``examples/plot_benchmarks.py``
draws the README figures from it. Optional libraries (catboost, lightgbm, xgboost,
ngboost) are skipped when not installed. On macOS, LightGBM needs an OpenMP runtime
(``brew install libomp``, or ``DYLD_LIBRARY_PATH`` pointing at the ``libomp.dylib``
bundled with scikit-learn).
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import bamboo_forest

OUT = Path(__file__).parent / "results" / "real_data.json"
SEEDS = (0, 1, 2)

# name -> (OpenML name, version, task); task: binary | multiclass | regression.
DATASETS: dict[str, tuple[str, int, str]] = {
    "adult": ("adult", 2, "binary"),
    "bank-marketing": ("bank-marketing", 1, "binary"),
    "amazon": ("amazon_employee_access", 1, "binary"),
    "credit-g": ("credit-g", 1, "binary"),
    "electricity": ("electricity", 1, "binary"),
    "phoneme": ("phoneme", 1, "binary"),
    "covertype (100k)": ("covertype", 3, "multiclass"),
    "california": ("", 0, "regression"),
    "house_sales": ("house_sales", 3, "regression"),
    "diamonds": ("diamonds", 1, "regression"),
    "bike_sharing": ("Bike_Sharing_Demand", 2, "regression"),
    "abalone": ("abalone", 1, "regression"),
}


def load(name: str) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Features (categorical columns as pandas categories), target and task."""
    openml, version, task = DATASETS[name]
    if name == "california":
        d = fetch_california_housing(as_frame=True)
        return d.data, d.target.to_numpy(float), task
    d = fetch_openml(openml, version=version, as_frame=True)
    X = d.data.copy()
    if name == "amazon":  # integer ids that are really categories
        X = X.astype(str).astype("category")
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].astype("category")
        # Boolean categories (bike_sharing's holiday): XGBoost takes strings or integers.
        if isinstance(X[c].dtype, pd.CategoricalDtype) and X[c].cat.categories.dtype == bool:
            X[c] = X[c].cat.rename_categories(str)
    if task == "regression":
        y = pd.to_numeric(d.target).to_numpy(float)
    else:
        y = pd.factorize(d.target, sort=True)[0]
    if name.startswith("covertype"):
        keep = np.random.default_rng(0).choice(len(X), 100_000, replace=False)
        X, y = X.iloc[keep].reset_index(drop=True), y[keep]
    return X, y, task


def cat_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]


def ordinal(X: pd.DataFrame) -> ColumnTransformer:
    """Ordinal codes for categorical columns, numerical columns passed through."""
    cats = cat_columns(X)
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
    )
    return ColumnTransformer([("cat", enc, cats)], remainder="passthrough")


def hgb_frame(X: pd.DataFrame) -> pd.DataFrame:
    """HistGradientBoosting input: categories above 255 levels become integer codes."""
    X = X.copy()
    for c in cat_columns(X):
        if len(X[c].cat.categories) > 255:
            X[c] = X[c].cat.codes.astype(float).replace(-1, np.nan)
    return X


def catboost_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in cat_columns(X):
        # pandas 3 keeps NaN missing in astype(str); CatBoost wants a string for it.
        X[c] = X[c].astype(object).fillna("nan").astype(str)
    return X


def models(task: str, X: pd.DataFrame) -> dict[str, tuple[Any, Callable]]:
    """Library name -> (unfitted model, input adapter), all with default parameters."""
    clf = task != "regression"
    same: Callable = lambda X: X  # noqa: E731
    out: dict[str, tuple[Any, Callable]] = {
        "Bamboo Forest RF": (
            bamboo_forest.RandomForestClassifier() if clf else bamboo_forest.RandomForestRegressor(),
            same,
        ),
        "Bamboo Forest Boost": (
            bamboo_forest.BoostClassifier() if clf else bamboo_forest.BoostRegressor(),
            same,
        ),
        "scikit-learn RF": (
            make_pipeline(
                ordinal(X),
                RandomForestClassifier(n_jobs=-1, random_state=0)
                if clf
                else RandomForestRegressor(n_jobs=-1, random_state=0),
            ),
            same,
        ),
        "scikit-learn HGB": (
            HistGradientBoostingClassifier(random_state=0)
            if clf
            else HistGradientBoostingRegressor(random_state=0),
            hgb_frame,
        ),
    }
    if importlib.util.find_spec("catboost"):
        from catboost import CatBoostClassifier, CatBoostRegressor

        kw = {"verbose": 0, "thread_count": -1, "cat_features": cat_columns(X), "random_seed": 0}
        out["CatBoost"] = (
            CatBoostClassifier(**kw) if clf else CatBoostRegressor(**kw),
            catboost_frame,
        )
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        kw = {"verbose": -1, "random_state": 0}
        out["LightGBM"] = (LGBMClassifier(**kw) if clf else LGBMRegressor(**kw), same)
    except (ImportError, OSError):
        pass
    if importlib.util.find_spec("xgboost"):
        from xgboost import XGBClassifier, XGBRegressor

        kw = {"enable_categorical": True, "random_state": 0}
        out["XGBoost"] = (XGBClassifier(**kw) if clf else XGBRegressor(**kw), same)
    return out


def score(task: str, model: Any, X: pd.DataFrame, y: np.ndarray) -> float:
    if task == "binary":
        return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
    if task == "multiclass":
        return float(accuracy_score(y, np.asarray(model.predict(X)).ravel()))
    return float(r2_score(y, model.predict(X)))


METRIC = {"binary": "ROC AUC", "multiclass": "accuracy", "regression": "R²"}


def point_models(name: str, X: pd.DataFrame, y: np.ndarray, task: str) -> list[dict]:
    rows = []
    for lib, (model, adapt) in models(task, X).items():
        scores, fits = [], []
        for seed in SEEDS:
            strat = y if task != "regression" else None
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.25, random_state=seed, stratify=strat
            )
            t = time.perf_counter()
            model.fit(adapt(Xtr), ytr)
            fits.append(time.perf_counter() - t)
            scores.append(score(task, model, adapt(Xte), yte))
        rows.append(
            {"dataset": name, "task": task, "metric": METRIC[task], "library": lib,
             "scores": scores, "fit_seconds": fits}
        )
        print(f"  {lib:<20} {METRIC[task]} {np.mean(scores):.4f}  fit {np.mean(fits):6.2f} s")
    return rows


def probabilistic(name: str, X: pd.DataFrame, y: np.ndarray) -> list[dict]:
    """Held-out negative log-likelihood of a normal distribution, Bamboo Forest vs NGBoost."""
    libs: dict[str, Callable[[], Any]] = {
        "Bamboo Forest": lambda: bamboo_forest.ProbabilisticRegressor("normal"),
    }
    if importlib.util.find_spec("ngboost"):
        from ngboost import NGBRegressor

        libs["NGBoost"] = lambda: make_pipeline(ordinal(X), NGBRegressor(verbose=False))
    rows = []
    scale = float(np.std(y))  # NLL of y / std(y): comparable across datasets
    for lib, make in libs.items():
        scores, fits = [], []
        for seed in SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(X, y / scale, test_size=0.25, random_state=seed)
            model = make()
            t = time.perf_counter()
            model.fit(Xtr, ytr)
            fits.append(time.perf_counter() - t)
            if lib == "NGBoost":
                dist = model[-1].pred_dist(model[:-1].transform(Xte))
                scores.append(float(-np.mean(dist.logpdf(yte))))
            else:
                scores.append(float(-np.mean(model.log_likelihood(Xte, yte))))
        rows.append(
            {"dataset": name, "task": "probabilistic", "metric": "NLL", "library": lib,
             "scores": scores, "fit_seconds": fits}
        )
        print(f"  {lib:<20} NLL {np.mean(scores):.4f}  fit {np.mean(fits):6.2f} s")
    return rows


def versions() -> dict[str, str]:
    out = {"bamboo_forest": bamboo_forest.__version__}
    for m in ("sklearn", "catboost", "lightgbm", "xgboost", "ngboost"):
        try:
            out[m] = importlib.import_module(m).__version__
        except (ImportError, OSError):
            pass
    return out


def machine() -> str:
    try:
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        cpu = ""
    return f"{cpu or platform.processor()}, {importlib.import_module('os').cpu_count()} cores"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="dataset names to run")
    ap.add_argument("--no-probabilistic", action="store_true")
    args = ap.parse_args()
    names = args.only or list(DATASETS)
    results: list[dict] = []
    for name in names:
        X, y, task = load(name)
        print(f"{name}: {X.shape[0]} rows, {X.shape[1]} features, {task}")
        results += point_models(name, X, y, task)
        if task == "regression" and not args.no_probabilistic:
            results += probabilistic(name, X, y)
    OUT.parent.mkdir(exist_ok=True)
    meta = {
        "protocol": "default parameters, 3 random 75/25 splits (seeds 0-2), all threads",
        "machine": machine(),
        "versions": versions(),
    }
    OUT.write_text(json.dumps({"meta": meta, "results": results}, indent=1) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
