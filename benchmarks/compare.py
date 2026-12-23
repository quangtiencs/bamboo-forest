"""Accuracy / speed comparison against reference libraries.

Usage: ``.venv/bin/python benchmarks/compare.py [--quick]``. Optional references
(catboost, lightgbm, xgboost) are used when installed.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from collections.abc import Callable
from typing import Any

import bamboo_forest
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def run(name: str, model: Any, data: tuple, metric: Callable) -> None:
    Xtr, Xte, ytr, yte = data
    fitted, t = timed(lambda: model.fit(Xtr, ytr))
    score = metric(yte, fitted.predict(Xte))
    print(f"  {name:<28} score={score:.4f}  fit={t:7.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n = 20_000 if args.quick else 100_000

    X, y = make_classification(
        n_samples=n, n_features=40, n_informative=20, random_state=0
    )
    clf_data = train_test_split(X, y, test_size=0.25, random_state=0)
    X, y = make_friedman1(n_samples=n, n_features=20, noise=1.0, random_state=0)
    reg_data = train_test_split(X, y, test_size=0.25, random_state=0)

    print(f"classification n={n} p=40 (accuracy)")
    run(
        "bamboo_forest RandomForest",
        bamboo_forest.RandomForestClassifier(n_estimators=100),
        clf_data,
        accuracy_score,
    )
    run(
        "sklearn RandomForest",
        RandomForestClassifier(n_estimators=100, n_jobs=-1),
        clf_data,
        accuracy_score,
    )
    run("bamboo_forest Boost", bamboo_forest.BoostClassifier(), clf_data, accuracy_score)
    run(
        "sklearn HGB",
        HistGradientBoostingClassifier(max_iter=500),
        clf_data,
        accuracy_score,
    )
    if importlib.util.find_spec("catboost"):
        from catboost import CatBoostClassifier

        run(
            "catboost",
            CatBoostClassifier(iterations=500, verbose=0, thread_count=-1),
            clf_data,
            accuracy_score,
        )
    if importlib.util.find_spec("lightgbm"):
        from lightgbm import LGBMClassifier

        run(
            "lightgbm",
            LGBMClassifier(n_estimators=500, verbose=-1),
            clf_data,
            accuracy_score,
        )

    print(f"regression n={n} p=20 (R²)")
    run(
        "bamboo_forest RandomForest",
        bamboo_forest.RandomForestRegressor(n_estimators=100, max_features=0.33),
        reg_data,
        r2_score,
    )
    run(
        "sklearn RandomForest",
        RandomForestRegressor(n_estimators=100, max_features=0.33, n_jobs=-1),
        reg_data,
        r2_score,
    )
    run("bamboo_forest Boost", bamboo_forest.BoostRegressor(), reg_data, r2_score)
    run("sklearn HGB", HistGradientBoostingRegressor(max_iter=500), reg_data, r2_score)
    if importlib.util.find_spec("catboost"):
        from catboost import CatBoostRegressor

        run(
            "catboost",
            CatBoostRegressor(iterations=500, verbose=0, thread_count=-1),
            reg_data,
            r2_score,
        )


if __name__ == "__main__":
    main()
