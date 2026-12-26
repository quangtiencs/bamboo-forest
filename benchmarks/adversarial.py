"""Adversarial random forests: held-out density and synthetic-data utility.

Density: ``AdversarialRandomForest`` and ``DensityForest`` (default settings) on
the simulations and the numerical columns of the real datasets of
``unsupervised_oblique.py`` (same splits), scored by the mean held-out
log-likelihood; then ``AdversarialRandomForest`` alone on every column of the
real datasets (categorical columns and missing values included), which
``DensityForest`` cannot model.

Synthetic data ("train on synthetic, test on real"): on the binary
classification datasets of ``real_data.py`` (at most 20,000 rows, 75 / 25
splits), a generator is fitted on the training rows *with their label as a
categorical column*, draws as many rows, and a Bamboo Forest random forest (100
trees) trained on them is scored on the real test rows (accuracy, AUC). The
generators: the real training rows themselves (the ceiling), every column
resampled independently (the product of the marginals, the floor), and the
adversarial random forest.

Tuning (``--tuning``): the same density and synthesis measures for settings
other than the defaults: fewer trees, fewer refits, an earlier stop or larger
leaves for the density (on the real datasets slowest to fit), smaller or larger
leaves for the synthetic data.

Usage::

    .venv/bin/python benchmarks/adversarial.py [--quick] [--tuning] [--only NAME ...]

Results go to ``benchmarks/results/adversarial.json`` (with ``--tuning``,
``adversarial_tuning.json``); ``docs/algorithms/unsupervised.rst`` quotes them.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from real_data import DATASETS as REAL
from real_data import load, machine, versions
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from unsupervised_oblique import DENSITY_SIMULATED, density_split

import bamboo_forest

RESULTS = Path(__file__).parent / "results"
SPEED = {
    "default": {},
    "20 trees": {"n_estimators": 20},
    "20 trees, min_samples_leaf=5": {"n_estimators": 20, "min_samples_leaf": 5},
    "max_iter=2": {"max_iter": 2},
    "delta=0.05": {"delta": 0.05},
    "min_samples_leaf=5": {"min_samples_leaf": 5},
}
SPEED_DATASETS = ["adult", "electricity", "covertype (100k)", "house_sales", "diamonds"]
LEAVES = {f"min_samples_leaf={m}": {"min_samples_leaf": m} for m in (1, 2, 5, 10)}
SEEDS = (0, 1, 2)
MAX_ROWS = 20_000
BINARY = [n for n, (_, _, task) in REAL.items() if task == "binary" and n != "amazon"]
MIXED = [n for n in REAL if n != "amazon"]


def density_rows(name: str, seed: int) -> list[dict[str, Any]]:
    models: dict[str, Any] = {
        "adversarial": bamboo_forest.AdversarialRandomForest(),
        "density forest": bamboo_forest.DensityForest(),
    }
    return density_of(name, seed, models)


def speed_rows(name: str, seed: int) -> list[dict[str, Any]]:
    models: dict[str, Any] = {
        label: bamboo_forest.AdversarialRandomForest(**params) for label, params in SPEED.items()
    }
    return density_of(name, seed, models)


def density_of(name: str, seed: int, models: dict[str, Any]) -> list[dict[str, Any]]:
    tr, te = density_split(name, seed)
    if tr.shape[1] < 2:
        return []
    rows = []
    for label, model in models.items():
        start = time.perf_counter()
        model.fit(tr)
        rows.append(
            {
                "part": "density",
                "dataset": name,
                "seed": seed,
                "model": label,
                "n_train": len(tr),
                "dimension": tr.shape[1],
                "fit_seconds": time.perf_counter() - start,
                "n_iter": getattr(model, "n_iter_", None),
                "log_likelihood": float(np.mean(model.score_samples(te))),
            }
        )
    return rows


def subsample(X: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(X) <= n:
        return X.reset_index(drop=True)
    keep = np.sort(np.random.default_rng(seed).choice(len(X), n, replace=False))
    return X.iloc[keep].reset_index(drop=True)


def mixed_rows(name: str, seed: int) -> list[dict[str, Any]]:
    X, _, _ = load(name)
    X = subsample(X, MAX_ROWS, seed)
    tr, te = train_test_split(X, test_size=0.25, random_state=seed)
    model = bamboo_forest.AdversarialRandomForest()
    start = time.perf_counter()
    model.fit(tr)
    fit = time.perf_counter() - start
    ll = model.score_samples(te)
    return [
        {
            "part": "mixed density",
            "dataset": name,
            "seed": seed,
            "model": "adversarial",
            "n_train": len(tr),
            "dimension": tr.shape[1],
            "categorical": int(sum(isinstance(tr[c].dtype, pd.CategoricalDtype) for c in tr)),
            "missing_share": float(tr.isna().to_numpy().mean()),
            "fit_seconds": fit,
            "log_likelihood": float(np.mean(ll)),
            "zero_density_share": float(np.mean(np.isneginf(ll))),
        }
    ]


def marginals(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {c: frame[c].to_numpy()[rng.integers(0, len(frame), n)] for c in frame.columns}
    ).astype(frame.dtypes.to_dict())


def synthesis_rows(name: str, seed: int) -> list[dict[str, Any]]:
    return synthesis_of(name, seed, {"real": None, "marginals": None, "adversarial": {}})


def leaf_rows(name: str, seed: int) -> list[dict[str, Any]]:
    return synthesis_of(name, seed, LEAVES)


def synthesis_of(
    name: str, seed: int, generators: dict[str, dict[str, Any] | None]
) -> list[dict[str, Any]]:
    X, y, _ = load(name)
    frame = X.copy()
    frame["target"] = pd.Categorical(y)
    frame = subsample(frame, MAX_ROWS, seed)
    tr, te = train_test_split(frame, test_size=0.25, random_state=seed)
    y_test = te["target"].cat.codes.to_numpy()
    rows = []
    for label, params in generators.items():
        start = time.perf_counter()
        if label == "real":
            synth = tr
        elif label == "marginals":
            synth = marginals(tr, len(tr), seed)
        else:
            arf = bamboo_forest.AdversarialRandomForest(**(params or {}))
            synth = arf.fit(tr).sample(len(tr))
        seconds = time.perf_counter() - start
        synth = synth[synth["target"].notna()]
        clf = bamboo_forest.RandomForestClassifier(random_state=seed)
        clf.fit(synth.drop(columns="target"), synth["target"].cat.codes.to_numpy())
        proba = clf.predict_proba(te.drop(columns="target"))
        positive = proba[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else 0 * y_test
        rows.append(
            {
                "part": "synthesis",
                "dataset": name,
                "seed": seed,
                "generator": label,
                "n_train": len(tr),
                "generate_seconds": seconds,
                "accuracy": float(accuracy_score(y_test, clf.predict(te.drop(columns="target")))),
                "auc": float(roc_auc_score(y_test, positive)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="one seed")
    parser.add_argument("--tuning", action="store_true", help="settings other than the defaults")
    parser.add_argument("--only", nargs="*", help="dataset names")
    args = parser.parse_args()
    if args.tuning:
        out = RESULTS / "adversarial_tuning.json"
        jobs = [(speed_rows, n) for n in SPEED_DATASETS]
        jobs += [(leaf_rows, n) for n in BINARY]
    else:
        out = RESULTS / "adversarial.json"
        jobs = [(density_rows, n) for n in [*DENSITY_SIMULATED, *MIXED]]
        jobs += [(mixed_rows, n) for n in MIXED]
        jobs += [(synthesis_rows, n) for n in BINARY]
    if args.only:
        jobs = [(f, n) for f, n in jobs if n in args.only]
    rows = []
    for f, name in jobs:
        for seed in SEEDS[:1] if args.quick else SEEDS:
            for row in f(name, seed):
                print(json.dumps(row), flush=True)
                rows.append(row)
    if args.quick or args.only:
        return
    out.write_text(
        json.dumps(
            {
                "machine": machine(),
                "python": platform.python_version(),
                "versions": versions(),
                "rows": rows,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
