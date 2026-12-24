"""Oblique cuts for unsupervised trees: random trees embeddings and density forests.

Embeddings: ``RandomTreesEmbedding`` (100 trees of depth 5) with axis-aligned
splits and with sparse oblique splits of 2, 3 (default) and 5 features per
direction, scored by a linear model fitted on the one-hot leaves (logistic
regression, or ridge regression for regression targets): accuracy (also AUC for
binary tasks) or R² on held-out rows. Datasets: the simulations and OpenML
datasets of ``oblique.py`` (amazon, with categorical columns only, left out).

Density forests: ``DensityForest`` (default settings) with and without random
rotations, with constant and linear leaves, scored by the mean held-out
log-likelihood. Datasets: a correlated Gaussian pair on different scales, a
10-dimensional Gaussian with a random covariance, two noisy half-moons, a
mixture of three elongated Gaussians in 5 dimensions, the uniform cube (whose
edges suit axis-aligned boxes), and the numerical columns
of the OpenML datasets (rows with missing values dropped).

Every variant runs on three random splits per dataset (at most 20,000 rows).

Usage::

    .venv/bin/python benchmarks/unsupervised_oblique.py [--quick] [--only NAME ...]

Results go to ``benchmarks/results/unsupervised_oblique.json``;
``docs/algorithms/unsupervised.rst`` quotes them.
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
from oblique import SIMULATED, splits
from real_data import DATASETS as REAL
from real_data import load, machine, versions
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

import bamboo_forest

OUT = Path(__file__).parent / "results" / "unsupervised_oblique.json"
SEEDS = (0, 1, 2)
MAX_ROWS = 20_000

EMBEDDINGS: dict[str, dict[str, Any]] = {
    "axis": {},
    "oblique k=2": {"oblique": True, "oblique_features": 2.0},
    "oblique k=3": {"oblique": True},
    "oblique k=5": {"oblique": True, "oblique_features": 5.0},
}
DENSITIES: dict[str, dict[str, Any]] = {
    "axis": {},
    "rotation": {"rotation": True},
    "axis linear": {"leaf_model": "linear"},
    "rotation linear": {"rotation": True, "leaf_model": "linear"},
}


def embedding_rows(name: str, seed: int, quick: bool) -> list[dict[str, Any]]:
    Xtr, Xte, ytr, yte, task = splits(name, seed)
    rows = []
    for label, params in EMBEDDINGS.items():
        emb = bamboo_forest.RandomTreesEmbedding(
            n_estimators=30 if quick else 100, sparse_output=True, **params
        )
        start = time.perf_counter()
        Ztr = emb.fit_transform(Xtr)
        fit_time = time.perf_counter() - start
        Zte = emb.transform(Xte)
        if task == "regression":
            scale = np.std(ytr)
            lin: Any = Ridge(alpha=1.0).fit(Ztr, ytr / scale)
            scores = {"r2": float(r2_score(yte, lin.predict(Zte) * scale))}
        else:
            lin = LogisticRegression(max_iter=2000).fit(Ztr, ytr)
            scores = {"accuracy": float(accuracy_score(yte, lin.predict(Zte)))}
            if task == "binary":
                scores["auc"] = float(roc_auc_score(yte, lin.predict_proba(Zte)[:, 1]))
        rows.append(
            {
                "model": "embedding",
                "dataset": name,
                "task": task,
                "seed": seed,
                "variant": label,
                "fit_seconds": fit_time,
                **scores,
            }
        )
    return rows


def correlated_pair(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=n)
    return np.column_stack([a, 10 * (a + 0.3 * rng.normal(size=n))])


def random_covariance(n: int, rng: np.random.Generator) -> np.ndarray:
    # Same covariance for every seed.
    fixed = np.random.default_rng(0)
    A = fixed.normal(size=(10, 10))
    return rng.normal(size=(n, 10)) @ A.T


def moons(n: int, rng: np.random.Generator) -> np.ndarray:
    return make_moons(n, noise=0.1, random_state=int(rng.integers(1 << 31)))[0]


def elongated_mixture(n: int, rng: np.random.Generator) -> np.ndarray:
    fixed = np.random.default_rng(1)
    centres = fixed.normal(scale=4, size=(3, 5))
    directions = fixed.normal(size=(3, 5))
    k = rng.integers(0, 3, n)
    t = rng.normal(scale=3, size=n)
    return centres[k] + t[:, None] * directions[k] + 0.3 * rng.normal(size=(n, 5))


def uniform_cube(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(size=(n, 3))


#: name -> generator; 5,000 training and 5,000 test points.
DENSITY_SIMULATED = {
    "correlated pair": correlated_pair,
    "gaussian, random covariance (d=10)": random_covariance,
    "two moons": moons,
    "elongated mixture (d=5)": elongated_mixture,
    "uniform cube (d=3)": uniform_cube,
}


def density_split(name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if name in DENSITY_SIMULATED:
        gen = DENSITY_SIMULATED[name]
        return gen(5000, rng), gen(5000, rng)
    X, _, _ = load(name)
    num = X[[c for c in X.columns if not isinstance(X[c].dtype, pd.CategoricalDtype)]]
    num = num.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    if len(num) > MAX_ROWS:
        num = num[np.sort(rng.choice(len(num), MAX_ROWS, replace=False))]
    tr, te = train_test_split(num, test_size=0.25, random_state=seed)
    return tr, te


def density_rows(name: str, seed: int, quick: bool) -> list[dict[str, Any]]:
    tr, te = density_split(name, seed)
    if tr.shape[1] < 2:
        return []
    rows = []
    for label, params in DENSITIES.items():
        model = bamboo_forest.DensityForest(n_estimators=30 if quick else 100, **params)
        start = time.perf_counter()
        model.fit(tr)
        fit_time = time.perf_counter() - start
        rows.append(
            {
                "model": "density",
                "dataset": name,
                "seed": seed,
                "variant": label,
                "n_train": len(tr),
                "dimension": tr.shape[1],
                "fit_seconds": fit_time,
                "log_likelihood": float(np.mean(model.score_samples(te))),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="one seed, 30 trees")
    parser.add_argument("--only", nargs="*", help="dataset names")
    parser.add_argument("--model", choices=["embedding", "density"], help="one model only")
    args = parser.parse_args()
    real = [n for n in REAL if n != "amazon"]
    jobs = []
    if args.model in (None, "embedding"):
        jobs += [(embedding_rows, n) for n in [*SIMULATED, *real]]
    if args.model in (None, "density"):
        jobs += [(density_rows, n) for n in [*DENSITY_SIMULATED, *real]]
    if args.only:
        jobs = [(f, n) for f, n in jobs if n in args.only]
    rows = []
    for f, name in jobs:
        for seed in SEEDS[:1] if args.quick else SEEDS:
            for row in f(name, seed, args.quick):
                print(json.dumps(row), flush=True)
                rows.append(row)
    if args.quick or args.model:
        return
    if args.only and OUT.exists():  # replace these datasets' rows in the results
        old = json.loads(OUT.read_text())["rows"]
        rows = [r for r in old if r["dataset"] not in args.only] + rows
    elif args.only:
        return
    OUT.write_text(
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
