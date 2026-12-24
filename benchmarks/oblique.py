"""Sparse oblique splits (Tomita et al. 2020): which ``oblique_space`` to default to.

Every variant runs on three random splits per dataset. Forests (``n_estimators=200``)
try axis-aligned splits and oblique splits in each space (``bin``, ``raw``,
``standardized``), with the default number of directions (``max_features`` on the
numerical features) and with ``d = p`` (the paper's default). Boosting runs its
defaults (oblivious trees, 500 iterations) with and without oblique splits.

Datasets: the paper's simulations (sparse parity, ``p = 20``, ``p* = 3``; orthant,
``p = 6``; trunk, ``p = 10``), sparse parity with features on scales from
``10^-2`` to ``10^2`` (where raw values favour the large-scale features), and the
OpenML datasets of the README benchmark (``real_data.py``; at most 20,000 rows).
Scores: accuracy (classification, also AUC for binary tasks) or R² on the held-out
rows.

Usage::

    .venv/bin/python benchmarks/oblique.py [--quick] [--only NAME ...]

Results go to ``benchmarks/results/oblique.json``; ``docs/algorithms/trees.rst``
("Sparse oblique splits") quotes them.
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
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

import bamboo_forest

OUT = Path(__file__).parent / "results" / "oblique.json"
SEEDS = (0, 1, 2)
MAX_ROWS = 20_000
SPACES = ("bin", "raw", "standardized")


def sparse_parity(n: int, rng: np.random.Generator, scaled: bool = False) -> tuple:
    p, ps = 20, 3
    X = rng.uniform(-1, 1, (n, p))
    y = (X[:, :ps] > 0).sum(1) % 2
    if scaled:
        # Fixed per-feature scales (same for every seed): 10^-2 .. 10^2.
        X = X * np.logspace(-2, 2, p)[np.random.default_rng(0).permutation(p)]
    return X, y


def orthant(n: int, rng: np.random.Generator) -> tuple:
    p = 6
    X = rng.uniform(-1, 1, (n, p))
    y = ((X > 0) * (1 << np.arange(p))).sum(1)
    return X, y


def trunk(n: int, rng: np.random.Generator) -> tuple:
    p = 10
    mu = 1 / np.sqrt(np.arange(1, p + 1))
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, p)) + np.where(y[:, None] == 1, mu, -mu)
    return X, y


#: name -> (generator, training rows, task); 10,000 test rows each.
SIMULATED = {
    "sparse parity": (sparse_parity, 5000, "binary"),
    "sparse parity (scaled)": (lambda n, r: sparse_parity(n, r, True), 5000, "binary"),
    "orthant": (orthant, 2000, "multiclass"),
    "trunk": (trunk, 1000, "binary"),
}


def variants(task: str, p: int) -> dict[str, tuple[type, dict[str, Any]]]:
    forest = (
        bamboo_forest.RandomForestRegressor
        if task == "regression"
        else bamboo_forest.RandomForestClassifier
    )
    boost = (
        bamboo_forest.BoostRegressor if task == "regression" else bamboo_forest.BoostClassifier
    )
    out: dict[str, tuple[type, dict[str, Any]]] = {
        "forest axis": (forest, {}),
    }
    if p == 0:  # no numerical feature: oblique splits change nothing
        return {**out, "boost axis": (boost, {})}
    for s in SPACES:
        out[f"forest {s}"] = (forest, {"oblique": True, "oblique_space": s})
    for s in SPACES:
        out[f"forest {s} d=p"] = (
            forest,
            {"oblique": True, "oblique_space": s, "oblique_projections": p},
        )
    out["boost axis"] = (boost, {})
    for s in SPACES:
        out[f"boost {s}"] = (boost, {"oblique": True, "oblique_space": s})
    return out


def score(task: str, model: Any, X: Any, y: np.ndarray) -> dict[str, float]:
    if task == "regression":
        return {"r2": float(r2_score(y, model.predict(X)))}
    out = {"accuracy": float(accuracy_score(y, model.predict(X)))}
    if task == "binary":
        out["auc"] = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
    return out


def splits(name: str, seed: int) -> tuple[Any, Any, np.ndarray, np.ndarray, str]:
    if name in SIMULATED:
        gen, n, task = SIMULATED[name]
        rng = np.random.default_rng(seed)
        Xtr, ytr = gen(n, rng)
        Xte, yte = gen(10_000, rng)
        return Xtr, Xte, ytr, yte, task
    X, y, task = load(name)
    if len(X) > MAX_ROWS:
        keep = np.random.default_rng(seed).choice(len(X), MAX_ROWS, replace=False)
        X, y = X.iloc[np.sort(keep)].reset_index(drop=True), y[np.sort(keep)]
    strat = y if task != "regression" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=strat)
    return Xtr, Xte, ytr, yte, task


def n_numerical(X: Any) -> int:
    if isinstance(X, pd.DataFrame):
        return sum(1 for c in X.columns if not isinstance(X[c].dtype, pd.CategoricalDtype))
    return X.shape[1]


def run(name: str, quick: bool, done: dict[tuple, dict]) -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS[:1] if quick else SEEDS:
        Xtr, Xte, ytr, yte, task = splits(name, seed)
        p = n_numerical(Xtr)
        for label, (cls, params) in variants(task, p).items():
            if (name, seed, label) in done:
                rows.append(done[(name, seed, label)])
                continue
            if quick:
                params = {**params, "n_estimators": 50}
            elif label.startswith("forest"):
                params = {**params, "n_estimators": 200}
            model = cls(**params)
            start = time.perf_counter()
            model.fit(Xtr, ytr)
            fit_time = time.perf_counter() - start
            row = {
                "dataset": name,
                "task": task,
                "seed": seed,
                "variant": label,
                "n_train": len(ytr),
                "p_numerical": p,
                "fit_seconds": fit_time,
                **score(task, model, Xte, yte),
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="one seed, 50 trees")
    parser.add_argument("--only", nargs="*", help="dataset names")
    parser.add_argument(
        "--resume", type=Path, help="JSON lines printed by an interrupted run: reuse its rows"
    )
    args = parser.parse_args()
    names = args.only or [*SIMULATED, *REAL]
    done = {}
    if args.resume:
        for line in args.resume.read_text().splitlines():
            r = json.loads(line)
            done[(r["dataset"], r["seed"], r["variant"])] = r
    rows = [r for name in names for r in run(name, args.quick, done)]
    if args.quick or args.only:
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
