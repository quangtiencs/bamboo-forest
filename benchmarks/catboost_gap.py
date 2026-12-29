"""Ablations behind the categorical-feature defaults, against CatBoost.

Amazon (9 categorical columns, all ids) and Adult (8 categorical, 6 numerical)
from OpenML. Each variant is fitted on three random 70 / 30 splits; 15% of the
training rows (the same rows for every model) are held out for early stopping
(50 rounds, best iteration kept). Bamboo Forest variants change the categorical
options of ``BoostClassifier``: combinations (``cat_combinations``), CatBoost's
priors (``cat_priors``), frequency columns (``cat_counter``) and the prior weight.
CatBoost variants change its counterparts (``max_ctr_complexity``, the CTR
priors) and, on Amazon with pairs, the options suspected of making the
remaining difference (permutations, ordered boosting, score function,
bootstrap, split noise, CTR binning, model size regularisation, learning rate).

Usage::

    .venv/bin/python benchmarks/catboost_gap.py [--only amazon|adult] [--quick]

Results go to ``benchmarks/results/catboost_gap.json``; the tables of
``docs/algorithms/boosting.rst`` ("Categorical combinations" and "CatBoost's
statistics: priors and counters") quote them.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import bamboo_forest
import numpy as np
import pandas as pd
from real_data import cat_columns, catboost_frame, load  # README benchmark loading
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

OUT = Path(__file__).parent / "results" / "catboost_gap.json"
SEEDS = (0, 1, 2)
EARLY_STOPPING = 50

#: Bamboo Forest variants: name -> BoostClassifier parameters ("default" is
#: the default of version 0.7: no combinations).
BAMBOO: dict[str, dict[str, Any]] = {
    "default": {"cat_combinations": 1},
    "pairs": {"cat_combinations": 2},
    "triples": {"cat_combinations": 3},
    "4-way": {"cat_combinations": 4},
    "priors (0, 0.5, 1)": {"cat_combinations": 1, "cat_priors": [0.0, 0.5, 1.0]},
    "pairs + priors (0, 0.5, 1)": {
        "cat_combinations": 2,
        "cat_priors": [0.0, 0.5, 1.0],
    },
    "counter": {"cat_combinations": 1, "cat_counter": True},
    "pairs + counter": {"cat_combinations": 2, "cat_counter": True},
    "prior weight 0.3": {"cat_combinations": 1, "cat_prior_weight": 0.3},
    "prior weight 5": {"cat_combinations": 1, "cat_prior_weight": 5.0},
}

#: CatBoost CTR descriptions (CatBoost's documented syntax).
_PRIORS_01 = "Borders:Prior=0/1:Prior=1/1"
_PRIOR_05 = "Borders:Prior=0.5/1"

#: CatBoost variants: name -> (datasets, parameters).
CATBOOST: dict[str, tuple[tuple[str, ...], dict[str, Any]]] = {
    "default": (("amazon", "adult"), {}),
    "no combinations": (("amazon", "adult"), {"max_ctr_complexity": 1}),
    "pairs": (("amazon", "adult"), {"max_ctr_complexity": 2}),
    "pairs, priors 0 and 1": (
        ("amazon",),
        {
            "max_ctr_complexity": 2,
            "simple_ctr": [_PRIORS_01],
            "combinations_ctr": [_PRIORS_01],
        },
    ),
    "pairs, prior 0.5": (
        ("amazon",),
        {
            "max_ctr_complexity": 2,
            "simple_ctr": [_PRIOR_05],
            "combinations_ctr": [_PRIOR_05],
        },
    ),
    "pairs, has_time": (("amazon",), {"max_ctr_complexity": 2, "has_time": True}),
    "pairs, plain boosting": (
        ("amazon",),
        {"max_ctr_complexity": 2, "boosting_type": "Plain"},
    ),
    "pairs, L2 scores": (
        ("amazon",),
        {"max_ctr_complexity": 2, "score_function": "L2"},
    ),
    "pairs, no bootstrap": (
        ("amazon",),
        {"max_ctr_complexity": 2, "bootstrap_type": "No"},
    ),
    "pairs, random_strength=0": (
        ("amazon",),
        {"max_ctr_complexity": 2, "random_strength": 0},
    ),
    "pairs, CTR in 255 bins": (
        ("amazon",),
        {
            "max_ctr_complexity": 2,
            "simple_ctr": ["Borders:CtrBorderCount=255", "Counter:CtrBorderCount=255"],
            "combinations_ctr": [
                "Borders:CtrBorderCount=255",
                "Counter:CtrBorderCount=255",
            ],
        },
    ),
    "pairs, model_size_reg=0": (
        ("amazon",),
        {"max_ctr_complexity": 2, "model_size_reg": 0},
    ),
    "pairs, lr 0.08, l2 ~0": (
        ("amazon",),
        {"max_ctr_complexity": 2, "learning_rate": 0.08, "l2_leaf_reg": 1e-3},
    ),
}


def splits(X: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[Any, ...]:
    """70 / 30 train / test, then 15% of the training rows held out for early stopping."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    Xfit, Xval, yfit, yval = train_test_split(
        Xtr, ytr, test_size=0.15, random_state=seed, stratify=ytr
    )
    return Xfit, yfit, Xval, yval, Xte, yte


def evaluate(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(log_loss(y, p)), float(roc_auc_score(y, p))


def run_bamboo(
    params: dict[str, Any], parts: tuple[Any, ...]
) -> tuple[float, float, float, int]:
    Xfit, yfit, Xval, yval, Xte, yte = parts
    model = bamboo_forest.BoostClassifier(
        early_stopping_rounds=EARLY_STOPPING, **params
    )
    t = time.perf_counter()
    model.fit(Xfit, yfit, eval_set=(Xval, yval))
    elapsed = time.perf_counter() - t
    best = model.best_iteration_
    trees = model.n_trees_ if best is None else best + 1
    return (*evaluate(model.predict_proba(Xte)[:, 1], yte), elapsed, trees)


def run_catboost(
    params: dict[str, Any], parts: tuple[Any, ...], cats: list[str]
) -> tuple[float, float, float, int]:
    from catboost import CatBoostClassifier

    Xfit, yfit, Xval, yval, Xte, yte = parts
    model = CatBoostClassifier(
        verbose=0,
        thread_count=-1,
        random_seed=0,
        cat_features=cats,
        early_stopping_rounds=EARLY_STOPPING,
        **params,
    )
    t = time.perf_counter()
    model.fit(
        catboost_frame(Xfit),
        yfit,
        eval_set=(catboost_frame(Xval), yval),
        use_best_model=True,
    )
    elapsed = time.perf_counter() - t
    p = model.predict_proba(catboost_frame(Xte))[:, 1]
    return (*evaluate(p, yte), elapsed, int(model.tree_count_))


def summarise(
    dataset: str, library: str, variant: str, runs: list[tuple[float, ...]]
) -> dict:
    a = np.asarray(runs)
    row = {
        "dataset": dataset,
        "library": library,
        "variant": variant,
        "log_loss": float(a[:, 0].mean()),
        "auc": float(a[:, 1].mean()),
        "fit_seconds": float(a[:, 2].mean()),
        "trees": float(a[:, 3].mean()),
        "auc_per_split": a[:, 1].tolist(),
    }
    print(
        f"{dataset:7s} {library:13s} {variant:28s} log-loss {row['log_loss']:.4f}  "
        f"AUC {row['auc']:.4f}  {row['fit_seconds']:6.2f} s  {row['trees']:6.0f} trees",
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["amazon", "adult"], action="append")
    parser.add_argument(
        "--quick", action="store_true", help="one split, no CatBoost options"
    )
    args = parser.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    rows: list[dict] = []
    for dataset in args.only or ["amazon", "adult"]:
        X, y, _ = load(dataset)
        cats = cat_columns(X)
        parts = [splits(X, y, s) for s in seeds]
        for variant, params in BAMBOO.items():
            runs = [run_bamboo(params, p) for p in parts]
            rows.append(summarise(dataset, "Bamboo Forest", variant, runs))
        for variant, (datasets, params) in CATBOOST.items():
            if dataset not in datasets or (args.quick and variant != "default"):
                continue
            runs = [run_catboost(params, p, cats) for p in parts]
            rows.append(summarise(dataset, "CatBoost", variant, runs))
    import catboost

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "protocol": {
                    "splits": "70/30, stratified, seeds " + ", ".join(map(str, seeds)),
                    "early_stopping": f"15% of the training rows, {EARLY_STOPPING} rounds",
                },
                "versions": {
                    "bamboo_forest": bamboo_forest.__version__,
                    "commit": commit,
                    "catboost": catboost.__version__,
                    "machine": f"{platform.system()} {platform.machine()}",
                },
                "results": rows,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
