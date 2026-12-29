"""Ablations behind the default parameters, on the 51 datasets of TabArena-Lite.

TabArena-Lite (https://tabarena.ai) is the first split of every TabArena
dataset: 38 classification and 13 regression OpenML tasks of 499 to 100 000
training rows. Here each dataset uses folds 0, 1 and 2 of the task's first
repeat when it has at most 20 000 rows, fold 0 otherwise (curves: at most
3000 rows). Errors are
``1 - AUC`` (binary), log loss (multiclass) and RMSE (regression), as in
TabArena, and a variant is compared with a reference through the geometric
mean over datasets of its error ratio.

``fit`` fits variants of ``RandomForest*`` and ``Boost*`` (keyword arguments
on top of the library defaults; ``refit`` emulates an automatic number of
trees from Python). ``curves`` records the test error of boosters after every
iteration for several learning rates (3000 iterations, no early stopping),
which shows how many trees each dataset wants. ``report`` prints the tables
of ``docs/algorithms/defaults.rst``.

Usage::

    .venv/bin/python benchmarks/defaults.py fit [VARIANT ...] [--only DATASET ...]
    .venv/bin/python benchmarks/defaults.py curves [--only DATASET ...]
    .venv/bin/python benchmarks/defaults.py report

Variants are named in ``VARIANTS``; a variant whose results are stored is not
refitted (delete its records to refit it). Tasks are read from the cache of
the ``openml`` package (``~/.openml``) and downloaded from openml.org when
missing. Results go to ``benchmarks/results/defaults.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import bamboo_forest
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

OUT = Path(__file__).parent / "results" / "defaults.json"
CACHE = Path.home() / ".openml" / "org" / "openml" / "www"
API = "https://www.openml.org/api/v1"

# OpenML task ids of TabArena-Lite.
TASKS = [363612, 363613, 363614, 363615, 363616, 363618, 363619, 363620, 363621, 363623,
         363624, 363625, 363626, 363627, 363628, 363629, 363630, 363631, 363632, 363671,
         363672, 363673, 363674, 363675, 363676, 363677, 363678, 363679, 363681, 363682,
         363683, 363684, 363685, 363686, 363689, 363691, 363693, 363694, 363696, 363697,
         363698, 363699, 363700, 363702, 363704, 363705, 363706, 363707, 363708, 363711,
         363712]  # fmt: skip

# Most combination columns a "combinations" variant adds: (m, cap) uses the
# largest cat_combinations <= m whose subsets of categorical features stay
# within the cap (1 otherwise).
COMBINATION_CAP = 256

# name -> (family, keyword arguments). Variants pin the defaults they were
# measured against (cat_combinations=1 before "auto").
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "rf": ("rf", {"honest": False}),
    "rf_extra": ("rf", {"honest": False, "splitter": "random"}),
    "rf_extra_nobootstrap": ("rf", {"honest": False, "splitter": "random", "bootstrap": False}),
    "rf_oblique": ("rf", {"honest": False, "oblique": True}),
    "rf_leaf3": ("rf", {"honest": False, "min_samples_leaf": 3}),
    "rf_leaf5": ("rf", {"honest": False, "min_samples_leaf": 5}),
    "rf_features_third": ("rf", {"honest": False, "max_features": 0.33}),
    "rf_300_trees": ("rf", {"honest": False, "n_estimators": 300}),
    "rf_honest_0.5": ("rf", {"honest": True, "honest_fraction": 0.5}),
    "rf_honest_0.3": ("rf", {"honest": True, "honest_fraction": 0.3}),
    "rf_honest_0.2": ("rf", {"honest": True, "honest_fraction": 0.2}),
    "rf_honest_0.1": ("rf", {"honest": True, "honest_fraction": 0.1}),
    "rf_honest_0.5_extra": ("rf", {"honest": True, "honest_fraction": 0.5, "splitter": "random"}),
    "rf_honest_0.2_oblique": ("rf", {"honest": True, "honest_fraction": 0.2, "oblique": True}),
    "rf_default": ("rf", {}),
    "boost_500": ("boost", {"n_estimators": 500, "cat_combinations": 1}),
    "boost_random_strength": ("boost", {"n_estimators": 500, "cat_combinations": 1, "random_strength": 1.0}),
    "boost_ordered": ("boost", {"n_estimators": 500, "cat_combinations": 1, "boosting_type": "ordered"}),
    "boost_stop_0.08": (
        "boost",
        {"cat_combinations": 1, "learning_rate": 0.08, "validation_fraction": 0.1, "early_stopping_rounds": 100,
         "n_estimators": 5000},
    ),
    "boost_stop_0.04": (
        "boost",
        {"cat_combinations": 1, "learning_rate": 0.04, "validation_fraction": 0.1, "early_stopping_rounds": 200,
         "n_estimators": 5000},
    ),
    "boost_stop_0.04_refit": (
        "boost",
        {"cat_combinations": 1, "learning_rate": 0.04, "validation_fraction": 0.1, "early_stopping_rounds": 200,
         "n_estimators": 5000, "refit": 1.1},
    ),
    "boost_auto": ("boost", {"cat_combinations": 1}),
    # Toward CatBoost's defaults, against boost_auto (REFERENCE); the patience
    # scales with the learning rate.
    "boost_lr_0.05": ("boost", {"cat_combinations": 1, "learning_rate": 0.05, "early_stopping_rounds": 160}),
    "boost_lr_0.04": ("boost", {"cat_combinations": 1, "learning_rate": 0.04, "early_stopping_rounds": 200}),
    "boost_greedy_logsum": ("boost", {"cat_combinations": 1, "binning": "greedy_logsum"}),
    "boost_mvs": ("boost", {"cat_combinations": 1, "sampling": "mvs"}),
    "boost_cat_priors": ("boost", {"cat_combinations": 1, "cat_priors": (0.0, 0.5, 1.0)}),
    "boost_cat_counter": ("boost", {"cat_combinations": 1, "cat_counter": True}),
    "boost_combos_2": ("boost", {"combinations": (2, COMBINATION_CAP)}),
    "boost_combos_4": ("boost", {"combinations": (4, COMBINATION_CAP)}),
    "boost_default": ("boost", {}),
}  # fmt: skip

# Reference of each variant in the report (default: rf, boost_500).
REFERENCE = {name: "boost_auto" for name in VARIANTS if name.startswith(
    ("boost_lr", "boost_greedy", "boost_mvs", "boost_cat", "boost_combos", "boost_default"))}

LEARNING_RATES = (0.02, 0.04, 0.08, 0.16)
CURVE_ITER = 3000


# -- OpenML tasks --------------------------------------------------------------------


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 (fixed host)
            path.write_bytes(r.read())
    return path


def _tag(text: str, tag: str) -> str:
    m = re.search(rf"<oml:{tag}>([^<]*)<", text)
    if m is None:
        raise ValueError(f"no <oml:{tag}>")
    return m.group(1)


def task_info(task: int) -> dict[str, Any]:
    tdir = CACHE / "tasks" / str(task)
    xml = _fetch(f"{API}/task/{task}", tdir / "task.xml").read_text()
    did = _tag(xml, "data_set_id")
    ddir = CACHE / "datasets" / did
    desc = _fetch(f"{API}/data/{did}", ddir / "description.xml").read_text()
    _fetch(f"{API}/data/features/{did}", ddir / "features.xml")
    _fetch(_tag(desc, "parquet_url"), ddir / f"dataset_{did}.pq")
    _fetch(_tag(xml, "data_splits_url"), tdir / "datasplits.arff")
    return {
        "task": task,
        "did": did,
        "name": _tag(desc, "name"),
        "target": _tag(xml, "target_feature"),
        "regression": "Regression" in _tag(xml, "task_type"),
    }


def load(info: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Features (nominal columns as pandas categories), target and class count."""
    ddir = CACHE / "datasets" / info["did"]
    X = pd.read_parquet(ddir / f"dataset_{info['did']}.pq")
    feats = (ddir / "features.xml").read_text()
    nominal = set(re.findall(r"<oml:name>([^<]*)</oml:name>\s*<oml:data_type>nominal", feats))
    y = X.pop(info["target"])
    for c in X.columns:
        if c in nominal or X[c].dtype == object or str(X[c].dtype) == "string":
            X[c] = X[c].astype(str).where(X[c].notna()).astype("category")
        elif X[c].dtype == bool:
            X[c] = X[c].astype(float)
    if info["regression"]:
        return X, pd.to_numeric(y).to_numpy(float), 0
    codes = pd.factorize(y, sort=True)[0]
    return X, codes, int(codes.max()) + 1


def splits(info: dict[str, Any], n: int, limit: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) rows of folds 0-2 of repeat 0 (only fold 0 above `limit` rows)."""
    text = (CACHE / "tasks" / str(info["task"]) / "datasplits.arff").read_text()
    rows = [line.split(",") for line in text.split("@data")[1].split()]
    out = []
    for fold in ("0", "1", "2") if n <= limit else ("0",):
        part = [r for r in rows if r[2] == "0" and r[3] == fold]
        train = np.sort([int(r[1]) for r in part if r[0] == "TRAIN"])
        test = np.sort([int(r[1]) for r in part if r[0] == "TEST"])
        out.append((train, test))
    return out


def error(regression: bool, k: int, model: Any, X: pd.DataFrame, y: np.ndarray) -> float:
    if regression:
        return float(np.sqrt(mean_squared_error(y, model.predict(X))))
    p = model.predict_proba(X)
    if k == 2:
        return 1.0 - float(roc_auc_score(y, p[:, 1]))
    return float(log_loss(y, np.clip(p, 1e-15, 1.0), labels=list(range(k))))


# -- runs ----------------------------------------------------------------------------


def make(family: str, regression: bool, kw: dict[str, Any]) -> Any:
    if family == "rf":
        cls = bamboo_forest.RandomForestRegressor if regression else bamboo_forest.RandomForestClassifier
    else:
        cls = bamboo_forest.BoostRegressor if regression else bamboo_forest.BoostClassifier
    return cls(**kw)


def combinations_for(X: pd.DataFrame, most: int, cap: int) -> int:
    """Largest order <= `most` whose subsets of categorical columns fit in `cap`."""
    c = sum(str(t) == "category" for t in X.dtypes)
    order = 1
    for m in range(2, most + 1):
        if sum(math.comb(c, k) for k in range(2, m + 1)) <= cap:
            order = m
    return order if c >= 2 else 1


def fit_variant(family: str, kw: dict[str, Any], regression: bool, X: Any, y: Any) -> Any:
    kw = dict(kw)
    refit = kw.pop("refit", None)
    if "combinations" in kw:
        kw["cat_combinations"] = combinations_for(X, *kw.pop("combinations"))
    model = make(family, regression, kw).fit(X, y)
    if refit is not None:
        # The number of trees found on 90% of the rows, refitted on all of them.
        best = model.best_iteration_ + 1
        for key in ("validation_fraction", "early_stopping_rounds"):
            kw.pop(key)
        kw["n_estimators"] = max(1, round(best * refit))
        model = make(family, regression, kw).fit(X, y)
    return model


def load_results() -> dict[str, Any]:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {"meta": {}, "datasets": {}, "fits": [], "curves": []}


def describe(info: dict[str, Any], k: int, n: int) -> dict[str, Any]:
    """Task kind and size of a dataset, stored once."""
    kind = "regression" if info["regression"] else ("binary" if k == 2 else "multiclass")
    return {"kind": kind, "classes": k, "rows": n}


def save(results: dict[str, Any]) -> None:
    results["meta"] = {
        "protocol": __doc__.split("\n\n")[1].replace("\n", " ") if __doc__ else "",
        "machine": f"{platform.machine()} {platform.system()}",
        "bamboo_forest": bamboo_forest.__version__,
    }
    def line(record: dict[str, Any]) -> str:
        return json.dumps(_rounded(record), separators=(",", ":"))

    parts = [f' "meta": {json.dumps(results["meta"])}']
    names = ",\n  ".join(f"{json.dumps(d)}: {json.dumps(v)}" for d, v in results["datasets"].items())
    parts.append(f' "datasets": {{\n  {names}\n }}')
    for key in ("fits", "curves"):
        rows = ",\n  ".join(line(r) for r in results[key])
        parts.append(f' "{key}": [\n  {rows}\n ]')
    OUT.write_text("{\n" + ",\n".join(parts) + "\n}\n")


def _rounded(value: Any) -> Any:
    """Floats to 6 significant digits (results files stay small)."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def run_fits(names: list[str], only: set[str] | None) -> None:
    results = load_results()
    done = {(r["variant"], r["dataset"], r["fold"]) for r in results["fits"]}
    for task in TASKS:
        info = task_info(task)
        if only and info["name"] not in only:
            continue
        X, y, k = load(info)
        results["datasets"][info["name"]] = describe(info, k, len(X))
        for fold, (tr, te) in enumerate(splits(info, len(X), 20_000)):
            for name in names:
                if (name, info["name"], fold) in done:
                    continue
                family, kw = VARIANTS[name]
                t0 = time.perf_counter()
                model = fit_variant(family, kw, info["regression"], X.iloc[tr], y[tr])
                seconds = time.perf_counter() - t0
                err = error(info["regression"], k, model, X.iloc[te], y[te])
                results["fits"].append(
                    {"variant": name, "dataset": info["name"], "fold": fold, "error": err,
                     "seconds": seconds, "n_trees": model.n_trees_}
                )  # fmt: skip
                save(results)
                print(f"{name:24s} {info['name'][:30]:30s} fold {fold} {err:.5f} {seconds:7.1f}s")


def run_curves(only: set[str] | None) -> None:
    """Test error after every iteration; stored at a grid of iteration counts."""
    results = load_results()
    done = {(r["dataset"], r["fold"], r["learning_rate"]) for r in results["curves"]}
    for task in TASKS:
        info = task_info(task)
        if only and info["name"] not in only:
            continue
        X, y, k = load(info)
        results["datasets"][info["name"]] = describe(info, k, len(X))
        for fold, (tr, te) in enumerate(splits(info, len(X), 3_000)):
            for lr in LEARNING_RATES:
                if (info["name"], fold, lr) in done:
                    continue
                reg = info["regression"]
                kw: dict[str, Any] = {"n_estimators": CURVE_ITER, "learning_rate": lr}
                if not reg and k == 2:
                    kw["eval_metric"] = "auc"
                model = make("boost", reg, kw)
                model.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[te], y[te]))
                h = model.evals_result_["validation"]
                if reg:
                    curve = np.asarray(h["rmse"])
                elif k == 2:
                    curve = 1.0 - np.asarray(h["auc"])
                else:
                    curve = np.asarray(h["multi_log_loss"])
                results["curves"].append(
                    {"dataset": info["name"], "fold": fold, "learning_rate": lr,
                     "best_iteration": int(np.argmin(curve)),
                     "best": float(curve.min()),
                     "at": {str(t): float(curve[t - 1]) for t in (125, 250, 500, 750, 1000,
                                                                  1500, 2000, 3000)}}
                )  # fmt: skip
                save(results)
                print(f"lr={lr:<5} {info['name'][:30]:30s} fold {fold} best {curve.min():.5f}")


# -- report --------------------------------------------------------------------------


def _gmean(xs: list[float]) -> float:
    return float(np.exp(np.mean(np.log(xs)))) if xs else float("nan")


def report() -> None:
    results = load_results()
    err: dict[tuple[str, str], list[float]] = defaultdict(list)
    sec: dict[tuple[str, str], float] = defaultdict(float)
    short = {"regression": "reg", "binary": "bin", "multiclass": "multi"}
    kind = {d: short[v["kind"]] for d, v in results["datasets"].items()}
    for r in results["fits"]:
        err[(r["variant"], r["dataset"])].append(r["error"])
        sec[(r["variant"], r["dataset"])] += r["seconds"]
    family_ref = {"rf": "rf", "boost": "boost_500"}
    for ref, family in (("rf", "rf"), ("boost_500", "boost"), ("boost_auto", "boost")):
        print(f"\nError ratio against {ref} (geometric mean over datasets)")
        print(f"{'variant':26s} {'all':>6s} {'bin':>6s} {'multi':>6s} {'reg':>6s} "
              f"{'W/L':>7s} {'time':>5s}")  # fmt: skip
        for name, (fam, _) in VARIANTS.items():
            if fam != family or name == ref or REFERENCE.get(name, family_ref[fam]) != ref:
                continue
            ds = [d for d in kind if (ref, d) in err and len(err[(name, d)]) == len(err[(ref, d)])]
            if not ds:
                continue
            ratio = {d: np.mean(err[(name, d)]) / np.mean(err[(ref, d)]) for d in ds}
            by = {t: _gmean([ratio[d] for d in ds if kind[d] == t]) for t in ("bin", "multi", "reg")}
            wins = sum(ratio[d] < 0.999 for d in ds)
            losses = sum(ratio[d] > 1.001 for d in ds)
            time_ratio = _gmean([sec[(name, d)] / max(sec[(ref, d)], 1e-3) for d in ds])
            print(f"{name:26s} {_gmean(list(ratio.values())):6.3f} {by['bin']:6.3f} "
                  f"{by['multi']:6.3f} {by['reg']:6.3f} {wins:3d}/{losses:<3d} {time_ratio:5.2f}")  # fmt: skip
    curves: dict[str, dict[float, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in results["curves"]:
        curves[r["dataset"]][r["learning_rate"]].append(r)
    complete = [d for d, c in curves.items() if set(c) == set(LEARNING_RATES)]
    if complete:
        print(f"\nBoosting curves ({len(complete)} datasets), error against 500 trees at 0.08")
        base = {d: np.mean([r["at"]["500"] for r in curves[d][0.08]]) for d in complete}
        for t in ("500", "1000", "2000", "3000"):
            line = f"{t:>5s} trees:"
            for lr in LEARNING_RATES:
                g = _gmean([np.mean([r["at"][t] for r in curves[d][lr]]) / base[d] for d in complete])
                line += f"  lr {lr}: {g:.3f}"
            print(line)
        best = [np.mean([r["best"] for r in curves[d][0.08]]) / base[d] for d in complete]
        print(f"best number of trees at 0.08 (oracle): {_gmean(best):.3f}")
        budget = {d: np.mean([r["best_iteration"] + 1 for r in curves[d][0.04]]) * 0.04
                  for d in complete}  # fmt: skip
        n = {d: results["datasets"][d]["rows"] for d in complete}
        c = np.corrcoef(np.log([n[d] for d in complete]), np.log([budget[d] for d in complete]))
        print(f"correlation of log rows and log(learning rate x best trees): {c[0, 1]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else "")
    parser.add_argument("mode", choices=["fit", "curves", "report"])
    parser.add_argument("variants", nargs="*", help="variants to fit (default: all)")
    parser.add_argument("--only", nargs="*", help="dataset names")
    args = parser.parse_args()
    only = set(args.only) if args.only else None
    if args.mode == "fit":
        run_fits(args.variants or list(VARIANTS), only)
    elif args.mode == "curves":
        run_curves(only)
    else:
        report()


if __name__ == "__main__":
    main()
