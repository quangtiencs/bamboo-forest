"""Causal and survival forests against EconML and scikit-survival.

Causal forests, on the simulations of Wager & Athey (JASA 2018): ten uniform
covariates, the effect ``τ(x) = ς(x1) ς(x2)`` with
``ς(u) = 1 + 1 / (1 + exp(-20 (u - 1/3)))``, a binary treatment either randomized
(``e = 0.5``) or confounded (``e(x) = (1 + B(x3)) / 4`` with ``B`` the Beta(2, 4)
CDF, and a prognostic term ``m(x) = 2 x3 - 1``), unit normal noise. Every library
grows 2000 trees and keeps its other defaults; EconML's ``CausalForestDML`` gets
random forests (500 trees, leaves of at least 5 rows) as nuisance models, the
same kind of model Bamboo Forest's ``CausalForest`` uses inside. Scores on 2000
test points: the root mean squared error of the effects, the coverage and the
width of 95% confidence intervals, and the error and coverage of the average
treatment effect.

Survival forests, on the real datasets shipped with scikit-survival (breast
cancer (GBSG2), heart attacks (WHAS500), lung cancer (veterans), serum free light
chains (flchain, with missing values) and AIDS trials (ACTG 320)), five random
75 / 25 splits each. Both libraries grow 500 trees and keep their other defaults;
scikit-survival's ``RandomSurvivalForest`` gets one-hot categories (and median
imputation of missing values). Scores: Harrell's concordance
index of each library's risk score (minus the restricted mean survival time for
Bamboo Forest, the summed cumulative hazard for scikit-survival) and the
integrated Brier score of the survival curves (lower is better) between the 10th
and 80th percentiles of the test event times.

Usage::

    python benchmarks/causal_survival.py [--quick] [--only causal|survival]

EconML and scikit-survival are benchmark-only dependencies (install them in a
separate environment if their scikit-learn pins differ from the project's).
Results go to ``benchmarks/results/causal_survival.json``;
``docs/algorithms/causal.rst`` and ``docs/algorithms/survival.rst`` quote them.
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

import bamboo_forest

OUT = Path(__file__).parent / "results" / "causal_survival.json"


# -- causal forests -------------------------------------------------------------------


def _sigma(u: np.ndarray) -> np.ndarray:
    return 1.0 + 1.0 / (1.0 + np.exp(-20.0 * (u - 1.0 / 3.0)))


def _beta24_cdf(u: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - u) ** 5 - 5.0 * u * (1.0 - u) ** 4


def simulate(n: int, setting: str, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Covariates, outcomes, treatments and true effects."""
    x = rng.uniform(size=(n, 10))
    tau = _sigma(x[:, 0]) * _sigma(x[:, 1])
    if setting == "randomized":
        e, m = np.full(n, 0.5), np.zeros(n)
    else:
        e, m = 0.25 * (1.0 + _beta24_cdf(x[:, 2])), 2.0 * x[:, 2] - 1.0
    w = (rng.uniform(size=n) < e).astype(float)
    y = m + (w - e) * tau + rng.normal(size=n)
    return x, y, w, tau


def fit_bamboo(x: np.ndarray, y: np.ndarray, w: np.ndarray, x_test: np.ndarray) -> dict[str, Any]:
    cf = bamboo_forest.CausalForest(n_estimators=2000, random_state=0).fit(x, y, w)
    est, std = cf.predict(x_test, return_std=True)
    ate, se = cf.average_treatment_effect()
    return {"est": est, "lo": est - 1.96 * std, "hi": est + 1.96 * std, "ate": (ate, ate - 1.96 * se, ate + 1.96 * se)}


def fit_econml(x: np.ndarray, y: np.ndarray, w: np.ndarray, x_test: np.ndarray) -> dict[str, Any]:
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cf = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=0),
        model_t=RandomForestClassifier(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=0),
        discrete_treatment=True,
        n_estimators=2000,
        n_jobs=-1,
        random_state=0,
    ).fit(y, w, X=x)
    est = cf.effect(x_test)
    lo, hi = cf.effect_interval(x_test, alpha=0.05)
    ate = float(cf.ate(x))
    ate_lo, ate_hi = cf.ate_interval(x, alpha=0.05)
    return {"est": est, "lo": lo, "hi": hi, "ate": (ate, float(ate_lo), float(ate_hi))}


def causal(quick: bool) -> list[dict[str, Any]]:
    rows = []
    sizes = (2000,) if quick else (2000, 8000)
    seeds = (0,) if quick else (0, 1, 2)
    libraries = {"bamboo_forest": fit_bamboo, "econml": fit_econml}
    for setting in ("randomized", "confounded"):
        for n in sizes:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                x, y, w, tau_train = simulate(n, setting, rng)
                x_test, _, _, tau = simulate(2000, setting, rng)
                ate_true = float(tau_train.mean())
                for lib, fit in libraries.items():
                    start = time.perf_counter()
                    out = fit(x, y, w, x_test)
                    seconds = time.perf_counter() - start
                    ate, ate_lo, ate_hi = out["ate"]
                    row = {
                        "setting": setting,
                        "n": n,
                        "seed": seed,
                        "library": lib,
                        "rmse": float(np.sqrt(np.mean((out["est"] - tau) ** 2))),
                        "coverage": float(np.mean((tau >= out["lo"]) & (tau <= out["hi"]))),
                        "width": float(np.mean(out["hi"] - out["lo"])),
                        "ate_error": abs(ate - ate_true),
                        "ate_covered": bool(ate_lo <= ate_true <= ate_hi),
                        "seconds": seconds,
                    }
                    rows.append(row)
                    print(json.dumps(row))
    return rows


# -- survival forests -----------------------------------------------------------------


def _datasets() -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]]:
    from sksurv.datasets import (
        load_aids,
        load_flchain,
        load_gbsg2,
        load_veterans_lung_cancer,
        load_whas500,
    )

    out = {}
    for name, load in (
        ("gbsg2", load_gbsg2),
        ("whas500", load_whas500),
        ("veterans", load_veterans_lung_cancer),
        ("flchain", load_flchain),
        ("aids", load_aids),
    ):
        x, y = load()
        event, time_ = y.dtype.names
        out[name] = (x, np.asarray(y[time_], dtype=float), np.asarray(y[event], dtype=bool))
    return out


def _surv(time_: np.ndarray, event: np.ndarray) -> np.ndarray:
    from sksurv.util import Surv

    return Surv.from_arrays(event=event, time=time_)


def survival(quick: bool) -> list[dict[str, Any]]:
    from sklearn.model_selection import train_test_split
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import integrated_brier_score

    rows = []
    seeds = (0,) if quick else (0, 1, 2, 3, 4)
    for name, (x, t, e) in _datasets().items():
        dummies = pd.get_dummies(x, dtype=float)
        for seed in seeds:
            idx_tr, idx_te = train_test_split(np.arange(len(t)), test_size=0.25, random_state=seed, stratify=e)
            t_tr, e_tr, t_te, e_te = t[idx_tr], e[idx_tr], t[idx_te], e[idx_te]
            test_events = t_te[e_te]
            grid = np.unique(np.quantile(test_events, np.linspace(0.1, 0.8, 30)))
            grid = grid[(grid > t_tr[e_tr].min()) & (grid < t_te.max())]
            y_tr, y_te = _surv(t_tr, e_tr), _surv(t_te, e_te)
            # The Brier score weights rows by the censoring distribution of the
            # training rows, defined up to their longest duration.
            inside = t_te < t_tr.max()

            start = time.perf_counter()
            sf = bamboo_forest.SurvivalForest(n_estimators=500, random_state=seed)
            sf.fit(x.iloc[idx_tr], t_tr, censored=~e_tr)
            risk = -sf.predict(x.iloc[idx_te])
            curves = sf.predict_survival(x.iloc[idx_te], grid)
            seconds = time.perf_counter() - start
            rows.append(_score(name, seed, "bamboo_forest", t_te, e_te, risk, curves, y_tr, y_te, grid, inside, seconds))

            d_tr, d_te = dummies.iloc[idx_tr], dummies.iloc[idx_te]
            if d_tr.isna().any().any():
                medians = d_tr.median()
                d_tr, d_te = d_tr.fillna(medians), d_te.fillna(medians)
            start = time.perf_counter()
            rsf = RandomSurvivalForest(n_estimators=500, n_jobs=-1, random_state=seed).fit(d_tr, y_tr)
            risk = rsf.predict(d_te)
            fns = rsf.predict_survival_function(d_te)
            curves = np.vstack([fn(grid) for fn in fns])
            seconds = time.perf_counter() - start
            rows.append(_score(name, seed, "scikit-survival", t_te, e_te, risk, curves, y_tr, y_te, grid, inside, seconds))
    return rows


def _score(name, seed, lib, t_te, e_te, risk, curves, y_tr, y_te, grid, inside, seconds) -> dict[str, Any]:
    from sksurv.metrics import integrated_brier_score

    row = {
        "dataset": name,
        "seed": seed,
        "library": lib,
        "c_index": bamboo_forest.concordance_index(t_te, risk, e_te),
        "ibs": float(integrated_brier_score(y_tr, y_te[inside], curves[inside], grid)),
        "seconds": seconds,
    }
    print(json.dumps(row))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="one seed, small sizes")
    parser.add_argument("--only", choices=("causal", "survival"))
    args = parser.parse_args()
    # Each section replaces its own results in the file, so one can be rerun alone.
    results: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}
    results["machine"] = {"platform": platform.platform(), "processor": platform.processor()}
    results.setdefault("versions", {})["bamboo_forest"] = bamboo_forest.__version__

    def write() -> None:
        if not args.quick:
            OUT.write_text(json.dumps(results, indent=1) + "\n")
            print(f"wrote {OUT}")

    if args.only in (None, "causal"):
        import econml

        results["versions"]["econml"] = econml.__version__
        results["causal"] = causal(args.quick)
        write()
    if args.only in (None, "survival"):
        import sksurv

        results["versions"]["scikit-survival"] = sksurv.__version__
        results["survival"] = survival(args.quick)
        write()


if __name__ == "__main__":
    main()
