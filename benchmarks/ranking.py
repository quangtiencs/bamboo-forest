"""Default-parameter learning-to-rank benchmark on MSLR-WEB10K against other rankers.

Every library runs with its default ranking objective and hyper-parameters (no
tuning, no early stopping), all threads, three seeds. Every test score is computed
by :func:`bamboo_forest.ranking_score`, so all libraries are judged by one
definition of NDCG (gains ``2^y - 1``, a group without gains counts 1).

Datasets (Microsoft Learning to Rank, 136 features, relevance 0..4; Qin & Liu,
"Introducing LETOR 4.0 datasets", 2013), downloaded once into scikit-learn's data
home from the copies that ``catboost.datasets`` reads, checked by MD5:

- ``mslr-10k``: 10 000 training and 10 000 test rows of MSLR-WEB10K;
- ``mslr-web10k``: fold 1 of MSLR-WEB10K (723 412 training rows in 6 000 queries,
  241 521 test rows in 2 000 queries).

Usage::

    .venv/bin/python benchmarks/ranking.py [--quick] [--only NAME ...]

Results go to ``benchmarks/results/ranking.json``. Optional libraries (catboost,
lightgbm, xgboost) are skipped when not installed. On macOS, LightGBM needs an
OpenMP runtime (``brew install libomp``, or ``DYLD_LIBRARY_PATH`` pointing at the
``libomp.dylib`` bundled with scikit-learn).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import tarfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import get_data_home

import bamboo_forest

OUT = Path(__file__).parent / "results" / "ranking.json"
SEEDS = (0, 1, 2)
METRICS = ("ndcg@1", "ndcg@5", "ndcg@10", "map@10")

_STORE = "https://storage.mds.yandex.net/get-devtools-opensource"
# name -> (URL, MD5, training file, test file, separator).
DATASETS: dict[str, tuple[str, str, str, str, str]] = {
    "mslr-10k": (
        f"{_STORE}/250854/msrank_10k.tar.gz",
        "79c5b67397289c4c8b367c1f34629eae",
        "train.csv",
        "test.csv",
        ",",
    ),
    "mslr-web10k": (
        f"{_STORE}/233854/msrank.tar.gz",
        "34fee225d02419adc106581f4eb36f2e",
        "train.tsv",
        "test.tsv",
        "\t",
    ),
}

Split = tuple[np.ndarray, np.ndarray, np.ndarray]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(name: str) -> tuple[Split, Split]:
    """(X, relevance, query id) of the training and test rows, sorted by query."""
    url, md5, train_file, test_file, sep = DATASETS[name]
    home = Path(get_data_home()) / "bamboo_forest" / name
    home.mkdir(parents=True, exist_ok=True)
    if not (home / train_file).exists():
        archive = home / Path(url).name
        if not archive.exists() or _md5(archive) != md5:
            print(f"downloading {url}", flush=True)
            urllib.request.urlretrieve(url, archive)
        if _md5(archive) != md5:
            raise RuntimeError(f"{archive}: MD5 mismatch")
        with tarfile.open(archive) as tar:
            tar.extractall(home, filter="data")
        archive.unlink()

    def read(file: str) -> Split:
        df = pd.read_csv(home / file, sep=sep, header=None, dtype=np.float32)
        df = df.dropna(axis=1, how="all")  # a trailing separator
        df = df.sort_values(1, kind="stable")  # contiguous groups for every library
        y, qid = df[0].to_numpy(np.float64), df[1].to_numpy(np.int64)
        return np.ascontiguousarray(df.iloc[:, 2:].to_numpy()), y, qid

    return read(train_file), read(test_file)


def sizes(qid: np.ndarray) -> np.ndarray:
    """Group sizes of rows sorted by query."""
    return np.diff(np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True]))


def models(seed: int) -> dict[str, Callable[[Split], Callable[[np.ndarray], np.ndarray]]]:
    """name -> fit(train) -> predict: each library's default ranker."""

    def bamboo(loss: str) -> Callable[[Split], Callable[[np.ndarray], np.ndarray]]:
        def fit(d: Split) -> Callable[[np.ndarray], np.ndarray]:
            m = bamboo_forest.BoostRanker(loss, random_state=seed, n_jobs=-1)
            return m.fit(d[0], d[1], d[2]).predict

        return fit

    out = {
        "Bamboo Forest (YetiRank)": bamboo("yetirank"),
        "Bamboo Forest (LambdaMART)": bamboo("lambdarank"),
    }
    if importlib.util.find_spec("catboost"):
        from catboost import CatBoostRanker

        def catboost(d: Split) -> Callable[[np.ndarray], np.ndarray]:
            m = CatBoostRanker(random_seed=seed, verbose=False, allow_writing_files=False)
            return m.fit(d[0], d[1], group_id=d[2]).predict

        out["CatBoost (YetiRank)"] = catboost
    if importlib.util.find_spec("lightgbm"):
        try:
            from lightgbm import LGBMRanker
        except OSError as e:  # no OpenMP runtime
            print(f"lightgbm skipped: {e}")
        else:

            def lightgbm(d: Split) -> Callable[[np.ndarray], np.ndarray]:
                m = LGBMRanker(random_state=seed, verbose=-1)
                return m.fit(d[0], d[1], group=sizes(d[2])).predict

            out["LightGBM (LambdaMART)"] = lightgbm
    if importlib.util.find_spec("xgboost"):
        from xgboost import XGBRanker

        def xgboost(d: Split) -> Callable[[np.ndarray], np.ndarray]:
            m = XGBRanker(random_state=seed)
            return m.fit(d[0], d[1], qid=d[2]).predict

        out["XGBoost (LambdaMART)"] = xgboost
    return out


def versions() -> dict[str, str]:
    out = {"bamboo_forest": bamboo_forest.__version__}
    for m in ("catboost", "lightgbm", "xgboost"):
        try:
            out[m] = importlib.import_module(m).__version__
        except (ImportError, OSError):
            pass
    return out


def machine() -> str:
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        cores = subprocess.run(
            ["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True
        ).stdout.strip()
        return f"{chip}, {cores} cores"
    return f"{platform.processor() or platform.machine()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="one seed, mslr-10k only")
    parser.add_argument("--only", nargs="*", help="dataset names", choices=list(DATASETS))
    args = parser.parse_args()
    names = args.only or (["mslr-10k"] if args.quick else list(DATASETS))
    seeds = SEEDS[:1] if args.quick else SEEDS

    rows: list[dict[str, Any]] = []
    for name in names:
        train, test = load(name)
        print(
            f"{name}: {len(train[1])} training rows in {len(sizes(train[2]))} queries, "
            f"{len(test[1])} test rows in {len(sizes(test[2]))} queries",
            flush=True,
        )
        for seed in seeds:
            for model, fit in models(seed).items():
                t = time.perf_counter()
                predict = fit(train)
                fit_s = time.perf_counter() - t
                score = np.asarray(predict(test[0]), dtype=np.float64)
                scores = {
                    m: bamboo_forest.ranking_score(test[1], score, test[2], m) for m in METRICS
                }
                rows.append(
                    {"dataset": name, "model": model, "seed": seed, "fit_s": fit_s, **scores}
                )
                print(
                    f"  seed {seed} {model:28s} ndcg@10 {scores['ndcg@10']:.4f} "
                    f"ndcg@5 {scores['ndcg@5']:.4f} fit {fit_s:7.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    summary = df.groupby(["dataset", "model"], sort=False).agg(
        {**{m: "mean" for m in METRICS}, "fit_s": "mean"}
    )
    print(summary.round(4).to_string())
    old = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    keep = [r for r in old if r["dataset"] not in names]
    OUT.write_text(
        json.dumps(
            {"machine": machine(), "versions": versions(), "rows": keep + rows}, indent=1
        )
        + "\n"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
