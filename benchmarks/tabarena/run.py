"""Bamboo Forest's defaults on TabArena-Lite, placed on the full TabArena leaderboard.

TabArena-Lite (https://tabarena.ai) is the first split of the 51 TabArena
datasets (38 classification, 13 regression). TabArena fits each model with
8-fold bagging and scores it by ``1 - AUC`` (binary), log loss (multiclass)
or RMSE (regression); Elo is calibrated so that scikit-learn's random forest
is 1000. The other methods' results are TabArena's own, from other hardware
(their times are not comparable with ours).

Run on request through Bazel, which reuses the result while the library and
these files are unchanged::

    make tabarena    # bazel build //benchmarks/tabarena:results, then copy

Usage (the environment of ``requirements.txt``, ``bamboo_forest`` importable)::

    python benchmarks/tabarena/run.py OUT.json [--work DIR] [--only DATASET ...]
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import bamboo_forest
from wrappers import MODELS
from tabarena.contexts import TabArenaContext
from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.utils.config_utils import ConfigGenerator

# Columns of TabArena's website table kept in the results, with their names.
COLUMNS = {
    "#": "position",
    "Model": "method",
    "Elo [⬆️]": "elo",
    "Score [⬆️]": "score",
    "Rank [⬇️]": "mean_rank",
    "Improvability (%) [⬇️]": "improvability",
    "Hardware": "hardware",
}


def _value(v: Any) -> Any:
    if isinstance(v, float):
        return None if math.isnan(v) else float(f"{v:.6g}")
    return v


def _row(rec: dict[str, Any]) -> dict[str, Any]:
    row = {name: _value(rec[col]) for col, name in COLUMNS.items()}
    # TabArena names a new method by its key and cannot tell its hardware.
    ours = next((m for m in MODELS if row["method"].startswith(m.ag_key + " ")), None)
    if ours is not None:
        row["method"] = ours.label + row["method"][len(ours.ag_key) :]
        row["hardware"] = "CPU"
    # "+200/-129" -> the bounds of the 95% interval.
    m = re.fullmatch(r"\+(\d+(?:\.\d+)?)/-(\d+(?:\.\d+)?)", str(rec.get("Elo 95% CI", "")))
    row["elo_low"] = row["elo"] - float(m[2]) if m else None
    row["elo_high"] = row["elo"] + float(m[1]) if m else None
    row["bamboo_forest"] = ours is not None
    return row


def run(work: Path, only: list[str] | None) -> list[dict[str, Any]]:
    configs = [
        (ConfigGenerator(model_cls=m, manual_configs=[{}], search_space={}), 0) for m in MODELS
    ]
    experiments = TabArenaV0pt1ExperimentBundle(models=configs).build_experiments()
    context = TabArenaContext()
    context.build_and_run_jobs(
        experiments,
        expname=str(work / "experiments"),
        subset="lite",
        build_kwargs={"dataset_names": only} if only else {},
        new_result_prefix="",
        debug_mode=True,
    )
    leaderboard = context.compare(output_dir=work / "eval")
    web = context.leaderboard_to_website_format(leaderboard=leaderboard)
    return [_row(r) for r in web.to_dict("records")]


def processor() -> str:
    """Name of the CPU (macOS and Linux), else the platform's architecture."""
    try:
        if platform.system() == "Darwin":
            # Bazel runs the genrule without /usr/sbin on its PATH.
            sysctl = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
            out = subprocess.run(sysctl, capture_output=True)
            return out.stdout.decode().strip() or platform.machine()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def save(rows: list[dict[str, Any]], out: Path, seconds: float) -> None:
    meta = {
        "protocol": __doc__.split("\n\n")[1].replace("\n", " ") if __doc__ else "",
        "machine": f"{platform.machine()} {platform.system()}",
        "processor": processor(),
        "cpus": os.cpu_count(),
        "bamboo_forest": bamboo_forest.__version__,
        "date": datetime.date.today().isoformat(),
        "seconds": round(seconds),
    }
    lines = ",\n  ".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    out.write_text(
        f'{{\n "meta": {json.dumps(meta)},\n "leaderboard": [\n  {lines}\n ]\n}}\n',
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("out", type=Path)
    parser.add_argument("--work", type=Path, help="experiment cache (default: a temporary directory)")
    parser.add_argument("--only", nargs="*", help="dataset names (a partial run)")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.work:
        rows = run(args.work, args.only)
    else:
        with tempfile.TemporaryDirectory() as work:
            rows = run(Path(work), args.only)
    save(rows, args.out, time.perf_counter() - start)
    for r in rows:
        if r["bamboo_forest"]:
            print(f"{r['method']}: Elo {r['elo']:.0f}, #{r['position']}")


if __name__ == "__main__":
    main()
