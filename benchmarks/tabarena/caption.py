"""Caption of the TabArena chart in the READMEs, from benchmarks/results/tabarena.json.

``make tabarena`` runs it after a run; ``python/tests/test_docs_consistency.py``
checks that the READMEs carry the caption of the stored results.

Usage::

    python benchmarks/tabarena/caption.py [--check]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results" / "tabarena.json"
READMES = (ROOT / "README.md", ROOT / "js" / "README.md")
# The caption line, right under the chart.
LINE = re.compile(r'^<p align="center"><sub>TabArena-Lite run on .*</sub></p>$', re.M)


def caption(meta: dict) -> str:
    """The caption line of a run's metadata."""
    minutes = round(meta["seconds"] / 60)
    return (
        f'<p align="center"><sub>TabArena-Lite run on {meta["date"]} with Bamboo Forest '
        f"{meta['bamboo_forest']}, {minutes} minutes on {meta['processor']} "
        f"({meta['cpus']} cores)</sub></p>"
    )


def expected() -> str:
    return caption(json.loads(RESULTS.read_text(encoding="utf-8"))["meta"])


def main() -> int:
    line = expected()
    stale = []
    for readme in READMES:
        text = readme.read_text(encoding="utf-8")
        found = LINE.findall(text)
        if len(found) != 1:
            print(f"{readme}: expected one TabArena caption line, found {len(found)}")
            return 1
        if found[0] != line:
            stale.append(readme)
            if "--check" not in sys.argv:
                readme.write_text(LINE.sub(line, text), encoding="utf-8")
    if stale and "--check" in sys.argv:
        print(f"stale TabArena caption in {', '.join(map(str, stale))}: run make tabarena")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
