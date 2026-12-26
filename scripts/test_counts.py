"""Count the test cases of the last `bazel test` run, per suite and outcome.

Reads bazel-testlogs/: the JUnit reports of pytest and `node --test`, and the
libtest summaries of the Rust tests. Run after `make test`:

    python3 scripts/test_counts.py            # a table per suite
    python3 scripts/test_counts.py --ids      # also every pytest / node test id

A target served from the cache keeps the logs of the run that produced them, so
the counts always cover every test target.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBTEST = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored")


def _junit(xml: Path) -> list[tuple[str, str]]:
    cases = []
    for case in ET.parse(xml).iter("testcase"):
        outcome = "passed"
        for child in case:
            if child.tag in ("skipped", "failure", "error"):
                outcome = child.tag
                if child.tag == "skipped" and (child.get("type") or "").endswith("xfail"):
                    outcome = "xfailed"
        cases.append((f"{case.get('classname')}::{case.get('name')}", outcome))
    return cases


def main() -> int:
    """Print the counts; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", action="store_true", help="print every test id and outcome")
    parser.add_argument("--testlogs", type=Path, default=ROOT / "bazel-testlogs")
    args = parser.parse_args()
    if not args.testlogs.is_dir():
        sys.exit(f"{args.testlogs} not found: run `make test` first")

    suites: dict[str, Counter[str]] = {}
    ids: list[tuple[str, str]] = []
    for log in sorted(args.testlogs.rglob("test.log")):
        target = "//" + str(log.parent.relative_to(args.testlogs)).replace("/", ":", 1)
        package = target.split(":")[0]
        text = log.read_text(errors="replace")
        counts = suites.setdefault(package, Counter())
        results = LIBTEST.findall(text)
        if results:  # Rust: libtest prints one summary per test binary
            for passed, failed, ignored in results:
                counts.update(passed=int(passed), failed=int(failed), ignored=int(ignored))
            continue
        xml = log.with_name("test.xml")
        cases = _junit(xml) if xml.is_file() else []
        counts.update(outcome for _, outcome in cases)
        ids.extend(cases)

    if args.ids:
        for test_id, outcome in sorted(ids):
            print(f"{outcome:8s} {test_id}")
    total: Counter[str] = Counter()
    for package, counts in sorted(suites.items()):
        total.update(counts)
        print(f"{package:32s} {sum(counts.values()):6d}  {dict(sorted(counts.items()))}")
    print(f"{'total':32s} {sum(total.values()):6d}  {dict(sorted(total.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
