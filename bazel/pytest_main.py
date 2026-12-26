"""Run one file of python/tests with pytest under `bazel test` (bazel/pytest.bzl).

pytest runs from python/ in the runfiles, so it reads the same configuration
(python/pyproject.toml, tests/conftest.py) as `make test-python`. The JUnit
report goes where Bazel reads test results.
"""

import os
import sys
from pathlib import Path

import pytest


class _Skips:
    """Counts skipped collections: a file skipped as a whole collects no test."""

    def __init__(self) -> None:
        self.count = 0

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.count += 1


def main() -> int:
    """Run pytest; return its exit code."""
    runfiles = Path(os.environ["TEST_SRCDIR"]) / os.environ["TEST_WORKSPACE"]
    os.chdir(runfiles / "python")
    # The launcher keeps the script's folder off sys.path; scripts the tests start
    # (python/tests/test_examples.py) expect a plain interpreter.
    os.environ.pop("PYTHONSAFEPATH", None)
    args = [*sys.argv[1:], "-p", "no:cacheprovider"]
    if xml := os.environ.get("XML_OUTPUT_FILE"):
        args.append(f"--junitxml={xml}")
    skips = _Skips()
    code = pytest.main(args, plugins=[skips])
    # `pytest tests/` passes when a module skips itself (test_spark.py without
    # Java); alone, that module "collects no tests" (exit code 5).
    if code == pytest.ExitCode.NO_TESTS_COLLECTED and skips.count:
        return 0
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
