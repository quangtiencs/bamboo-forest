"""Every feature script in examples/features/ runs and writes its README figure.

The application scripts (examples/applications/, real datasets) run when the
documentation is built (`make docs`, sphinx-gallery).
"""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "features"
SCRIPTS = sorted(EXAMPLES.glob("plot_*.py"))


def test_gallery_has_scripts() -> None:
    assert len(SCRIPTS) >= 8


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_runs(script: Path, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    run = subprocess.run(
        [sys.executable, script.name, str(tmp_path)], cwd=EXAMPLES, capture_output=True, text=True
    )
    if run.returncode != 0 and ("URLError" in run.stderr or "HTTPError" in run.stderr):
        pytest.skip(f"dataset download failed: {run.stderr.splitlines()[-1]}")
    assert run.returncode == 0, run.stderr
    figures = list(tmp_path.glob("*.png"))
    assert figures
    assert all(f.stat().st_size > 10_000 for f in figures)
