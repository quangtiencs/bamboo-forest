"""Run scripts/interop_check.py under `bazel test` (//scripts:interop_check).

The script finds the repository from its own resolved path and writes a helper
next to js/src, so it runs from a private copy of the files it uses (its runfiles
are symlinks into the source tree), with the Bazel-built wasm module and Node.js.

Usage: interop_test.py <node binary> <file>... (paths relative to the runfiles root)
"""

import os
import runpy
import shutil
import sys
from pathlib import Path


def main() -> None:
    """Copy the files, put node on PATH and run the check."""
    node, *files = sys.argv[1:]
    root = Path(os.environ["TEST_TMPDIR"]) / "repo"
    for rel in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, root / rel)  # follows the runfiles symlink
    os.environ["PATH"] = f"{Path(node).resolve().parent}{os.pathsep}{os.environ['PATH']}"
    script = root / "scripts" / "interop_check.py"
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
