"""Check that a release tag matches every package version.

Usage: ``python scripts/check_version.py v0.1.0``. The Rust workspace version
(also the Python package version, via maturin) and ``js/package.json`` must
both equal the tag without its leading ``v``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def versions() -> dict[str, str]:
    cargo = (ROOT / "Cargo.toml").read_text()
    section = cargo.split("[workspace.package]", 1)[1]
    match = re.search(r'^version\s*=\s*"([^"]+)"', section, re.MULTILINE)
    if match is None:
        raise SystemExit("no version in [workspace.package] of Cargo.toml")
    npm = json.loads((ROOT / "js" / "package.json").read_text())["version"]
    return {"Cargo.toml (Python wheel)": match.group(1), "js/package.json": npm}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tag = sys.argv[1].removeprefix("refs/tags/").removeprefix("v")
    found = versions()
    bad = {k: v for k, v in found.items() if v != tag}
    if bad:
        raise SystemExit(f"tag {tag!r} does not match: {bad}")
    print(f"version {tag} OK: {', '.join(found)}")


if __name__ == "__main__":
    main()
