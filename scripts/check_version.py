"""Check that the package versions agree, with the changelog and with a release tag.

Usage:
    python scripts/check_version.py           # versions agree, CHANGELOG.md lists them
    python scripts/check_version.py v0.1.0    # ... and equal the tag (release workflow)

The Rust workspace version (also the Python package version, via maturin) and
``js/package.json`` must be equal, and ``CHANGELOG.md`` must have a
``## [X.Y.Z]`` section for that version: a version bump comes with its
changelog entry (``scripts/release_notes.py --draft`` drafts one).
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


def in_changelog(version: str) -> bool:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    return re.search(rf"^## \[{re.escape(version)}\]", text, re.MULTILINE) is not None


def main() -> None:
    if len(sys.argv) > 2:
        raise SystemExit(__doc__)
    found = versions()
    if len(sys.argv) == 2:
        version = sys.argv[1].removeprefix("refs/tags/").removeprefix("v")
        bad = {k: v for k, v in found.items() if v != version}
        if bad:
            raise SystemExit(f"tag {version!r} does not match: {bad}")
    else:
        if len(set(found.values())) != 1:
            raise SystemExit(f"package versions differ: {found}")
        version = next(iter(found.values()))
    if not in_changelog(version):
        raise SystemExit(
            f"CHANGELOG.md has no [{version}] section "
            f"(draft one: python3 scripts/release_notes.py --draft v{version} HEAD)"
        )
    print(f"version {version} OK: {', '.join(found)}, CHANGELOG.md")


if __name__ == "__main__":
    main()
