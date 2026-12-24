"""Release notes for a version tag, from the Conventional Commits since the previous tag.

Usage:
    python scripts/release_notes.py v0.3.0            # notes of an existing tag
    python scripts/release_notes.py v0.3.0 HEAD       # notes of HEAD, to be tagged v0.3.0

Features, fixes and performance changes are listed under their own headings,
breaking changes first (``!`` or a ``BREAKING CHANGE:`` footer, whatever the
type). Other types (docs, build, ci, ...), release commits and commits whose
scopes are all internal (``ci``, ``bench``, ``agents``) are left out. The first
tag has nothing to compare with: its notes only say so. The
release workflow (``.github/workflows/release.yml``) gives the output to
``gh release create``; edit the release on GitHub to add prose.
"""

from __future__ import annotations

import os
import subprocess
import sys

from check_commits import HEADER, git

SECTIONS = (("feat", "Features"), ("fix", "Fixes"), ("perf", "Performance"))
PYPI = "bamboo_forest"
NPM = "bamboo_forest"
INTERNAL = {"ci", "bench", "agents"}


def previous_tag(rev: str) -> str | None:
    """The latest ``v*`` tag reachable from the parent of ``rev``."""
    try:
        out = git("describe", "--tags", "--abbrev=0", "--match", "v*", f"{rev}^")
    except subprocess.CalledProcessError:  # first release (or a shallow clone)
        return None
    return out.strip() or None


def entries(rev_range: str) -> list[tuple[str, str | None, str, bool]]:
    """(type, scope, description, breaking) of the range's commits, oldest first."""
    sep, end = "\x1f", "\x1e"
    log = git("log", "--reverse", "--no-merges", f"--format=%s{sep}%b{end}", rev_range)
    out = []
    for record in log.split(end):
        if not record.strip():
            continue
        header, _, body = record.strip("\n").partition(sep)
        m = HEADER.match(header)
        if m is None:
            continue
        scopes = set((m["scope"] or "").split(",")) - {""}
        if "release" in scopes or (scopes and scopes <= INTERNAL):
            continue
        breaking = bool(m["breaking"]) or any(
            line.startswith(("BREAKING CHANGE:", "BREAKING-CHANGE:"))
            for line in body.splitlines()
        )
        out.append((m["type"], m["scope"], m["subject"], breaking))
    return out


def notes(tag: str, rev: str) -> str:
    version = tag.removeprefix("v")
    prev = previous_tag(rev)

    def item(scope: str | None, subject: str) -> str:
        return f"- **{scope}:** {subject}" if scope else f"- {subject}"

    lines = [
        "```",
        f"pip install {PYPI}=={version}",
        f"npm install {NPM}@{version}",
        "```",
    ]
    if prev is None:
        return "\n".join([*lines, "", "First release of Bamboo Forest."]) + "\n"
    found = entries(f"{prev}..{rev}")
    breaking = [item(s, d) for _, s, d, b in found if b]
    if breaking:
        lines += ["", "### Breaking changes", "", *breaking]
    for kind, title in SECTIONS:
        listed = [item(s, d) for t, s, d, b in found if t == kind and not b]
        if listed:
            lines += ["", f"### {title}", "", *listed]
    if not breaking and not any(t in dict(SECTIONS) for t, *_ in found):
        lines += ["", "Maintenance release: no feature, fix or performance change."]
    repo = os.environ.get("GITHUB_REPOSITORY")
    if repo:
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        lines += ["", f"**Full changelog:** {server}/{repo}/compare/{prev}...{tag}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) not in (1, 2) or not argv[0].startswith("v"):
        sys.exit(__doc__)
    sys.stdout.write(notes(argv[0], argv[1] if len(argv) == 2 else argv[0]))


if __name__ == "__main__":
    main()
