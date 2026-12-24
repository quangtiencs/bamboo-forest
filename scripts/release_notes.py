"""Release notes: the GitHub release of a tag, or a draft of its CHANGELOG.md section.

Usage:
    python scripts/release_notes.py v0.3.0                # GitHub release notes of a tag
    python scripts/release_notes.py --draft v0.4.0 HEAD   # CHANGELOG.md section to edit

``CHANGELOG.md`` is the source of the notes: the GitHub release of ``vX.Y.Z``
carries its ``## [X.Y.Z]`` section under the install commands
(``.github/workflows/release.yml``). ``--draft`` writes a section from the
Conventional Commits since the previous tag, to paste into the changelog and
edit before the release commit: breaking changes first (``!`` or a
``BREAKING CHANGE:`` footer, whatever the type), then features, fixes and
performance changes. Other types (docs, build, ci, ...), release commits and
commits whose scopes are all internal (``ci``, ``bench``, ``agents``) are left
out. A tag without a changelog section gets the drafted list instead.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

from check_commits import HEADER, git

SECTIONS = (("feat", "Added"), ("fix", "Fixed"), ("perf", "Performance"))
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


def changelog_section(version: str) -> str | None:
    """Body of the ``## [version]`` section of CHANGELOG.md, without its heading."""
    path = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
    if not path.exists():
        return None
    body: list[str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## ["):
            if body is not None:
                break
            if line.startswith(f"## [{version}]"):
                body = []
        elif body is not None:
            if re.match(r"^\[[^\]]+\]: ", line):  # link references at the end
                break
            body.append(line)
    return None if body is None else "\n".join(body).strip()


def item(scope: str | None, subject: str) -> str:
    return f"- **{scope}:** {subject}" if scope else f"- {subject}"


def draft(tag: str, rev: str) -> str:
    """A CHANGELOG.md section for ``tag`` from the commits since the previous tag."""
    lines = [f"## [{tag.removeprefix('v')}] - {date.today().isoformat()}"]
    prev = previous_tag(rev)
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
    return "\n".join(lines) + "\n"


def notes(tag: str) -> str:
    """GitHub release notes of ``tag``: install commands, then its changelog section."""
    version = tag.removeprefix("v")
    lines = [
        "```",
        f"pip install {PYPI}=={version}",
        f"npm install {NPM}@{version}",
        "```",
        "",
    ]
    section = changelog_section(version)
    if section is None:
        print(
            f"CHANGELOG.md has no [{version}] section: notes drafted from commits",
            file=sys.stderr,
        )
        section = draft(tag, tag).split("\n", 1)[1].strip()
    lines.append(section)
    prev = previous_tag(tag)
    repo = os.environ.get("GITHUB_REPOSITORY")
    if prev and repo:
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        lines += ["", f"**Full changelog:** {server}/{repo}/compare/{prev}...{tag}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["--draft"] and len(argv) in (2, 3) and argv[1].startswith("v"):
        sys.stdout.write(draft(argv[1], argv[2] if len(argv) == 3 else argv[1]))
    elif len(argv) == 1 and argv[0].startswith("v"):
        sys.stdout.write(notes(argv[0]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
