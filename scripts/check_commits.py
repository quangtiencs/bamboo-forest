"""Check commit messages against the Conventional Commits rules of AGENTS.md.

Usage:
    python scripts/check_commits.py                  # commits of HEAD
    python scripts/check_commits.py A..B             # a revision range
    python scripts/check_commits.py --message FILE   # one message (commit-msg hook)

Commits that are ancestors of ``BASELINE`` (written before the convention was
adopted) and merge commits are skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Last commit before the convention: older history is not checked.
BASELINE = "58bebf304ec492a44864d9844bdb965966f40de6"

TYPES = (
    "feat",
    "fix",
    "perf",
    "refactor",
    "docs",
    "test",
    "build",
    "ci",
    "chore",
    "revert",
)
SCOPES = (
    "core",
    "data",
    "binning",
    "tree",
    "forest",
    "boost",
    "probreg",
    "causal",
    "survival",
    "density",
    "isolation",
    "embedding",
    "encoding",
    "geo",
    "shap",
    "onnx",
    "io",
    "params",
    "python",
    "js",
    "wasm",
    "docs",
    "bench",
    "ci",
    "release",
    "deps",
    "agents",
    "spark",
    "dask",
    "ray",
    "bazel",
)
MAX_HEADER = 72

HEADER = re.compile(
    rf"^(?P<type>{'|'.join(TYPES)})"
    rf"(?:\((?P<scope>[a-z0-9-]+(?:,[a-z0-9-]+)*)\))?"
    r"(?P<breaking>!)?: (?P<subject>.+)$"
)


def problems(message: str) -> list[str]:
    """Rule violations of one commit message (empty when it conforms)."""
    lines = [ln for ln in message.splitlines() if not ln.startswith("#")]
    header = lines[0] if lines else ""
    m = HEADER.match(header)
    if m is None:
        expected = "'<type>(<scope>)!: <description>'"
        return [f"header {header!r} is not {expected} with type in {', '.join(TYPES)}"]
    out = []
    if len(header) > MAX_HEADER:
        out.append(f"header is {len(header)} characters (max {MAX_HEADER})")
    for scope in (m["scope"] or "").split(","):
        if scope and scope not in SCOPES:
            out.append(f"unknown scope {scope!r} (allowed: {', '.join(SCOPES)})")
    subject = m["subject"]
    if subject[0].isupper() and not subject.split()[0].isupper():
        out.append("description must start in lowercase (acronyms excepted)")
    if subject.endswith("."):
        out.append("description must not end with a period")
    if len(lines) > 1 and lines[1].strip():
        out.append("leave a blank line between the header and the body")
    return out


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def commits(rev_range: str) -> list[str]:
    """Non-merge commits of the range that are not ancestors of the baseline."""
    try:
        git("cat-file", "-e", f"{BASELINE}^{{commit}}")
        exclude = ["--not", BASELINE]
    except subprocess.CalledProcessError:  # shallow clone without the baseline
        exclude = []
    args = ["rev-list", "--no-merges", *rev_range.split(), *exclude]
    return git(*args).split()


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["--message"] and len(argv) == 2:
        found = problems(Path(argv[1]).read_text(encoding="utf-8"))
        for p in found:
            print(f"commit message: {p}", file=sys.stderr)
        if found:
            print("see 'Commit messages' in AGENTS.md", file=sys.stderr)
        sys.exit(1 if found else 0)
    rev_range = argv[0] if argv else "HEAD"
    failed = 0
    for sha in commits(rev_range):
        for p in problems(git("log", "-1", "--format=%B", sha)):
            print(f"{sha[:10]}: {p}", file=sys.stderr)
            failed += 1
    if failed:
        print("see 'Commit messages' in AGENTS.md", file=sys.stderr)
        sys.exit(1)
    print("commit messages OK")


if __name__ == "__main__":
    main()
