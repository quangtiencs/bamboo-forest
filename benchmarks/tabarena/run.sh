#!/usr/bin/env bash
# Action of //benchmarks/tabarena:results: runs run.py on the package Bazel built.
#
#   run.sh OUT.json RUN_PY REQUIREMENTS PACKAGE_FILES...
#
# The environment (TabArena pins AutoGluon to a git commit and pulls torch) is
# not a Bazel dependency: `make tabarena` syncs it from REQUIREMENTS into
# ~/.cache/bamboo_forest/tabarena-venv and leaves a copy of REQUIREMENTS there,
# which must match the one this action sees.
set -euo pipefail

out=$1
run_py=$2
requirements=$3
shift 3

# Actions see no HOME (--incompatible_strict_action_env): take the user's.
HOME=$(cd ~ && pwd)
export HOME
venv=$HOME/.cache/bamboo_forest/tabarena-venv
if ! cmp -s "$requirements" "$venv/requirements.txt"; then
  echo "$venv is missing or out of date: run make tabarena" >&2
  exit 1
fi

# The package as it is imported: python/bamboo_forest/... from the source tree
# and the extension from bazel-out, gathered under one directory.
pkg=$(mktemp -d)
trap 'rm -rf "$pkg"' EXIT
for f in "$@"; do
  rel=${f#*python/}
  mkdir -p "$pkg/$(dirname "$rel")"
  cp "$f" "$pkg/$rel"
done

PYTHONPATH=$pkg "$venv/bin/python" "$run_py" "$out"
