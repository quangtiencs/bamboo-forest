#!/usr/bin/env bash
# Run `node --test` on js/<test file> from the runfiles (js/BUILD.bazel).
# --preserve-symlinks keeps module URLs in the runfiles, so src/wasm.ts loads the
# wasm module built by Bazel (js/wasm/bamboo_forest.wasm) and not a stale copy.
set -euo pipefail
node="$PWD/$1"
test_file="$2"
cd js
reporters=(--test-reporter=spec --test-reporter-destination=stdout)
if [[ -n "${XML_OUTPUT_FILE:-}" ]]; then
  reporters+=(--test-reporter=junit "--test-reporter-destination=$XML_OUTPUT_FILE")
fi
exec "$node" --preserve-symlinks --preserve-symlinks-main --test "${reporters[@]}" "$test_file"
