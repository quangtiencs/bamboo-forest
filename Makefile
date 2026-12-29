# Bamboo Forest — single entry point for every development task. See AGENTS.md.
SHELL := /bin/bash
.DEFAULT_GOAL := help

VENV      := .venv
PY        := $(VENV)/bin/python
UV        ?= uv
NPM       ?= npm
WASM_TGT  := wasm32-unknown-unknown
WASM_OUT  := target/$(WASM_TGT)/wasm/bamboo_forest_wasm.wasm
PYDIR     := python
JSDIR     := js
# Bazel builds and tests every target, cached locally (.bazelrc, ADR-41).
# `bazel` should be bazelisk, which runs the version pinned in .bazelversion.
BAZEL     ?= bazel
BAZELFLAGS ?=
# Environment of the TabArena benchmark (benchmarks/tabarena/requirements.txt).
TABARENA_VENV := $(HOME)/.cache/bamboo_forest/tabarena-venv

.PHONY: help setup dev wasm build fmt fmt-check lint typecheck test test-rust test-python test-js \
        test-interop test-release test-counts docs docs-check check bench tabarena gallery dist clean commits versions hooks lock

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

setup: ## Create .venv, install dev tools, wasm target and npm deps
	$(UV) venv --python 3.12 $(VENV)
	$(UV) pip install --python $(PY) maturin ruff ty pytest numpy pandas polars scikit-learn scipy shapely sphinx onnx onnxruntime matplotlib pyspark pyarrow "dask[distributed,dataframe]" "ray[data]" pydata-sphinx-theme sphinx-gallery sphinx-design
	rustup target add $(WASM_TGT)
	cd $(JSDIR) && $(NPM) install

dev: ## Build the Python extension in place (release)
	cd $(PYDIR) && VIRTUAL_ENV=$(abspath $(VENV)) ../$(VENV)/bin/maturin develop --release -q

wasm: ## Build the WebAssembly module into js/wasm/
	cargo build -p bamboo_forest_wasm --target $(WASM_TGT) --profile wasm
	mkdir -p $(JSDIR)/wasm && cp $(WASM_OUT) $(JSDIR)/wasm/bamboo_forest.wasm

build: dev wasm ## Build every artifact (Python extension, wasm, JS dist)
	cd $(JSDIR) && $(NPM) run build --silent

fmt: ## Format Rust, Python and TypeScript
	cargo fmt --all
	cd $(PYDIR) && ../$(VENV)/bin/ruff format . ../examples && ../$(VENV)/bin/ruff check --fix -q . ../examples
	cd $(JSDIR) && npx biome format --write .
	cd $(PYDIR) && ../$(JSDIR)/node_modules/.bin/biome format --write bamboo_forest/_static

fmt-check: ## Check formatting
	cargo fmt --all -- --check
	cd $(PYDIR) && ../$(VENV)/bin/ruff format --check . ../examples
	cd $(JSDIR) && npx biome format .
	cd $(PYDIR) && ../$(JSDIR)/node_modules/.bin/biome format bamboo_forest/_static

lint: commits versions ## clippy -D warnings, ruff, biome, commit messages, versions
	$(BAZEL) build $(BAZELFLAGS) --config=lint //crates/...
	$(BAZEL) build $(BAZELFLAGS) --config=lint --platforms=//bazel:wasm32 //crates/bamboo_forest_wasm:bamboo_forest_wasm_cdylib
	cd $(PYDIR) && ../$(VENV)/bin/ruff check . ../examples
	cd $(JSDIR) && npx biome lint .
	cd $(PYDIR) && ../$(JSDIR)/node_modules/.bin/biome lint bamboo_forest/_static

commits: ## Commit messages follow Conventional Commits (AGENTS.md)
	python3 scripts/check_commits.py

versions: ## Package versions agree and CHANGELOG.md has their section
	python3 scripts/check_version.py

hooks: ## Check commit messages when committing (git commit-msg hook)
	git config core.hooksPath scripts/hooks

typecheck: ## ty (Python) and tsc (TypeScript)
	cd $(PYDIR) && ../$(VENV)/bin/ty check
	cd $(JSDIR) && npx tsc --noEmit

test-rust: ## Rust tests (-c opt: some tests train real models)
	$(BAZEL) test $(BAZELFLAGS) //crates/...  # the PyO3 crate is tested by pytest

test-python: ## pytest (includes doctests), one cached target per test file
	$(BAZEL) test $(BAZELFLAGS) //python/...

test-js: ## node --test on the Bazel-built wasm module
	$(BAZEL) test $(BAZELFLAGS) //js/...

test-interop: ## A model saved from Python is loaded and used from JS
	$(BAZEL) test $(BAZELFLAGS) //scripts:interop_check

test: ## All test suites (unchanged targets come from the cache), then their counts
	$(BAZEL) test $(BAZELFLAGS) //...
	python3 scripts/test_counts.py

test-release: ## All test suites on release-profile binaries (thin LTO, one codegen unit)
	$(BAZEL) test $(BAZELFLAGS) --config=release //...
	python3 scripts/test_counts.py

test-counts: ## Test cases per suite and outcome of the last `make test`
	python3 scripts/test_counts.py

docs: dev ## Build Sphinx docs (warnings are errors) and run doc examples
	$(VENV)/bin/sphinx-build -W --keep-going -b html docs docs/_build/html
	$(VENV)/bin/sphinx-build -W --keep-going -b doctest -D sphinx_gallery_conf.plot_gallery=0 docs docs/_build/doctest

check: fmt-check lint typecheck test docs ## Everything CI runs

lock: ## Re-lock the Python test dependencies of Bazel (python/requirements.in)
	$(UV) pip compile $(PYDIR)/requirements.in --universal --python-version 3.12 --generate-hashes \
		--no-header -o $(PYDIR)/requirements_lock.txt

bench: ## Rough training timings of the core
	cargo run --release -q --example bench -p bamboo_forest_core -- 500 30
	cargo run --release -q --example bench -p bamboo_forest_core -- 50000 30

tabarena: ## Rerun TabArena-Lite on request -> benchmarks/results/tabarena.json (Bazel-cached; ~20 min)
	test -x $(TABARENA_VENV)/bin/python || $(UV) venv -q --python 3.12 $(TABARENA_VENV)
	cmp -s benchmarks/tabarena/requirements.txt $(TABARENA_VENV)/requirements.txt || { \
		$(UV) pip sync -q --python $(TABARENA_VENV)/bin/python benchmarks/tabarena/requirements.txt && \
		cp benchmarks/tabarena/requirements.txt $(TABARENA_VENV)/requirements.txt; }
	$(BAZEL) build $(BAZELFLAGS) //benchmarks/tabarena:results
	cp -f bazel-bin/benchmarks/tabarena/tabarena.json benchmarks/results/tabarena.json
	chmod u+w benchmarks/results/tabarena.json
	$(PY) benchmarks/tabarena/caption.py

gallery: ## Redraw the README gallery (examples/features/plot_*.py -> docs/_static/gallery/)
	cd examples/features && for f in plot_*.py; do ../../$(PY) $$f || exit 1; done

dist: wasm ## Release artifacts in dist/ (wheel, sdist, npm tarball), smoke-tested in clean envs
	rm -rf dist && mkdir -p dist
	cd $(PYDIR) && ../$(VENV)/bin/maturin build --release --sdist -q -o ../dist
	cd $(JSDIR) && $(NPM) run build --silent && $(NPM) pack -q --pack-destination ../dist
	$(PY) scripts/smoke_dist.py dist

clean: ## Remove build outputs (the local Bazel caches stay: see .bazelrc)
	cargo clean
	$(BAZEL) clean
	rm -rf dist docs/_build $(JSDIR)/dist $(JSDIR)/wasm $(PYDIR)/bamboo_forest/_core*.so
