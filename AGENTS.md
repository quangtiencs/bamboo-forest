# AGENTS.md — Bamboo Forest

Bamboo Forest is a family of tree-based learning algorithms with a Rust core and thin
bindings for Python (primary), Node.js / browsers (WebAssembly).

The name is **Bamboo Forest** in prose and `bamboo_forest` for every package, module,
crate and file (`bamboo_forest_core`, `bamboo_forest.wasm`, ...; ADR-24). Never
`bamboo`, `bamboo-ml` or `bamboo_random_forest`.

This file is the contract for humans and coding agents working in this repo.
Read it fully before changing code. Keep it short and up to date: if a rule here
becomes wrong, fix the rule in the same change.

## Language policy

- All source code, comments, docstrings, commit messages, docs: **English**.
- Discussion with the maintainer may happen in Vietnamese.

## Product scope

| Product | Python class(es) | Core module | Reference to match / beat |
|---|---|---|---|
| Random forest | `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTrees*` (via `splitter="random"`) | `models::forest` | scikit-learn RandomForest |
| Gradient boosting | `BoostClassifier`, `BoostRegressor` | `models::boosting` | CatBoost |
| Learning to rank | `BoostRanker` | `models::boosting` + `objective::rank` | XGBoost / LightGBM / CatBoost rankers |
| Density estimation | `DensityForest` (one tree: `n_estimators=1`) | `models::density` | density estimation trees (Ram & Gray 2011) |
| Adversarial random forest | `AdversarialRandomForest` (density + synthetic data, mixed types) | `models::arf` | ARF (R package `arf`, Watson et al. 2023) |
| Probabilistic regression | `ProbabilisticRegressor` | `models::probreg` + `distribution` | NGBoost |
| Causal forest | `CausalForest` (heterogeneous treatment effects) | `models::causal` + `models::grf` | grf `causal_forest` (Athey, Tibshirani & Wager 2019); EconML `CausalForestDML` |
| Survival forest | `SurvivalForest` (right-censored durations) | `models::survival` + `models::grf` | grf `survival_forest`; scikit-survival `RandomSurvivalForest` |
| Isolation forest | `IsolationForest` | `models::isolation` | scikit-learn IsolationForest |
| Random tree embedding | `RandomTreesEmbedding` | `models::embedding` | scikit-learn RandomTreesEmbedding |
| Forest spectral embedding | `ForestSpectralEmbedding` (encoder of random forest autoencoders) | `models::spectral` + `linalg` | RFAE (R package, Vu et al. 2025) |
| Categorical encoding | `OrderedTargetEncoder`, `FrequencyEncoder` | `encoding` + `models::encoder` | CatBoost target statistics |

## Repository layout

```
Cargo.toml                 Rust workspace (manifest of record: Cargo.lock feeds Bazel's third-party crates)
MODULE.bazel, .bazelrc     Bazel build of every target, with pinned toolchains and local caches (ADR-41);
                           a BUILD.bazel per package (crates/*, python, js, scripts, examples, benchmarks)
bazel/                     Bazel helpers: pytest runner (one target per test file), wasm32 transition,
                           node test runner, interop wrapper, version.bzl (crate version + MSRV)
crates/bamboo_forest_core/        Pure Rust core. ZERO third-party dependencies.
  src/data/                Column views (zero-copy, strided), Dataset, feature types
  src/binning/             Discretizers: quantile (sklearn HGB-like, default), greedy log-sum (CatBoost-like)
  src/encoding/            Standalone categorical encoders (ordered target statistics, ...)
  src/features/            Feature pipelines fitted and stored with a model (geographic, text)
  src/geo/                 WKT / WKB / GeoJSON readers, containment and distance indexes
  src/json.rs              Full JSON parser for structured inputs (GeoJSON, pipeline specs)
  src/tree/                Tree config (incl. monotone constraints), histograms, split search,
                           growth policies, tree structures, TreeSHAP (tree::shap)
  src/objective/           Losses for boosting (grad/hess, init score, link); ranking losses over query groups
  src/distribution/        Parametric distributions for probabilistic regression (natural gradients,
                           CDF / quantiles; special functions in distribution::special)
  src/metrics/             Evaluation metrics + early stopping
  src/importance.rs        Model scores, permutation importance, per-tree gain importances
  src/inspection.rs        Feature effects: ICE, partial dependence, ALE, conditional means
  src/models/              The model families and standalone encoders, built from the pieces above
  src/io/                  Native binary model format + exact ONNX export (io::onnx)
  src/params.rs            Parameter names/defaults/validation from flat JSON (single source of truth)
  src/api.rs               Binding facade: fit(kind, data, params) / predict(view) / summary
  src/linalg.rs            Small dense linear algebra: Jacobi eigensolver, block Krylov top eigenpairs
  src/rng.rs, parallel.rs  Deterministic RNG, std-only thread helpers
crates/bamboo_forest_python/      PyO3 extension module `bamboo_forest._core` (deps: pyo3, numpy)
crates/bamboo_forest_wasm/        Raw C-ABI WebAssembly exports (no JS glue generator)
python/                    Python package `bamboo_forest` (pyproject.toml, maturin), tests,
                           requirements.in / requirements_lock.txt (test dependencies of Bazel);
                           bamboo_forest/_static/ holds the script of the interactive
                           feature-effects view (plain JavaScript, linted by biome via python/biome.json)
CHANGELOG.md               Every release, newest first; a version's section is its GitHub release notes
LICENSE                    Apache-2.0; python/LICENSE and js/LICENSE are packaged copies (kept identical by a test)
README.md                  Shown on GitHub, PyPI (python/pyproject.toml points to it) and npm (js/README.md is
                           a copy kept identical by a test); links and images must be absolute URLs
js/                        TypeScript package `bamboo_forest` wrapping the wasm module (Node + browser)
docs/                      Sphinx documentation (user guide, algorithms, design, API)
scripts/                   Repo tooling (e.g. Python->JS interop check)
benchmarks/                Comparisons with other libraries (results/ holds the README benchmark data)
examples/                  Sphinx gallery (run by `make docs`): applications/ on real datasets;
                           features/ on synthetic data, also drawn for the README (`make gallery`)
Makefile                   The single entry point for every dev task
```

## Commands (always via make)

```
make setup        # create .venv (uv), npm install, rustup target
make dev          # build the Python extension in-place (maturin develop --release)
make check        # everything CI runs: fmt-check + lint + typecheck + tests + docs
make fmt          # format Rust, Python, TS
make lint         # clippy -D warnings (Bazel aspect), ruff check, biome lint
make typecheck    # ty (Python), tsc --noEmit (TS); Rust is type-checked by clippy
make test         # bazel test //...: Rust tests, pytest (+doctests), node --test, Python->JS interop,
                  # then the number of test cases per suite (make test-counts)
make test-release # the same tests on release-profile binaries (thin LTO, one codegen unit)
make lock         # re-lock python/requirements.in into python/requirements_lock.txt
make docs         # sphinx-build -W (warnings are errors) + sphinx doctest
make wasm         # build crates/bamboo_forest_wasm -> js/wasm/bamboo_forest.wasm
make bench        # rough core training timings
make tabarena     # TabArena-Lite of the defaults (Bazel-cached; ~20 min after a library change)
make gallery      # make tabarena, then redraw the README gallery from examples/features/plot_*.py
make dist         # wheel + sdist + npm tarball in dist/, smoke-tested in clean environments
make commits      # commit messages follow Conventional Commits (also part of make lint)
make hooks        # install the commit-msg hook that runs the same check
```

Run `make check` before declaring any task done. Never commit with failing checks.
Single Bazel targets: `bazel test //python:test_forest`, `bazel test //crates/...`,
`bazel build //js:wasm`. Unchanged targets come from the local cache (`~/.cache/bamboo_forest`).
CI (`.github/workflows/check.yml`) runs `make setup dev wasm check dist` on Linux and macOS.
Releases: `.github/workflows/release.yml` builds wheels for every platform plus the sdist and
npm tarball, and publishes them only from a `v*` tag matching the package versions (ADR-18).

## Releasing

Versions follow SemVer; before 1.0 a minor version may break the API.

1. Set the same version in `Cargo.toml` (`[workspace.package]`, also the Python
   version), `bazel/version.bzl` and `js/package.json` (`npm version X.Y.Z --no-git-tag-version` in `js/`),
   and add its `## [X.Y.Z] - date` section to `CHANGELOG.md`:
   `python3 scripts/release_notes.py --draft vX.Y.Z HEAD` drafts it from the commits;
   rewrite it for users (`make versions`, part of `make lint`, checks it exists).
2. `make gallery` (README figures; reruns TabArena-Lite when the library changed, ADR-43),
   `make check test-release dist`, then commit `chore(release): vX.Y.Z` on `main`.
3. Dry run: `gh workflow run release.yml` builds and smoke-tests every wheel, the
   sdist and the npm tarball without publishing.
4. `git tag -a vX.Y.Z -m vX.Y.Z && git push origin vX.Y.Z`: CI checks the tag
   against both versions (`scripts/check_version.py`), builds, then publishes to
   PyPI (trusted publishing, environment `pypi`) and npm (environment `npm`,
   secret `NPM_TOKEN`).
   CI then creates the GitHub release with every artifact and the version's
   `CHANGELOG.md` section as notes (`scripts/release_notes.py vX.Y.Z` previews
   them; ADR-28, ADR-29). A job that failed for want of a runner: `gh run rerun <id> --failed`.
5. Check `pip install bamboo_forest==X.Y.Z` and `npm view bamboo_forest version`.
   A published version cannot be replaced: fix forward with X.Y.Z+1.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), checked by
`scripts/check_commits.py` (`make commits`, part of `make lint` and CI; `make hooks` installs
it as a commit-msg hook). Commits before its `BASELINE` predate the convention and are skipped.

```
<type>(<scope>)!: <description>

<body: why and how; numbers (accuracy, timings) for algorithmic or performance changes>

<footers: BREAKING CHANGE: ..., Refs: ADR-n, Co-Authored-By: ...>
```

- `type`: `feat` (new capability), `fix` (bug), `perf` (faster, same results), `refactor`,
  `docs`, `test`, `build` (Makefile, Cargo, packaging), `ci`, `chore`, `revert`.
- `scope` (optional, comma-separated): `core`, `data`, `binning`, `tree`, `forest`, `boost`,
  `probreg`, `causal`, `survival`, `density`, `isolation`, `embedding`, `encoding`, `geo`, `shap`, `onnx`, `io`, `params`,
  `python`, `spark`, `dask`, `ray`, `js`, `wasm`, `docs`, `bench`, `ci`, `release`, `deps`, `agents`, `bazel`. Adding a scope
  means adding it to `SCOPES` in the script in the same commit.
- Description: imperative, starts in lowercase (acronyms such as `ONNX` excepted), no final
  period, header at most 72 characters, blank line before the body.
- `!` (or a `BREAKING CHANGE:` footer) for incompatible changes: public API, parameter
  defaults, removed views, or a native format that old readers cannot load.
- One logical change per commit, with its tests and docs (see "Keeping docs and code in sync").

Examples: `feat(probreg): hurdle gamma and log-normal distributions`,
`perf(boost): skip children histograms on the last oblivious level`,
`fix(shap)!: credit target-statistics columns to their source feature`.

## Dependency policy

- `bamboo_forest_core`: **no dependencies** (std only). Write small things yourself (RNG,
  thread helpers, special functions, JSON params, binary IO). Ask before adding one.
- `bamboo_forest_python`: only `pyo3` and `numpy`.
- Python runtime dependency: `numpy` only. pandas / polars / pyarrow are optional,
  detected by duck typing (never imported at module import time). matplotlib is
  optional too (extra `plot`), imported only inside the functions of `bamboo_forest.plotting`. pyspark, dask
  and ray are optional too, imported only inside the functions of
  `bamboo_forest.spark` / `.dask` / `.ray`.
- The interactive feature-effects view (`bamboo_forest/_static/effects.js`): plain JavaScript,
  no library, no network access; it only draws what Python computed.
- JS runtime: zero dependencies. Dev: `typescript`, `@biomejs/biome`, `@types/node`.
  Tests use `node:test`.
- Bazel (build tool only, `MODULE.bazel`): rules_rust, rules_python, rules_nodejs, rules_shell,
  rules_cc, bazel_skylib, platforms. A Python package a test imports goes into
  `python/requirements.in` (then `make lock`) and `TEST_DEPS` of `python/BUILD.bazel`.
- Python dev: ruff, ty, pytest, sphinx with pydata-sphinx-theme, sphinx-gallery and sphinx-design
  (+ scikit-learn only in tests/benchmarks/examples, matplotlib in examples/ and tests;
  catboost, lightgbm, xgboost, ngboost, econml, scikit-survival optional, only in benchmarks/; shapely,
  pyspark, pyarrow, dask[distributed,dataframe] and ray[data] only in tests and examples;
  onnxruntime in tests and examples; Spark tests skip without a Java runtime).
- TabArena (`benchmarks/tabarena/` only): its own environment, locked by
  `benchmarks/tabarena/requirements.txt` and synced by `make tabarena`, never a Bazel
  or package dependency (ADR-43).

## Architecture rules

1. **Core is the single source of truth.** Algorithms live in Rust only; bindings
   convert data and forward parameters. No algorithmic logic in Python/TS beyond
   input validation and data adaptation.
2. **Zero copy in.** Core consumes borrowed, strided column views
   (`data::NumericView`, `data::CategoricalView`). A C- or F-ordered numpy matrix,
   a pandas/polars numeric column, or a 2-D "vector" column are all viewed without
   copying. The first copy is the binned (u8/u16) training matrix.
3. **One learner, many models.** All supervised trees are grown by
   `tree::learner` from per-sample gradient/hessian vectors with `K` outputs:
   - random forest regression = squared error with `g = -y, h = 1`, `λ = 0`;
   - random forest classification = one-hot targets (variance reduction on one-hot
     == Gini decrease); leaf values = class frequencies;
   - boosting = any `objective::Loss`;
   - probabilistic regression = natural gradients of a `distribution::Distribution`.
   Unsupervised trees (isolation, embedding, density) use `tree::random` /
   `models::density` builders. Causal and survival forests, whose split
   statistics depend on the node (relabeled rows, the node's event times), use
   the honest builder of `models::grf` (ADR-40).
4. **Tree configuration is orthogonal** (`tree::TreeConfig`):
   growth policy (depth-wise | leaf-wise | oblivious) × splitter (best | random) ×
   leaf estimation (shared/adaptive | honest/held-out) × feature sampling × regularization.
5. **Deterministic.** Same seed + same data + same `n_jobs`-independent result.
   Parallel code must not change results (reduce in a fixed order).
6. **Missing values** are first-class: NaN numerical → missing bin with learned
   default direction; negative / unseen category → missing.
7. **Persistence**: native binary format (`io`), versioned, little-endian, checksummed.
   Bumping the layout requires bumping `io::FORMAT_VERSION` and keeping a reader for
   old versions (tests rewrite a model into the old layout). ONNX export
   (`io::onnx`) is only offered when `ai.onnx.ml.TreeEnsemble` reproduces the
   predictions exactly (ADR-4, ADR-12); otherwise it returns `Unsupported`.

## Conventions

- Rust: edition 2024, `cargo fmt`, `cargo clippy --all-targets -- -D warnings`.
  `unsafe` is forbidden in `bamboo_forest_core` (`#![forbid(unsafe_code)]`); it is allowed only
  at FFI boundaries (`bamboo_forest_python` numpy buffers, `bamboo_forest_wasm` exports), each block
  with a `// SAFETY:` comment.
- The core validates everything the bindings pass (lengths, weights, eval sets) and returns
  an error: a panic is a `PanicException` in Python and aborts the wasm instance. Sample
  weights go through `data::check_sample_weight`.
- Adding a model parameter: add it in `params.rs` (name + default), use it in the
  model config, then expose it in Python (`__init__` + `_docs.PARAMS`) and mention it
  in the docs page of the algorithm. Tests will fail if a step is missing.
- Python: PEP 8 via ruff (config in `python/pyproject.toml`), full type hints checked
  by `ty`, numpydoc docstrings, scikit-learn estimator conventions:
  hyper-parameters only in `__init__` (stored verbatim), learned attributes end with
  `_`, `fit` returns `self`, `get_params`/`set_params` work without scikit-learn.
  Defaults: `random_state=0` (deterministic, ADR-6).
- TypeScript: strict mode + `erasableSyntaxOnly` (tests run on Node's type stripping,
  no build step), biome for lint + format, ESM only.
- Other libraries are named (in code, comments, docs, README) only when Bamboo Forest
  benchmarks against them, imports them (dependencies, optional inputs, test
  oracles), or implements a method taken from them (e.g. CatBoost's ordered target
  statistics, scikit-learn's quantile binner). Otherwise describe the technique, and
  cite the paper rather than a library. Decision records (ADRs) are not rewritten.
- Tests live next to the language: Rust unit tests in-module + `crates/*/tests/`,
  Python in `python/tests/`, TS in `js/test/`. Each file is a Bazel target found by glob:
  a new test file needs no BUILD change; a test that reads repository files (README,
  examples, ...) lists them in `TEST_DATA` of `python/BUILD.bazel`, or its cached
  result will not see them change.

## Keeping docs and code in sync (do not skip)

- API reference is generated from docstrings (sphinx autodoc) — never hand-copy
  signatures into `.rst` files.
- Every hyper-parameter of every estimator is documented through `bamboo_forest/_docs.py`;
  `python/tests/test_docs_consistency.py` checks that every Python parameter either
  maps to a core parameter (`bamboo_forest.param_names(kind)`, single source of truth in
  `crates/bamboo_forest_core/src/params.rs`) or is declared Python-only.
- Code examples in `docs/` are executed (`sphinx.ext.doctest`) by `make docs`.
- Algorithmic choices go into `docs/algorithms/*.rst`; architectural decisions are
  numbered entries in `docs/design/decisions.rst` (append, never rewrite history).
  A change in behavior updates the matching page in the same commit.
- `docs/design/roadmap.rst` is the living status list (implemented / planned). Update
  it when you finish or start a feature.
- `.. bamboo-forest-params:: <kind>` (docs/_ext) renders the core's parameter names at build
  time; Python docstring parameter sections are generated from `bamboo_forest/_docs.py`
  (`@document`), which raises at import time if a constructor argument is undocumented.

## Status

See `docs/design/roadmap.rst`.
