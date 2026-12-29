Design decisions
================

Short architecture decision records. Add a new numbered entry instead of
rewriting an old one; mark superseded entries.

ADR-1 — Rust core without dependencies
   Speed, memory safety and one implementation for every language. No third-party
   crates in the core keeps builds reproducible, auditable and portable to
   ``wasm32-unknown-unknown``. RNG, thread helpers, special functions, JSON
   parameter parsing and binary IO are small enough to own.

ADR-2 — Make, not Bazel
   Three toolchains (cargo, maturin/uv, npm) already have good native build
   systems; a Makefile orchestrates them with almost no setup. Bazel's hermeticity
   is not worth its cost at this size. Revisit if the build graph grows.

ADR-3 — One gradient learner for all supervised trees
   Random forests are expressed as squared error on (one-hot) targets, so forests,
   boosting and probabilistic regression share histograms, split search, growth
   policies, honest estimation and categorical handling.

ADR-4 — Persistence: native format first, ONNX where exact
   The native format stores everything (oblivious trees, categorical sets, missing
   directions, distributions, metadata) and is checksummed and versioned. ONNX
   ``ai.onnx.ml.TreeEnsemble`` will be offered only for models whose semantics it
   represents exactly (numerical / set-membership splits with missing tracking,
   additive leaves, supported post-transforms); isolation forests, density models
   and probabilistic regression need custom post-processing and stay native-only.

ADR-5 — Raw C ABI for WebAssembly
   Instead of wasm-bindgen: zero build tools beyond cargo, a tiny stable protocol,
   identical behaviour in Node and browsers, and a TypeScript wrapper we control.

ADR-6 — Deterministic by default
   ``random_state=0`` by default (scikit-learn uses ``None``) so that repeated fits
   are identical; ``None`` remains available for fresh randomness.

ADR-7 — Dense embeddings by default
   ``RandomTreesEmbedding(sparse_output=False)`` avoids a scipy dependency;
   ``sparse_output=True`` returns a CSR matrix when scipy is installed.

ADR-8 — Quantile binning by default
   scikit-learn HGB's quantile binning is exact for low-cardinality features and
   robust otherwise; CatBoost's GreedyLogSum is available as ``binning``.

ADR-9 — Format version 2
   Isolation forests gained hyperplane trees (extended method). The payload appends
   them after the version-1 fields, ``FORMAT_VERSION`` became 2 and readers still
   accept version-1 files (tested by rewriting a model into the old layout).

ADR-10 — Target statistics for high-cardinality categoricals in boosting
   Native set splits are kept for small categorical features (they are exact and
   interpretable) but replaced by CatBoost's ordered target statistics above 16
   categories, where set splits overfit. The encoding lives in the core
   (``models::cat_encoding``) so every binding predicts identically; format
   version 3 stores the statistics.

ADR-11 — scikit-learn compatible without depending on scikit-learn
   Estimators implement the scikit-learn protocol themselves (``get_params`` /
   ``set_params``, ``__sklearn_tags__``, validation messages) and pass
   ``sklearn.utils.estimator_checks`` (``python/tests/test_sklearn_compat.py``).
   scikit-learn objects (tags, ``DataConversionWarning``, ``NotFittedError``) are
   only used when scikit-learn itself is already loaded, so importing ``bamboo_forest``
   never imports it. Unsupported options are absent from signatures rather than
   accepted and rejected (e.g. ``sample_weight`` of the isolation forest).

ADR-12 — ONNX export through ``ai.onnx.ml.TreeEnsemble`` (ML opset 5)
   Implements ADR-4. The opset-5 operator keeps ``double`` thresholds, leaf values
   and outputs and supports set-membership splits, so exported forests and
   boosters reproduce Bamboo Forest's predictions exactly (tested against onnxruntime).
   Multi-output trees are emitted once per target (one leaf weight per target);
   the booster's base score is folded into its first tree; oblivious trees are
   expanded into complete binary trees. The protobuf is written by hand in
   ``io::onnx`` (no dependency).

ADR-13 — Density models mix in a background Gaussian (format version 4)
   Tree density estimates vanish outside the training box, which turns any
   out-of-range test point into a log-likelihood of minus infinity. A mixture
   weight ``tail_weight`` (default 1e-3) with a broad Gaussian keeps every density
   positive; the model stores the Gaussian (format version 4, older files load with
   ``tail_weight = 0``, i.e. their original behaviour).

ADR-14 — Censoring is a per-row input of ``fit``, not a target encoding
   Right-censored targets need one flag per row next to ``y``. Encoding it in
   ``y`` (negative values, a second column) would clash with distributions on the
   whole real line. Instead, ``api::fit`` and ``api::Eval`` take an optional
   ``censored`` array (nonzero = censored), and kinds other than ``probreg``
   reject it. The Python binding forwards it as a keyword (``fit(...,
   censored=...)``). The censored likelihood is generic: ``-log S(y)`` with
   closed-form or complementary special-function survival functions and
   finite-difference gradients. Adding a continuous distribution therefore only
   needs its ``log_sf``.

ADR-15 — Standalone encoders are model kinds
   ``OrderedTargetEncoder`` is the core's ``target_encoder`` kind, not Python
   code (rule 1). It is fitted, persisted (format tag 7, an additive change: no
   version bump) and evaluated through the same facade as the estimators, so
   JavaScript and Python encode identically. Its ``ordered`` view recomputes the
   leakage-free training encoding from the stored seed instead of storing it, so
   models stay small.

ADR-16 — Exact ONNX graphs may include preprocessing and post-processing
   ADR-4 and ADR-12 still hold: a model is exported only when ONNX reproduces its
   predictions, checked against onnxruntime in the tests. Besides the
   ``TreeEnsemble``, the graph may use standard operators whose ``double``
   arithmetic matches the core's. Booster target statistics become ``Gather``
   lookups on tables computed by the core from its own encoders. Isolation scores
   use ``Mul``, ``Pow`` and ``Neg`` on the summed path lengths. Models needing
   arbitrary code (hyperplane trees, density mixtures, distributions) stay
   ``Unsupported``. ``FrequencyEncoder`` is model kind 8, an additive format
   change like ADR-15.

ADR-17 — Censoring is an upper bound per row
   ADR-14 passed right-censoring flags to ``api::fit``. Left and interval
   censoring need a second bound, so the core now takes ``y_upper``: the outcome
   lies in ``(y, y_upper]`` where ``y_upper != y`` and is exact elsewhere. Right
   censoring is ``y_upper = +inf``, left censoring ``y = -inf`` (or the support's
   lower bound). One float array covers every case, keeps the same slot in the
   Python binding and the wasm ABI, and leaves exact rows on the closed-form
   gradients. The bindings keep ``censored`` flags as a shorthand and convert
   them to bounds (``inf`` where censored); passing both is an error.

ADR-18 — Releases are built by CI from a version tag
   ``make dist`` stays the local entry point: it builds the sdist, a wheel from
   that sdist and the npm tarball, and smoke-tests them in clean environments.
   ``.github/workflows/release.yml`` builds one abi3 wheel per platform (CPython
   3.10+: a single wheel per OS / architecture) with maturin, installs each in a
   fresh virtual environment, and publishes only from a ``v*`` tag whose version
   matches ``Cargo.toml`` and ``js/package.json`` (``scripts/check_version.py``).
   PyPI uses trusted publishing (no stored token); npm publishes with provenance.
   Manual runs build and test everything without publishing.

ADR-19 — Derived features are a core pipeline stored with the model
   Geographic features (points matched against layers of polygons and lines) need
   geometry parsing, containment and distances. Computing them in a binding would
   give JavaScript and Python different code and results (rule 1), so the core
   gets a *feature pipeline* (``features::FeaturePipeline``): bindings pass the
   raw columns plus a JSON specification (``api::fit``'s ``pipeline_json``; the
   geometries as GeoJSON, WKT or hex WKB), the core appends the derived columns,
   and the model is trained on the extended dataset. Every raw column stays a
   feature and derived columns come last, so feature indices, SHAP values and
   constraints keep one layout. The pipeline is saved as model kind 9, which wraps
   the inner model (an additive format change, like ADR-15: no version bump); the
   geometries are stored and their indexes rebuilt on load. ``api::kind`` and the
   prediction views see through the wrapper; ONNX export is ``Unsupported``.
   Points refer to raw columns by position, so a model saved from Python runs in
   JavaScript on the same column order. The core also gains a complete JSON
   parser for these structured inputs (``json``); hyper-parameters keep their
   flat parser. Text processing is meant to move into the same pipeline.

ADR-20 — Text is tokenised by the core pipeline, fitted before the model
   Text columns used to be tokenised in Python, so JavaScript could not use text
   models. They are now a separate kind of input column (``data::TextView``,
   Arrow ``utf8`` layout, ready for zero-copy Arrow input) that is never a feature
   itself: the pipeline's ``text`` section learns a vocabulary per column and
   derives the 0/1 token features. A pipeline is therefore *fitted*
   (``api::fit_pipeline``) before the model, which also lets a binding learn the
   derived feature names first (Python needs them to map constraints and to
   check the model's features). Text features moved from the column's position
   to the end, after the input columns, like every derived feature. Python keeps
   its old tokeniser only to read models saved before this change. The wasm ABI
   takes text columns as JSON (an array of string / null arrays).

ADR-21 — Arrow input through the C data interface, read by the extension
   Tables are accepted through the Arrow PyCapsule interface rather than through
   pyarrow, so that polars, DuckDB, nanoarrow, ... producers work without an
   Arrow dependency (the dependency policy allows only pyo3 and numpy in the
   binding). The extension moves the stream out of its capsule, keeps the record
   batches in an owner object, and hands the Python adapter numpy arrays: views of
   the Arrow buffers (read-only, with the owner as their base, so the batches live
   as long as any view) for the dtypes the core reads in place, conversions
   otherwise. The adapter then treats the table as a mapping, cached per table
   (weakly referenced) because the data functions ask for its columns many times.
   Arrow input stays a binding concern: the core keeps reading borrowed column
   views (AGENTS.md, "zero copy in"), and its text view already uses the Arrow
   ``utf8`` layout.

ADR-22 — Forests store one seed per tree to recover their bags
   Out-of-bag proximities need, after fitting, which training rows each tree
   left out. Storing the bags themselves costs ``n_rows`` bits per tree; storing
   each tree's generator seed (whose first draws are its rows) costs 8 bytes and
   recomputes the same bags, since the sampler is part of the core and
   deterministic (ADR-6). Forests whose trees see every row store nothing. This
   is format version 7; older files load without bags, and asking them for
   out-of-bag proximities is an error rather than a silent in-bag answer.

ADR-23 — One density estimator class
   ``DensityTree`` and ``DensityForest`` built the same core model
   (``DensityModel``): a tree was a forest with one tree on all rows, and its
   predictions matched ``DensityForest(n_estimators=1, sample_fraction=1.0,
   max_leaf_size=10)`` bit for bit. The class added no method of its own (no leaf
   boxes or rules to read), so it was removed before the first release to keep one
   way of doing it. The single tree stays documented as that configuration (with
   ``cv_folds`` pruning it is the best of the two on flat densities with sharp
   edges), and files saved from ``DensityTree`` load as the equivalent
   ``DensityForest``; pickles of the old class do not.

ADR-24 — The library is named Bamboo Forest
   Every name a user types or installs is ``bamboo_forest``: the Python package
   and import, the npm package, the wasm file, the crates (``bamboo_forest_core``,
   ``bamboo_forest_python``, ``bamboo_forest_wasm``) and the public identifiers
   (``BambooForestEstimator``, ``BambooForestError``, ``loadBambooForest``). The
   shorter ``bamboo`` and the earlier ``bamboo-ml`` were dropped before the first
   release, so the name stays one and the same everywhere. The native format keeps
   its ``BAMBOOML`` magic bytes, so files saved before the rename still load.

ADR-25 — Distributed fits reduce exact statistics; frameworks only start workers
   Fitting on rows split across machines (Spark first, then Dask or Ray) follows
   the design of XGBoost and LightGBM rather than Spark MLlib's: every worker
   runs the same learner on its shard (SPMD) and the statistics a decision
   depends on (node totals, gradient histograms, bin ranges, row counts, MVS
   thresholds, initial scores, quantiles of refitted leaves, out-of-bag sums)
   are summed across workers (allreduce), so every worker takes the same
   decisions and ends with the model one machine would grow from all the rows,
   up to floating-point summation order. Nothing is averaged across workers
   (no per-partition models, no voting on features, no approximate sketches):
   approximation changes the model, exact sums only change rounding. The
   learner takes a ``collective::Reducer``; the standalone one does nothing,
   so standalone models stay bit-for-bit the same.

   The transport (``collective::Communicator``) is in the core, std only: one
   TCP ring per *lane* (bandwidth-optimal ring allreduce; reductions in an order
   fixed by the number of workers, so workers agree bit for bit), several lanes
   so that a forest grows several trees at once, and an in-process group for
   tests. A framework binding only starts the workers, exchanges the addresses
   of their listeners and streams their rows (``distributed::Shard`` bins each
   chunk as it arrives, keeping one byte per value). Bins are learned on the
   driver from a sample, as a standalone fit learns them from a subsample.

   Row sampling cannot draw from a sequential generator whose position depends
   on where a row lives, so distributed fits draw each row's sample from its
   global number (counter-based): Poisson(``max_samples``) bootstrap weights for
   forests (the Poisson bootstrap) and Bernoulli draws for boosting. Results
   then do not depend on the number of workers, and match the standalone ones
   statistically, not bit for bit. Features whose result would change with the
   split of the rows (ordered boosting, ordered target statistics, honest
   leaves, quantile forests, exact binning, feature pipelines) are rejected by
   name before any work instead of being approximated (``distributed::Plan``).

ADR-26 — Front ends number rows by their position in the input
   A row's global number (ADR-25) first came from its worker's rank and its
   position there. Frameworks decide where rows go (Dask schedules partitions on
   any worker, Spark shuffles when it redistributes rows), so a sampled model
   could change from one run to the next with the same data and seed. Rows now
   carry a stable number given by the front end: the offset of the Dask
   partition or Ray block plus the position in it, or Spark's
   ``monotonically_increasing_id`` taken before redistribution (then range
   partitioned and sorted, so that a task's numbers are consecutive). Workers
   keep them as runs of consecutive numbers (``collective::RowKeys``), a few
   bytes per chunk rather than per row, and every draw keys on them, including
   the subset that sets the MVS threshold. Numbers are all given or all absent
   (checked when the workers exchange their status).

   Dask and Ray have no barrier of their own, so their drivers run a small TCP
   rendezvous (``bamboo_forest.distributed.Rendezvous``, a token per fit) that
   exchanges the workers' listener addresses; Spark uses its barrier stage. The
   front ends are thin: ``bamboo_forest.distributed`` holds the checks, the plan
   and the worker loop they share.

ADR-27 — Ranking is a model kind over query groups, grouped by the core
   Learning-to-rank losses compare rows of the same query group, so they need
   one more per-row input: the group id. Rankers are the model kind ``rank``
   (``params::rank_config``: boosting parameters plus ``rank_*`` settings, no
   leaf refitting or ordered boosting) and fit a ``Booster`` whose loss is
   ``Loss::Rank``; the fitted model predicts like any booster, so prediction,
   SHAP, ONNX, JavaScript and the native format need nothing new (loss tag 11
   with its settings, an additive change). Group ids are ``u64`` per row, in
   any order: the core groups them (``objective::rank::Groups``) instead of
   asking bindings for contiguous groups or group sizes. Sample weights are per
   group.

   Every random draw of a group (YetiRank's noise, XE-NDCG's gains, sampled
   pairs) comes from a generator seeded by the iteration and the group's
   smallest row number, and a group's rows are ordered by row number, so
   gradients depend neither on threads nor on where rows are stored. In a
   distributed fit (ADR-25) a group must be on one worker: gradients are then
   local and every reduction is the one of regression, and the model is the
   standalone one. Workers check it with one gather of their group ids. Front
   ends place groups rather than the core moving rows: Spark partitions by
   group, Dask and Ray give the partitions that share a group to one worker.

ADR-28 — CI creates the GitHub release of a tag
   A tag alone shows no release on GitHub. Once ``publish-pypi`` succeeds, the
   release workflow creates the GitHub release of the tag with every artifact
   (wheels, sdist, npm tarball) and notes generated from the Conventional
   Commits since the previous ``v*`` tag (``scripts/release_notes.py``:
   breaking changes, features, fixes, performance; other types left out). It
   does not wait for npm, whose token is a separate secret, so a failed npm
   publish still leaves the PyPI release documented. Notes stay editable on
   GitHub: a re-run on an existing release replaces only the files.

ADR-29 — CHANGELOG.md is the source of release notes
   Notes generated from commit headers read as developer history, and miss
   what a release means for users (compatibility, a benchmark, an unpublished
   version). ``CHANGELOG.md`` (Keep a Changelog) holds one section per version,
   written for users when the version is bumped; ``scripts/release_notes.py
   --draft`` drafts it from the Conventional Commits (ADR-28's grouping). The
   GitHub release of a tag carries that section, so the file and the releases
   say the same thing. ``scripts/check_version.py`` (``make versions``, part of
   ``make lint``, and the release workflow) fails when the package version has
   no section, so a bump cannot ship without its entry.

ADR-30 — Oblique splits add sparse directions, read in bin space by default
   Sparse oblique splits (SPORF, Tomita et al. 2020) are a tree option
   (``oblique``) of the one learner, for every growth policy and every
   supervised model. Two departures from the paper, both measured
   (``benchmarks/oblique.py``, :doc:`../algorithms/trees`): the random
   directions are *added* to the axis-aligned candidates instead of replacing
   them (replacing cost boosters 0.08 AUC on sparse parity), and a feature's
   value in a direction is, by default, its bin index scaled to a common range
   (its quantile rank with quantile bins) rather than its raw value. The bin
   space ranked first for forests and needs nothing but the bins, so every
   binned path (out-of-bag rows, evaluation sets, honest leaves, boosting
   scores) evaluates the split exactly as raw prediction does; the raw spaces
   (``raw``, ``standardized``) remain options and keep a ``float32`` copy of
   the numerical features during training. Raw prediction of a bin-space split
   bins the inputs with edges stored once per model (format version 10), not
   per split. Oblique splits are excluded where they have no exact form:
   TreeSHAP, ONNX tree ensembles, monotone and interaction constraints, and
   distributed fits (whose thresholds come from reduced fixed-bin histograms).

ADR-31 — Unsupervised trees: random oblique cuts and per-tree rotations, both opt-in
   Random trees embeddings take sparse oblique cuts (``oblique``) of the same
   ``Projection`` split as supervised trees, read in raw standardized values
   (their trees have no bins), with a random threshold in the node's projected
   range. Density trees cannot cut along a new direction per node: the leaves
   would be polytopes, and the density needs their exact volumes. Each density
   tree is instead grown on standardized features turned by its own random
   rotation (``rotation``), so leaves stay boxes in rotated coordinates and the
   Jacobian is a constant. Isolation forests get neither: their extended,
   generalized and SCiForest methods already cut along sparse hyperplanes.
   Both options are off by default, since they lost on most real datasets
   (``benchmarks/unsupervised_oblique.py``, :doc:`../algorithms/unsupervised`):
   rotations win on smooth, correlated densities, oblique embeddings almost
   never.

ADR-32 — Documentation: pydata-sphinx-theme and a gallery run at build time
   The documentation uses pydata-sphinx-theme (top navigation by section, page
   table of contents on the right, light and dark modes), as the scientific
   Python projects do, and sphinx-design for the cards and buttons of the home
   page. Examples are a sphinx-gallery: every ``examples/**/plot_*.py`` runs
   when ``make docs`` builds the HTML, and its page shows the code, outputs and
   figures, with the script and a notebook to download, so an example cannot
   drift from the library. Applications (``examples/applications``) fetch real
   datasets through scikit-learn's loaders (cached in ``~/scikit_learn_data``)
   and stay under about 30 seconds each; the synthetic feature scripts
   (``examples/features``) also draw the README figures. The doctest build
   skips the gallery (``plot_gallery=0``), which the HTML build has already
   run.

ADR-33 — Feature importance in one namespace, charts in an optional one
   ``bamboo_forest.importance`` gathers the three measures of feature
   importance: mean decrease in impurity (``mdi``), permutation importance
   (``permutation``) and SHAP values (``shap``), each returning the scores with
   what they were computed from (scoring, baseline, repeats, output units), so
   charts and reports need nothing else. The computations are in the core
   (``importance``: scores with the core's metrics, permutations of the
   dataset's columns, per-tree gains; the ``features`` view for the values
   SHAP explains), so they are deterministic and independent of ``n_jobs``,
   and a binding only adapts data. Permutation importance permutes the *input*
   columns, not the model's features: a text, vector or point column moves as
   a whole, and groups of columns share one permutation, because permuting a
   derived feature alone builds rows that no input can produce.
   ``bamboo_forest.plotting`` draws these results with matplotlib, an optional
   dependency (extra ``plot``) imported only when a chart is drawn; every chart
   takes ``ax`` or ``figsize``, labels what its values measure and uses the
   tight layout.

ADR-34 — Feature effects: four curves on one grid, computed in the core
   ``bamboo_forest.inspection.partial_dependence`` returns, for each input
   column, ICE curves, partial dependence, accumulated local effects (ALE),
   the mean prediction and mean target of the rows near each grid value, and
   the predictions with the column missing, all on one grid and one row
   sample. Partial dependence alone misleads twice: it averages away
   interactions (the ICE curves and their spread show them) and, with
   correlated columns, it asks the model about rows that do not occur (ALE
   stays near the data); the conditional means show what the data do and
   where the model is biased. ALE costs two predictions per column, so it is
   always computed. The grid (quantiles between 2.5% and 97.5%, or the most
   frequent categories), the row sample, ALE and the group means are in the
   core (``inspection``); the row sample is drawn from a seed rather than cut
   by a time budget, and the predictions of the grid values run in parallel
   on one thread each, so results are reproducible and independent of
   ``n_jobs``. The full ICE curves grow with rows x grid x outputs per
   column (1 GB for 200 columns of a 10-class model on 2000 rows): the core
   computes a few columns at a time and reduces each one's curves at once to
   partial dependence, quantiles and spread over all rows, keeping only
   ``n_ice`` curves, rather than sample fewer rows or refuse large requests. Effects vary *input* columns, like permutation importance:
   derived features follow their inputs, and text columns cannot be varied.
   The charts put the four curves in one panel with the feature's histogram
   below and the missing-value predictions beside, on a vertical scale shared
   across panels so effect sizes compare. Two-way partial dependence is left
   for later.

ADR-35 — An interactive view of feature effects, self-contained HTML
   With many features or classes, static grids overflow; an interactive view
   lets the reader search and pick. ``PartialDependence`` displays itself in
   notebooks (``_repr_html_``) and writes a standalone page (``to_html``):
   one ``<div>``, the data as JSON, and a script of plain JavaScript
   (``python/bamboo_forest/_static/effects.js``) drawing SVG in a shadow root,
   so the page needs no library, server or network, works the same in
   Jupyter, VS Code, Colab, a browser and the documentation, and cannot clash
   with the notebook's styles. Kernel-backed notebook widgets were set
   aside: they need a running kernel and an extension, and saved notebooks
   lose them. The data are the result's summaries (partial dependence, ALE,
   ICE quantiles, conditional means, histograms) and a sample of ICE curves,
   as base64 float32, the curves capped near 4 MB (a page of 200 features and
   10 classes weighs about 8 MB); the script only draws and filters. Colours are those of the
   matplotlib charts, with dark-mode steps checked for colour-vision
   deficiencies.

ADR-36 — Boosters record the training loss at every iteration (format version 11)
   A validation curve alone cannot show overfitting: the gap to the training
   curve does. Boosters and probabilistic regressors therefore record, after
   each iteration, the loss on every training row and on the validation rows,
   measured by the loss's natural metric (``Loss::default_metric``: RMSE, log
   loss, NDCG...; the mean NLL for probabilistic regression), next to the eval
   metrics' values, with names and directions (``metrics::TrainingLog``).
   The training loss is the metric of the full model's predictions, which the
   loop keeps anyway; it is summed by chunks in a fixed order and, in
   distributed fits, reduced from each worker's sums (``Metric::parts``), so it
   does not depend on ``n_jobs`` or on the number of workers. It is always on:
   it costs about 9% of the training time of symmetric trees and 1 to 2% of
   depth-wise ones on 200 000 rows, less than a switch would cost in API and
   documentation. The log is stored with the model (``FORMAT_VERSION`` 11;
   older files load with an empty log). Python exposes it as
   ``training_history_`` (a ``TrainingHistory``) and as ``evals_result_``, which
   changes from the list of eval metric values to the same curves as a dict
   by data set then metric name (``{"train": {...}, "validation": {...}}``,
   the layout users of other boosting libraries know), so the two agree;
   ``plotting.plot_training_history`` draws the loss and each eval metric that
   is not the loss in a panel of its own rather than on a second vertical
   axis.

ADR-37 — Early stopping on several metrics, and rules of the user's own
   ``eval_metric`` takes a list. Each metric has its own tracker and
   ``tolerance`` (one value or one per metric, since scales differ);
   ``early_stopping_rule`` stops training when the first metric is stale
   (default: other metrics are only recorded, so adding one never changes the
   model), when any is, or when all are. The model is always cut at the first
   metric's best iteration: a rule can say when to stop, but a model is cut at
   one iteration, and a cut chosen by several metrics would need a rule of its
   own. Metrics with a parameter are named with it (``pinball:0.9``), as
   ``Metric::label`` writes them, so that names read back.

   Anything else is a function (``early_stopping``), called by the core after
   each iteration through ``metrics::StopHook`` with the values it has just
   computed; it returns nothing to go on or the iteration to keep (not a
   boolean, whose meaning differs between other libraries). The core keeps
   the three rules because they need no Python, hold in the JavaScript package
   and are stored with the parameters; a function is Python only, is not
   saved with the model, and costs a call under the GIL per iteration
   (unmeasurable on 1 000 iterations). In a distributed fit only the first
   worker calls it and broadcasts its decision with one reduction: workers
   running a rule with state or a clock could otherwise stop at different
   iterations and deadlock. Its exceptions are kept and raised by ``fit``
   unchanged.

ADR-38 — Spectral embeddings of forest kernels: the encoder only, Nyström as leaf vectors
   ``ForestSpectralEmbedding`` implements the encoder of random forest
   autoencoders (Vu, Kapar, Wright & Watson, NeurIPS 2025): the diffusion map
   of the kernel ``k(x, x') = (1/B) Σ_b 1[same leaf] / n_b(x)`` of a fitted
   tree model. The decoders are left out: they need the training rows, a
   nearest-neighbour index and sampling in intersections of leaves at
   prediction time, for reconstruction, which the project does not target.

   The kernel matrix is never formed. On the training rows it is the average
   of the trees' leaf-mean projections, so a product costs ``O(nB)`` and a
   block Krylov method with restarts (``linalg``, std only: Jacobi for the small
   Rayleigh–Ritz problems) finds the leading eigenpairs, the constant one
   deflated. Its sums add fixed blocks of 4 096 rows in order, so results do not
   depend on ``n_jobs``. The Nyström extension ``k(x, ·) Z Λ⁻¹`` reduces to an
   average over trees of one stored vector per leaf (with the leaf's training
   row count, so that empty leaves are skipped rather than stored as NaN):
   embedding new rows is one prediction, the training rows get ``Z`` back
   exactly, and the model does not keep the training data.

   The model owns a copy of its source model (a forest, booster, probabilistic
   regressor or random trees embedding), whose own ``apply`` gives the leaves,
   so boosters' categorical encodings and pipelines need no special case: a
   source behind a feature pipeline gives an embedding behind the same
   pipeline. It is stored as model kind 10 (the source's kind and payload,
   then the diffusion time, eigenvalues and leaf vectors), an additive change
   without a format version bump, as the pipeline kind was. Components beyond
   the kernel's rank get eigenvalue 0 and a zero column, with a warning in
   Python, rather than an error: data with few distinct rows (scikit-learn's
   checks use two) would otherwise fail to fit. In Python the class is a
   meta-estimator (``estimator=None`` means ``RandomTreesEmbedding()``, whose
   depth 5 gave the best embeddings of the depths tried); the parameters of a
   nested estimator are saved by class name and parameters and rebuilt on load.
   JavaScript loads these models and computes ``transform``; fitting them there
   is planned.

ADR-39 — Adversarial random forests: a generative density for mixed tables
   ``AdversarialRandomForest`` implements adversarial random forests (Watson,
   Blesch, Kapar & Wright, AISTATS 2023): a random forest is retrained against
   synthetic rows drawn from its own leaves until it can no longer tell them
   from the data, and every leaf then models the features as independent
   (truncated normals for numerical features, frequencies for categories). It
   fills what ``DensityForest`` leaves out: categorical features, missing
   values and sampling. It is preferred to generative forests (Nock &
   Guillame-Bert, ICML 2023) because it reuses the supervised forest learner
   unchanged; generative forests stay a possible addition if synthetic-data
   benchmarks show a gap.

   The discriminator is the existing ``RandomForest`` (two classes, bootstrap,
   out-of-bag accuracy as the stopping rule), so binning, categorical splits
   and missing-value directions come for free. Missing values are first-class
   (the paper does not handle them): a leaf stores its share of missing values
   per feature, and only leaves that missing values reach (the default
   direction of every split on the feature) get one, so each tree still
   integrates to one. Leaves with fewer than ``min_samples_leaf`` real rows are
   removed by deleting the split that isolates them, the sibling subtree taking
   over the region, rather than by stopping growth: growth counts real and
   synthetic rows alike. Shares of categories and missing values are
   m-estimates (``smoothing`` pseudo-rows spread by the overall frequencies),
   because plain frequencies gave a held-out log-likelihood of minus infinity
   on about 1% of the test rows of mixed datasets; the overall shares are kept,
   unlike a uniform pseudo-count, which doubled the share of missing values in
   small leaves. Standard deviations are floored at ``1e-3`` of the feature's:
   larger floors of ``1e-2`` to ``1e-1`` lowered the held-out log-likelihood on
   every real dataset tried, whose integer-valued columns make leaves of tied
   values, by up to 25 nats (house_sales), and raised it on smooth simulations by
   at most 0.05.

   A model stores its pruned trees (leaf value: coverage) and one block of
   parameters per leaf, model kind 11, additive: no version bump. ``sample``
   draws from one random stream per block of 1 024 rows, so samples depend on
   the seed and not on ``n_jobs``; in Python they come back in the training
   data's format (categories as labels). Conditional densities and sampling
   (imputation), sampling from JavaScript, and ONNX export (which has no
   sampling) are not offered.

ADR-40 — Causal and survival forests on a builder of their own
   ``CausalForest`` and ``SurvivalForest`` implement causal forests (Wager &
   Athey, JASA 2018) and survival forests in the form of generalized random
   forests (Athey, Tibshirani & Wager, Annals of Statistics 2019): trees on
   subsamples drawn without replacement, honest leaves, and predictions
   through forest weights, with confidence intervals from little bags for
   causal forests. Causal survival forests, rank-weighted average treatment
   effects and calibration tests are left for later.

   Their split statistics do not fit the gradient learner of the other
   supervised models (rule 3): a causal forest relabels the rows of every node
   from the node's own slope, and a survival forest scores the log-rank
   statistic on the node's event times. So ``models::grf`` holds a second,
   small builder, generic over a ``Criterion`` (the width of a statistics
   vector, the node's state, how a row adds to a bin, the gain of a split): a
   node builds one histogram per candidate feature over the binned features
   and scans it, numerical thresholds with missing values sent to either side
   and categories ordered by the criterion's key. Splits are ``tree::Split``
   values, so prediction, leaf indices, gain importances and the native format
   of trees are shared. The histograms are rebuilt per node (no subtraction:
   node statistics change with the node). A causal node needs only five moments
   per bin, so its search costs what a regression tree's does; a survival node
   groups its event times into at most 128 intervals of equal event counts so
   that a bin stays a fixed-size vector.

   Leaves that no estimation row reaches are removed after growth (the split
   above goes, as for adversarial forests), rather than constraining the
   search. Causal leaves store four moments, so a prediction averages
   ``4 × n_trees`` numbers; survival leaves store their estimation rows (one
   CSR table per tree), and the model keeps the training durations, events
   and weights to rebuild weighted Kaplan–Meier or Nelson–Aalen curves. A causal
   forest keeps its training outcomes, treatments, nuisance estimates and
   out-of-bag effects for doubly robust average effects. The nuisance estimates
   come from the existing ``RandomForest`` on half-samples, out of bag. Model
   kinds 12 and 13, additive: no version bump. ONNX export is unsupported
   (curves and variance estimates are not tree-ensemble outputs).

   The bindings pass the treatment interleaved with the outcome (``n × 2``, or
   ``n × 4`` with given nuisance estimates, a column of NaN asking for an
   estimate) and the censoring through the censoring bounds of probabilistic
   regression, so the C ABI and the binding signatures are unchanged. Survival
   defaults differ from the reference implementation (leaves of 5 rows and
   ``sqrt(p)`` candidate features instead of 15 rows and nearly all features):
   leaves of 15 left a 137-row dataset unsplit, and the measured concordance
   is on :doc:`../algorithms/survival`.

ADR-41 — Bazel builds and tests every target, cached locally
   ``make test`` and ``make lint`` go through Bazel (``MODULE.bazel``, one
   ``BUILD.bazel`` per package), so a change rebuilds and retests only what it
   can affect, and an unchanged target comes from a local cache that survives
   ``bazel clean`` and is shared by every checkout, worktree and branch
   (``~/.cache/bamboo_forest``; CI restores it with ``actions/cache``). Source
   code and tests are unchanged: the same 210 Rust, 1 236 pytest, 11 Node.js
   cases and the interop check run, with the same outcomes
   (``scripts/test_counts.py`` counts them after ``make test``).

   Granularity follows what changes together. The core is one crate (rule 1),
   so its unit tests are one target, and every file of ``tests/`` another.
   pytest runs once per file of ``python/tests`` (``bazel/pytest.bzl``: a
   Python-only change reruns only Python files, and a new test file needs no
   BUILD change), from ``python/`` in the runfiles with ``pyproject.toml``, so
   collection, ids and doctests are those of ``pytest tests/``. The wasm module
   is the cdylib built for ``wasm32-unknown-unknown`` by a platform
   transition (``bazel/wasm.bzl``), whatever the host. Clippy runs as an
   aspect (``--config=lint``), cached per crate, with the ``[lints]`` of the
   manifests and the MSRV of the core (``bazel/version.bzl``, checked against
   ``Cargo.toml`` by ``make versions``).

   Toolchains are pinned and downloaded, so cache keys do not depend on the
   machine: rustc 1.99.1 (also for wasm32), Python 3.12 with the test
   dependencies locked in ``python/requirements_lock.txt`` (``make lock``, from
   ``python/requirements.in``), Node.js 24. Actions see a fixed ``PATH``.
   Rust compiles with ``-c opt`` like ``cargo test --release``, but without
   LTO: a change to the core rebuilds about 40 s faster (2 min 10 s against
   2 min 54 s for every test), and models are byte-identical either way (18
   model kinds saved by both builds and by the 0.7.0 wheel). ``--config=release``
   (``make test-release``, a release step) adds the thin LTO and single codegen
   unit of Cargo's ``release`` profile, in a configuration cached apart. The
   wasm module always gets fat LTO, like Cargo's ``wasm`` profile: it costs
   about 13 s, in the wasm32 configuration only, and brings the module from
   1.80 MB to 1.65 MB.

   Three tests read files through ``Path(__file__).resolve()``, which leaves the
   runfiles for the source tree. Their inputs are declared all the same, so a
   change reruns them. ``scripts/interop_check.py`` writes next to ``js/src``
   and loads ``js/wasm``, so ``bazel/interop_test.py`` runs it from a private
   copy with the Bazel-built module, and ``node --test`` keeps symlinks
   (``--preserve-symlinks``) so that ``js/src/wasm.ts`` loads that module too.

   Cargo stays the manifest of record: ``Cargo.lock`` feeds the third-party
   crates (``crate_universe``), and maturin, Cargo and npm still build the
   release artifacts (``make dev``, ``make wasm``, ``make dist``; ADR-18) and
   ``make bench`` (comparable timings). The core keeps zero dependencies:
   Bazel rulesets are build tools, not crates.

ADR-42 — Defaults chosen on TabArena-Lite: honest classification forests, boosters that count their trees and combine high-cardinality features
   Defaults are chosen on the 51 datasets of TabArena-Lite
   (``benchmarks/defaults.py``, :doc:`../algorithms/defaults`), by the geometric
   mean of error ratios over datasets with TabArena's metrics. Two defaults
   come out of it; the other candidates (extra trees, oblique splits, larger
   leaves, fewer features, split-score noise, ordered boosting, a learning
   rate that grows with the data as CatBoost's) gained less or nothing, cost
   features, or both, and stay options.

   Classification forests have honest leaves, 20% of each tree's rows held
   out to estimate the class frequencies: 9.5% less error over the datasets
   (34% less multiclass log loss), at 0.92 times the fit time. Fully grown
   trees vote 0 or 1; held-out frequencies are graded. Regression forests
   stay adaptive (level), and the honest fraction of forests defaults to 0.2.
   The Python classifier's ``honest`` is ``None`` (the core's default, honest
   for classification) rather than ``True``, because distributed fits cannot
   hold rows out: they grow adaptive leaves unless ``honest`` is given, and
   reject ``honest=True`` as before. ``models::arf`` pins adaptive leaves: its
   leaves are the density's support. ``honest=False`` restores scikit-learn's
   forests.

   Boosters choose their number of trees (``n_iter`` absent, ``null`` or
   ``"auto"``; Python ``n_estimators="auto"``): early stopping on 10% of the
   rows held out (stratified by class, whole query groups for ranking), then a
   refit on every row with 1.1 times the best number of trees; with an eval
   set, early stopping on it and the best iteration kept. 3.9% less error
   than 500 trees, at 1.2 times the fit time. The best budget (learning rate
   times trees) spans less than 1 to over 200 across datasets and does not
   follow their size, so no fixed number of trees nor size-dependent rate
   can find it. The holdout lives in the core (``Booster::fit_grouped`` copies
   the two parts of the rows with ``Dataset::take_rows``, as ``float64``: the
   one exception to rule 2, for the search only), so JavaScript fits get it
   too and the target statistics of categorical features are refitted on the
   kept rows. The learning rate stays 0.08: 0.04 adds 0.7% at 3.4
   times the cost. Fewer than 200 rows, and distributed fits without an eval
   set, grow a fixed 500 trees. ``BoostConfig::default_for`` keeps a fixed
   number of trees (``auto_iterations: false``); the parameter parser applies
   the automatic default for pointwise losses only, since no ranking dataset
   was measured (``BoostRanker`` keeps 500 trees and accepts ``"auto"``).
   ``ProbabilisticRegressor`` keeps its own Python-side early stopping.

   Boosters combine their high-cardinality categorical features
   (``cat_combinations="auto"``, ``CatCombinations::Auto``): only the features
   encoded by target statistics, in subsets of up to 4 within 256
   combinations. Combining every categorical feature removes 25% of Amazon's
   error but adds 11% to 21% on datasets of few categories, which trees split
   on directly, and choosing per dataset on the held-out 10% picked wrongly
   on every fold of two of them; restricted to encoded features, the
   combinations touch 5 of 51 datasets, gain 0.5% overall (Amazon 25%) at
   1.1 times the fit time, and 18 Elo on TabArena-Lite. Like the number of
   trees, the parser applies it to pointwise losses only (``BoostRanker``
   keeps 1, ``BoostConfig::default_for`` too). The other defaults of CatBoost
   measured on top (learning rate 0.04 or 0.05, greedy log-sum borders, MVS,
   several priors, counters) gain at most 0.4%.

   All three change the default models (a breaking change before 1.0, minor
   version): predictions differ from 0.7, the native format does not (version
   11).

ADR-43 — TabArena-Lite in the README, rerun by Bazel when the library changes
   The README places the default booster and random forest on the full
   TabArena-Lite leaderboard (``benchmarks/results/tabarena.json``, drawn by
   ``examples/features/plot_tabarena.py``). The other methods' results are
   TabArena's own; ours come from ``benchmarks/tabarena/run.py``: AutoGluon
   wrappers fitting the library defaults with a plain ``fit(X, y)``, under
   TabArena's protocol (51 datasets, first split, 8-fold bagging).

   The run is the Bazel target ``//benchmarks/tabarena:results``, whose
   inputs are the built package (``//python:package_files``: the Python
   sources and the extension) and the benchmark files. A change to any of
   them reruns it (about 20 minutes on 8 cores); otherwise the result comes
   from the disk cache (ADR-41). ``make tabarena`` builds it and copies the
   result into the source tree, and ``make gallery``, which redraws the
   README figures before a release, runs it first: the chart follows every
   change of the algorithms, at no cost when there was none.

   The target is not hermetic and stays out of ``//...`` (``manual``): it
   needs the network (TabArena's results, OpenML's tasks, both cached under
   the home directory) and an environment Bazel does not build, since
   TabArena pins AutoGluon to a git commit and pulls torch.
   ``benchmarks/tabarena/requirements.txt`` locks that environment;
   ``make tabarena`` syncs it into ``~/.cache/bamboo_forest/tabarena-venv``
   with ``uv`` and the action refuses to run on a different one. As an input
   of the action, the lock also reruns the benchmark when it changes.

ADR-44 — TabArena-Lite reruns on request, its date and version under the chart
   Supersedes the last step of ADR-43: ``make gallery`` no longer runs
   ``make tabarena``. Any input of the Bazel target reruns the benchmark,
   which reaches beyond the algorithms (a release bumps the version compiled
   into the extension, a docstring edit changes a Python file), so a
   20-minute run at every release or documentation change costs more than a
   chart that may lag. TabArena-Lite now reruns only when asked
   (``make tabarena``, still cached by Bazel), and the README says how old
   the chart is: a caption under it gives the date, the Bamboo Forest version
   and the time of the run, from the metadata ``benchmarks/tabarena/run.py``
   stores with the results. ``make tabarena`` rewrites the caption
   (``benchmarks/tabarena/caption.py``) and
   ``python/tests/test_docs_consistency.py`` checks it against the stored
   results.
