Roadmap
=======

Living status list. Update it in the same change that starts or finishes an item.

Implemented
-----------

* Core: strided zero-copy views; quantile and greedy-log-sum binning; histogram
  learner with depth-wise / leaf-wise / oblivious growth, best / random
  splitters, shared / honest leaves, native categorical and missing handling;
  ordered target statistics (``OrderedTargetEncoder`` transformer) and frequency
  encoding (``FrequencyEncoder`` transformer); uniform, k-means and exact
  binners, per-feature ``max_bins`` and bins of their own for point masses
  (zero-inflated features).
* Random forest (classification, multi-output regression, OOB score, MDI
  importances); boosting (10 losses, multiclass, multi-output regression, early
  stopping, 12 metrics,
  ordered target statistics for high-cardinality categoricals, minimal variance
  sampling, split-score noise, refitted leaves for absolute-error and quantile
  losses, CatBoost's ordered boosting, combinations of 2 to 4 categorical
  features encoded by target statistics, CatBoost's several priors and counters);
  learning to rank (``BoostRanker``: YetiRank and YetiLoss, LambdaMART with
  NDCG / MAP weights, top-k or sampled pairs and both normalisations, RankNet,
  XE-NDCG, query RMSE, query softmax; NDCG, MAP, MRR, ERR, precision@k,
  recall@k and query AUC metrics; distributed with groups kept on one worker;
  also in JavaScript);
  NGBoost-style probabilistic regression with 20 distributions (hurdle gamma / log-normal included) (CDF, quantiles,
  prediction intervals, CRPS) and multivariate normal / Student-t outcomes
  (Cholesky-factored precision, closed-form Fisher information); isolation forest (standard, extended, generalized and SCiForest,
  sample weights); random trees
  embedding; density estimation forests (one class; a single tree is
  ``n_estimators=1``, ADR-23); spectral embeddings of the kernel of any forest,
  booster, probabilistic regressor, adversarial random forest or random trees
  embedding (``ForestSpectralEmbedding``, the encoder of
  random forest autoencoders; Nyström extension as leaf vectors, loaded and
  applied from JavaScript too; ADR-38).
* Adversarial random forests (``AdversarialRandomForest``): density and
  generator for mixed tables, with categorical features and missing values;
  samples in the training data's format; densities loaded and evaluated from
  JavaScript too (ADR-39).
* Causal forests (``CausalForest``): heterogeneous treatment effects of binary
  or continuous treatments with confidence intervals, out-of-bag nuisance
  estimates, doubly robust average effects (all, treated, control, overlap);
  survival forests (``SurvivalForest``): log-rank splits, Kaplan–Meier and
  Nelson–Aalen curves through forest weights, restricted mean survival times,
  Harrell's concordance index; both honest generalized random forests, loaded
  and evaluated from JavaScript too (ADR-40).
* Feature importance namespace (``bamboo_forest.importance``): mean decrease in
  impurity with per-tree shares, permutation importance of input columns or
  groups of them (any core metric, log-likelihood or CRPS; computed in the
  core) and SHAP explanations with the model's feature values; charts with
  optional matplotlib (``bamboo_forest.plotting``: bars, permutation boxes,
  method comparison, SHAP beeswarm, dependence, waterfall, interactions).
* Feature effects (``bamboo_forest.inspection``): ICE curves, partial
  dependence, accumulated local effects, conditional means and missing-value
  predictions of input columns, computed in the core; one-feature and grid
  charts (ADR-34); a self-contained interactive view for notebooks and pages
  (ADR-35). Planned: two-way partial dependence of feature pairs.
* Training history of boosters and probabilistic regression: training and
  validation loss and eval metrics after each iteration, stored with the model
  (``training_history_``, ``plotting.plot_training_history``; ADR-36). Early
  stopping on several metrics (first, any or all of them) and with a function
  of the user's own (ADR-37).
* Exact SHAP values (path-dependent and interventional) and SHAP interaction values (TreeSHAP) for forests, boosters
  and probabilistic regression; leaf indices (``apply``), one-hot leaf embeddings
  and proximities (in bag, or out of bag for bagged forests); monotone and
  interaction constraints for every growth policy; quantile regression forests;
  right-, left- and interval-censored targets (survival) in probabilistic
  regression; density forests
  with a random splitter and a background tail; linear leaves (distribution
  elements); cross-validated pruning of
  density trees.
* Sparse oblique splits (SPORF, Tomita et al. 2020; ``oblique``) for forests,
  boosters, rankers and probabilistic regression, every growth policy, in bin,
  raw or standardized space (ADR-30); random oblique cuts for random trees
  embeddings and random rotations for density forests (ADR-31).
* Native binary format (versioned, checksummed, metadata); Python ↔ JS interop;
  exact ONNX export of forests, boosters (including target statistics) and
  isolation forests.
* Python package (numpy, pandas, polars, mappings, vector and text features,
  label by column name, pickle); TypeScript package for Node and browsers.
* Feature pipelines in the core, stored with the model (ADR-19): geographic
  features from latitude / longitude or point-geometry columns against layers
  of WKT / WKB / GeoJSON geometries (region of the first or of every containing
  polygon, region of the nearest geometry within a maximum distance, distance in
  metres to the nearest geometry; several calcers per layer share its
  geometries), in Python and JavaScript;
  text tokenised by the pipeline, with word n-grams (text input in JavaScript,
  ADR-20); Arrow tables as input through the PyCapsule interface, zero-copy for
  primitive columns (ADR-21).
* Distributed fits of random forests, boosting and rankers (ADR-25, ADR-27): exact reductions over
  workers connected by a std-only TCP ring (``collective``), counter-based row
  sampling independent of the number of workers, binning on the driver from a
  sample, a per-worker memory limit (:doc:`../algorithms/distributed`). Spark
  front end (``bamboo_forest.spark``: barrier stage over Arrow batches,
  ``transform``), Dask front end (``bamboo_forest.dask``: one worker per Dask
  worker on the partitions it holds) and Ray front end (``bamboo_forest.ray``:
  placement group over the Dataset's blocks), on a framework-neutral layer
  (``bamboo_forest.distributed``, with a driver-side TCP rendezvous); rows
  numbered by their position in the input, so sampled models do not depend on
  the layout (:doc:`../user_guide/distributed`).
* Documentation site in the layout of the scientific Python projects
  (pydata-sphinx-theme) with an example gallery run at build time
  (sphinx-gallery): twelve applications on real datasets (OpenML and scikit-learn
  loaders) and seventeen feature scripts on synthetic data, whose figures are
  also the README gallery (``make gallery``, run by the tests). Each class's API
  entry lists the examples that use it.
* Default-parameter benchmark on twelve real datasets against scikit-learn, CatBoost,
  LightGBM, XGBoost and NGBoost (``benchmarks/real_data.py``), drawn in the README.
* The default booster and random forest on the full TabArena-Lite leaderboard, drawn
  in the README with the date and version of the run, rerun on request
  (``make tabarena``, Bazel-cached; ADR-43, ADR-44).
* Bazel build and tests with pinned toolchains and a local cache: one target per
  Rust, Python and JavaScript test file, clippy as a cached aspect (ADR-41).
* Defaults chosen on the 51 datasets of TabArena-Lite (``benchmarks/defaults.py``,
  ADR-42): classification forests with honest leaves, boosters that choose their
  number of trees (early stopping on held-out rows, then a refit on every row)
  and combine their high-cardinality categorical features
  (``cat_combinations="auto"``); :doc:`../algorithms/defaults`.

Planned
-------

Data
   Arrow input in JavaScript.
Trees / boosting
   Greedy (in-tree) categorical combinations, as CatBoost's
   ``max_ctr_complexity``, including the numerical and one-hot splits of the
   tree (CatBoost's default and 4-way static combinations are level on
   Amazon, AUC 0.8804 against 0.8801, but with pairs only CatBoost leads, 0.879
   against 0.875, and it is 3 to 4 times slower; see :doc:`../algorithms/boosting`);
   faster oblivious levels
   (histogram pooling); an automatic number of trees for ``BoostRanker`` and
   ``ProbabilisticRegressor`` once measured on ranking and distributional
   datasets (ADR-42).
Distributed fits
   A ``pyspark.ml`` Estimator / Model wrapper for ML pipelines; Ray tasks
   placed next to the blocks they read; vector and tensor columns for Dask and
   Ray; local
   subtrees for deep forests (PLANET's in-memory phase: once a node is small,
   gather its rows on one worker instead of reducing a histogram per node);
   one reduction per level for depth-wise trees; ``float32`` histogram messages;
   isolation forests, embeddings and density forests (trees on samples);
   distributed versions of the rejected features where an exact form exists
   (honest leaves, quantile forests).
Oblique splits
   Distributed fits (thresholds from projections bucketed on the driver's
   sample), interaction constraints (directions within one group), a faster
   threshold search in bin space (counting sort of the integer projections).
Learning to rank
   Unbiased LambdaMART (position-bias estimation from clicks, Hu et al. 2019);
   StochasticRank; pairwise leaf estimation (YetiRankPairwise /
   PairLogitPairwise); LambdaLoss metric-driven bounds; LambdaMART weights for
   ERR and MRR; sampling whole groups.
Probabilistic regression
   Mixtures, hurdle counts, separate trees per parameter.
Density
   The improvements listed in :doc:`../algorithms/unsupervised`.
Causal and survival forests
   Causal survival forests (effects on restricted mean survival times under
   censoring); rank-weighted average treatment effects and calibration tests of
   the effects; best linear projections; clustered standard errors; instrumental
   and quantile forests on the same builder; variance estimates of survival
   curves.
Adversarial random forests
   Conditional densities and conditional sampling given observed columns
   (imputation: keep the leaves consistent with the evidence, reweight them by
   its likelihood); sampling from JavaScript; generative forests (Nock &
   Guillame-Bert, ICML 2023) if synthetic-data benchmarks show a gap.
Spectral embeddings
   Fitting them from JavaScript (a ``spectral`` export taking a loaded model);
   ONNX export of the encoder (an averaging ``TreeEnsembleRegressor`` with
   ``n_components`` targets) for forest and random trees embedding sources.
Distribution
   ONNX export of extended isolation forests; the first PyPI / npm release
   (``.github/workflows/release.yml`` builds and smoke-tests abi3 wheels for
   manylinux x86_64 / aarch64, macOS x86_64 / arm64 and Windows x64, the sdist and
   the npm tarball, and publishes them from a ``v*`` tag once the ``pypi`` trusted
   publisher and the ``NPM_TOKEN`` secret are configured).

Not planned
-----------

Decoders of random forest autoencoders
   ``ForestSpectralEmbedding`` is the encoder only. Decoding (nearest
   neighbours in the embedding, then sampling in the intersection of their
   leaves, or a constrained optimisation over leaf assignments) needs the
   training rows, a nearest-neighbour index and leaf-region sampling at
   prediction time, for a use (reconstruction) the project does not target
   (ADR-38).

GOSS sampling
   Gradient-based one-side sampling (Ke et al., NeurIPS 2017) is unstable in practice (its
   estimate of the split gain has a high variance at small sampling rates).
   Minimal variance sampling (``sampling="mvs"``) already covers gradient-based
   subsampling with a lower variance.
Multi-token categorical-set splits
   Splits on "contains any of the tokens in *S*" need a set-valued column
   kind, a split condition, a greedy search that rescans rows for every candidate
   token (histograms cannot score a union of tokens) and support in prediction,
   SHAP, the native format and every growth policy. Text (and ``mode="all"``
   geographic regions) already become 0/1 features, one token per split; a set
   split mainly saves splits on synonyms, too little for its cost.
One-hot encoder as a transformer
   Bamboo Forest's models split on categorical features natively (one-vs-rest splits up
   to ``max_cat_onehot`` categories), so they never need one-hot inputs. Encoding
   features for other models is left to general-purpose one-hot encoders.
