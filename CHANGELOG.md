# Changelog

Every release of Bamboo Forest, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may
break the API). Each section is also the release's notes on
[GitHub](https://github.com/quangtiencs/bamboo-forest/releases).

## [0.8.0] - 2026-12-30

Defaults that need no tuning: boosters choose their number of trees from the
data and combine high-cardinality categorical features, classification
forests have honest leaves. On the 51 datasets of TabArena-Lite, against the
0.7 defaults, the default booster rises from 1154 to 1309 Elo (CatBoost's
default: 1339) and the default forest from 1008 to 1049 (scikit-learn's:
1000); `docs/algorithms/defaults.rst` gives the protocol and every variant
measured. Default predictions change for these models and for probabilistic
regression; the native format stays version 11.

### Changed

- `BoostClassifier` and `BoostRegressor` default to `n_estimators="auto"`:
  boosting stops early on 10% of the rows held out (stratified by class),
  then refits on every row with 1.1 times the best number of trees; with an
  `eval_set` it stops early on it and keeps the best iteration. At most 5000
  trees; below 200 rows, and in distributed fits without an eval set, 500.
  Against 500 trees: 3.9% less error on TabArena-Lite, better on 40 datasets
  and worse on 9, for 1.2 times the fit time overall, but much longer fits
  where a dataset wants thousands of trees (covertype, 100 000 rows: 4570
  trees in 131 s, accuracy 0.852 -> 0.913). `n_estimators=500` restores the
  0.7 boosters. JavaScript fits get it too (`n_iter: "auto"`).
- `BoostClassifier` and `BoostRegressor` default to `cat_combinations="auto"`:
  the features encoded by target statistics (over 16 categories) are combined
  in subsets of 2 up to 4, at most 256 combinations. It touches 5 of the 51
  datasets and removes 25% of Amazon's error; combining every categorical
  feature (an integer, as before) loses 1.2% overall. `BoostRanker` keeps 1.
- `RandomForestClassifier` defaults to `honest=None`: 20% of each tree's rows
  estimate the class frequencies of its leaves. 9.5% less error than the 0.7
  forests (34% less multiclass log loss), better on 30 datasets and worse on
  7, at 0.92 times the fit time. Distributed fits keep adaptive leaves;
  `honest=False` restores the 0.7 forests. Regression forests are unchanged.
- The README charts the default booster and forest on the full TabArena-Lite
  leaderboard, and its twelve-dataset benchmark was rerun: the booster has
  the best mean rank in classification and the second in regression, behind
  CatBoost.

### Fixed

- `ProbabilisticRegressor` no longer depends on the units of the target. The
  natural gradient used an absolute ridge, which halved the location steps
  of a normal at a scale of 1000 and stalled them beyond (on house prices,
  1000 trees barely moved the prediction from the mean), and the split
  search was led by whichever parameter had the largest gradients. Scaling
  `y` now scales the predicted distribution and changes nothing else. Fitted
  models differ, also for targets of unit scale: on the README's regression
  datasets the held-out likelihood improves on three (california 0.448 ->
  0.411) and worsens slightly on two (bike_sharing 0.024 -> 0.032).
- The CDF of the negative binomial distribution (`predict_cdf`, quantiles,
  intervals) is accurate when the dispersion `alpha` is near zero, where it
  tends to the Poisson CDF.

### Compatibility

- Models saved by 0.7 load and predict exactly as before, and 0.7 reads
  models saved by 0.8 (format version 11).
- Default boosters with two or more categorical features of over 16
  categories cannot be exported to ONNX; the error says to fit with
  `cat_combinations=1`.
- To reproduce 0.7 fits: `n_estimators=500, cat_combinations=1` for
  boosters, `honest=False` for classification forests. Probabilistic
  regression has no switch back.

## [0.7.1] - 2026-12-27

The library is unchanged: same models, parameters, predictions and native
format (version 11) as 0.7.0. This release changes how Bamboo Forest is built
and tested from a clone.

### Changed

- Tests and lints run through Bazel (`make test`, `make lint`) with pinned
  toolchains and a local cache: a second `make test` reruns only the test
  files a change can affect (one target per Rust, Python and JavaScript test
  file); unchanged, it takes under a second. The same test cases run as for
  0.7.0 (1466 on CI), with the same outcomes. `make test-release` runs them on binaries
  built like the released ones (thin LTO). Working from a clone now needs
  [Bazelisk](https://github.com/bazelbuild/bazelisk); wheels, the sdist and
  the npm package are still built by Cargo, maturin and npm.

### Compatibility

- Models saved by 0.7.0 and 0.7.1 in the native format are byte-identical,
  and each version loads the other's files (ONNX exports differ only in the
  producer version they record).

## [0.7.0] - 2026-12-26

Two models in the form of generalized random forests (Athey, Tibshirani &
Wager, Annals of Statistics 2019): causal forests for heterogeneous treatment
effects with confidence intervals, and survival forests for right-censored
durations. Nothing changes for existing models: the native format stays
version 11, and files of 0.6 load unchanged.

### Added

- `CausalForest` (Wager & Athey, JASA 2018): the conditional average effect
  `τ(x)` of a binary or continuous treatment, `fit(X, y, treatment)`. Outcome
  and treatment are centred on out-of-bag forest estimates (or on `y_hat` /
  `treatment_hat`, e.g. known propensities), trees split on the gradient
  criterion of generalized random forests and are honest. `predict(X,
  return_std=True)` and `predict_interval` give pointwise confidence
  intervals from little bags; `average_treatment_effect` gives doubly robust
  average effects over all, treated, control or overlap-weighted rows, with
  standard errors; `oob_prediction_` the out-of-bag effects. On the
  simulations of Wager & Athey (2 000 and 8 000 rows), against EconML 0.17's
  `CausalForestDML`: effect RMSE 1% to 6% lower, the same 95% coverage
  (84% to 92%), and 4 to 6 times faster.
- `SurvivalForest`: survival curves `P(T > t | x)` from durations and
  right-censoring flags, `fit(X, y, censored)`. Log-rank splits, honest
  trees, Kaplan-Meier (default) or Nelson-Aalen curves through forest weights:
  `predict_survival`, `predict_cumulative_hazard`, `predict` (restricted mean
  survival time) and `score` (Harrell's concordance index, also the function
  `concordance_index`). On five clinical datasets, against scikit-survival
  0.28's `RandomSurvivalForest`: the same concordance (higher on three, no gap
  above 0.007), a slightly higher integrated Brier score on three, and 9 to 49
  times faster. Defaults differ from the reference implementation (leaves of
  5 rows, `sqrt(p)` candidate features), measured on the same datasets.
- Both take categorical columns and missing values natively, the treatment
  or the censoring flags by column name (`fit(df, "y", "w")`), give split-gain
  importances (`feature_importances_`, `importance.mdi`), partial dependence
  and leaf indices, are saved and pickled, and load, fit and predict in
  JavaScript (`bb.fit("causal", x, {y, treatment})`, `bb.fit("survival", x,
  {y, censored})`). There is no ONNX export, permutation importance or SHAP.
- Gallery figures: effects with their confidence band and doubly robust
  averages against a naive difference in means; survival curves against the
  truth, and what treating censored rows as events does.

### Compatibility

- Causal and survival forests are new model kinds of format version 11:
  Bamboo Forest 0.6 cannot read them, and every other model is saved exactly
  as before.

## [0.6.0] - 2026-12-26

Two unsupervised models: spectral embeddings of the kernel of any tree model
(the encoder of random forest autoencoders) and adversarial random forests,
a density and generator for mixed tables whose leaves make good label-free
embeddings. Nothing changes for existing models: the native format stays
version 11, and files of 0.5 load unchanged.

### Added

- `ForestSpectralEmbedding`: a few dense coordinates in which samples are
  close when they share leaves, the encoder of random forest autoencoders
  (Vu, Kapar, Wright & Watson, NeurIPS 2025). The diffusion map
  (`n_components`, `diffusion_time`) of the kernel of a random forest,
  booster, ranker, probabilistic regressor, adversarial random forest or, by
  default, totally random trees; computed by a block Krylov eigensolver that
  never forms the n x n kernel (100 trees and 10 components on 100 000 rows
  of 10 features: 4.8 s on an Apple M2). New samples are
  embedded by one prediction (`transform`); `eigenvalues_` gives the scale of
  each component. Models are saved and pickled, and load and embed in
  JavaScript too. On the digits, a 5-nearest-neighbour classifier on 10
  components reaches 0.916 accuracy with random trees, 0.936 with an
  adversarial random forest, 0.962 with a supervised forest.
- `AdversarialRandomForest` (Watson, Blesch, Kapar & Wright, AISTATS 2023): a
  random forest retrained against synthetic rows drawn from its own leaves
  until it can no longer tell them from the data. Takes numerical and
  categorical columns with missing values; gives densities and
  log-likelihoods (`density`, `score_samples`, evaluated in JavaScript too),
  synthetic rows (`sample`, in the format of the training data: pandas or
  polars frames with their categories, Arrow tables, mappings or numpy
  arrays) and a label-free source for `ForestSpectralEmbedding`. Its held-out
  log-likelihood beats `DensityForest` on the numerical columns of all 11 real
  datasets of the benchmark, by 2.4 to 47; models trained on its synthetic
  rows score 0.02 to
  0.07 AUC below models trained on the real rows. Sampling is not offered in
  JavaScript, and there is no ONNX export.
- A gallery figure: a linear classifier on forest embeddings fitted without
  labels (random tree leaves, spectral embeddings of axis-aligned or oblique
  random trees and of an adversarial random forest) on moons, rings and
  spirals.

### Compatibility

- Spectral embeddings and adversarial random forests are new model kinds of
  format version 11: Bamboo Forest 0.5 cannot read them, and every other model
  is saved exactly as before.

## [0.5.0] - 2026-12-26

Feature importance and feature effects in their own namespaces, with
optional matplotlib charts and an interactive view for notebooks; the
training history of boosters; early stopping on several metrics or by a rule
of your own. `evals_result_` changes shape (see *Changed*) and models are
saved in format 11, which Bamboo Forest 0.4 cannot read.

### Added

- `bamboo_forest.importance`, one namespace for feature importance: `mdi`
  (mean decrease in impurity with per-tree shares), `permutation` (score drop
  when an input column, or a named group of columns, is shuffled; any metric,
  log-likelihood or CRPS; deterministic and independent of `n_jobs`) and
  `shap` (SHAP values with the model's feature values, output names and
  optional interaction values). Each returns the scores with what they were
  computed from.
- `bamboo_forest.plotting` (optional matplotlib: `pip install
  bamboo_forest[plot]`): importance bars, permutation box plots, method
  comparison, SHAP beeswarm, dependence, waterfall and interaction heat map;
  every chart takes `ax` or `figsize`, labels its axes and uses the tight
  layout.
- `bamboo_forest.inspection.partial_dependence`: feature effects of any
  model on a sample of rows: ICE curves, partial dependence, accumulated
  local effects, mean prediction and mean target near each value, and the
  prediction with the feature missing, for numerical and categorical input
  columns. Computed in the core, in parallel over the grid, independent of
  `n_jobs`; ICE curves are summarized (quantiles, spread) as they are
  computed and only `n_ice` of them kept, so memory does not grow with the
  rows; `PartialDependence.importance` scores features by the spread of their
  partial dependence.
- `plotting.plot_partial_dependence` and `plot_partial_dependence_grid`: one
  panel per feature with ICE curves, the band of the middle 80% of them,
  partial dependence, ALE, conditional means, a histogram of the feature and
  a missing-value panel; centred ICE (`centered=True`), every class of
  multi-class models, a shared vertical scale across panels.
- An interactive view of feature effects: `PartialDependence` displays
  itself in notebooks and `PartialDependence.to_html` writes a standalone
  page, with a searchable feature list, a toggle per curve, output and
  centring choices, a shared scale, tooltips and dark mode; self-contained
  HTML, no dependency or network.
- `training_history_` on boosters (`BoostRegressor`, `BoostClassifier`,
  `BoostRanker`) and `ProbabilisticRegressor`: the loss on the training rows
  and on the validation rows after each iteration, and the eval metrics, with
  their names; stored with the model. `plotting.plot_training_history` draws
  them with the best iteration of early stopping.
- Early stopping on several metrics: `eval_metric` takes a list (the first one
  chooses the best iteration), `early_stopping_rule` stops training when the
  first, any or all of them stop improving, and `tolerance` takes one value
  per metric. Metrics with a parameter are named with it: `"pinball:0.9"`,
  `"huber:1.0"`, `"tweedie_deviance:1.5"` (also in permutation importance).
- `early_stopping`: a function of your own, called after each iteration with
  a `StopInfo` (losses, metrics, best iteration so far, history), returns the
  iteration to keep to stop training; boosters (in distributed fits too, run
  by the first worker) and `ProbabilisticRegressor`.
- The `features` prediction view (Python and JavaScript): the values of the
  model's features, derived ones included.
- `feature_names_` on every fitted estimator: the names of the model's
  features (inputs, vector dimensions, then text and geographic features), in
  the order of `feature_importances_` and of the columns of `shap_values`.

### Changed

- **Breaking:** `evals_result_` of boosters is a dict of the same curves as
  `training_history_`, by data set then metric name:
  `{"train": {"log_loss": ...}, "validation": {"log_loss": ..., "auc": ...}}`,
  instead of the list of eval metric values (now
  `evals_result_["validation"][metric]`, or
  `training_history_.validation_metric`). `ProbabilisticRegressor` gains it.
- The documentation uses pydata-sphinx-theme and has an example gallery run at
  build time: ten applications on real datasets (OpenML and scikit-learn
  loaders) next to the feature scripts on synthetic data, which move to
  `examples/features/`.

### Compatibility

- Native format version 11: boosters and probabilistic regressors store their
  training log. Files of version 10 and older still load (with an empty
  history); older versions of Bamboo Forest cannot read version 11.

## [0.4.1] - 2026-12-25

0.4.0 was tagged first, but its build waited for a macOS runner and was
cancelled, so 0.4.1 reached PyPI first; 0.4.0 was published later from the
same tag.

### Changed

- The README (shown on PyPI and npm) lists sparse oblique trees and
  distributed training on Spark, Ray and Dask among the main features.

### Compatibility

- Same models, parameters and native format (version 10) as 0.4.0.

## [0.4.0] - 2026-12-25

### Added

- Sparse oblique splits (Tomita et al., *Sparse Projection Oblique Randomer
  Forests*, JMLR 2020) for random forests, boosters, rankers and probabilistic
  regression, with every growth policy: `oblique=True` adds random sparse
  directions `±x_i ± x_j ...` to the axis-aligned candidates of every node.
  `oblique_space` (`"bin"` by default, `"raw"`, `"standardized"`),
  `oblique_features` and `oblique_projections` tune them. Oblique forests
  reach AUC 0.89 instead of 0.72 on sparse parity, and gain 0.002 on average
  over 11 real datasets (10 wins), at 1.6 to 2 times the fit time (boosters
  about 4 times); `benchmarks/oblique.py`.
- `RandomTreesEmbedding(oblique=True)`: random cuts along sparse combinations
  of features. Off by default: with a linear model on the leaves it lost on 10
  of 11 real datasets.
- `DensityForest(rotation=True)`: each tree is grown on standardized features
  turned by a random rotation of its own, which helps smooth, correlated
  densities (10-D Gaussian held-out log-likelihood -23.94 to -23.20). Off by
  default: it loses on real datasets with integer or bounded features;
  `benchmarks/unsupervised_oblique.py`.

### Fixed

- `DensityForest.score_samples` (and the core's `log_density`) is computed in
  log space: points far from the data scored `-inf` because the density
  underflowed to 0 (all of california's held-out log-likelihood was `-inf`;
  it is now -17.48).

### Compatibility

- No breaking change: new parameters are off by default, and existing
  estimators and defaults are unchanged.
- The native format moves to version 10: every model saved by 0.3 loads in
  0.4.0. A model saved by 0.4.0 cannot be loaded by 0.3 (`unsupported format
  version`), even without oblique splits.
- Oblique models have no SHAP values or ONNX export, cannot be fitted with
  monotone or interaction constraints, and are not available in distributed
  fits; these raise an error.

## [0.3.0] - 2026-12-24

### Added

- Learning to rank: `BoostRanker` in Python and JavaScript, with YetiRank and
  YetiLoss (default), LambdaMART with NDCG or MAP pair weights (top-k or
  sampled pairs), RankNet, XE-NDCG, query RMSE and query softmax.
- Ranking metrics for `eval_metric` and the new `bamboo_forest.ranking_score`:
  NDCG, MAP, MRR, ERR, precision@k, recall@k and query AUC.
- Query groups are any ids with rows in any order (`group=` array or column
  name); sample weights are per group; `validation_fraction` holds out whole
  groups.
- Distributed rankers on Spark (`group_col`), Dask and Ray keep each query
  group on one worker and grow the model a single machine grows.
- Rankers save to the native format and pickle, export to ONNX and load in
  JavaScript like any booster.
- A ranking benchmark on MSLR-WEB10K (`benchmarks/ranking.py`): the default
  ranker reaches NDCG@10 0.504, level with XGBoost (0.504), LightGBM (0.503)
  and CatBoost (0.502), in a sixth of CatBoost's fit time.

### Fixed

- Type `pandas.util.hash_array` under pandas 3.

### Compatibility

- No breaking change: existing estimators, parameters and defaults are
  unchanged.
- The native format stays at version 9: every 0.2 model loads in 0.3.0. A
  ranker saved by 0.3.0 cannot be loaded by 0.2 (it fails with
  `invalid loss`).
- Query group ids must not be missing: NaN, `None` and null ids raise an error
  instead of forming one group.

## [0.2.1] - 2026-12-24

**Not published** to PyPI or npm: one hosted macOS runner never picked up its
wheel job, so the release workflow skipped publishing. Its only change ships
in 0.3.0.

### Changed

- Publish the repository README on PyPI and npm.

## [0.2.0] - 2026-12-24

### Added

- Fit random forests and boosting on rows split across workers: exact
  reductions over a std-only TCP ring, so the model is the one a single
  machine grows.
- Train on Spark, Dask and Ray clusters (`bamboo_forest.spark`, `.dask`,
  `.ray`).
- Number rows so that row sampling does not depend on how the data is laid
  out.

### Fixed

- Workers agree on the number of concurrent trees.
- Copy unaligned numpy arrays before reading them.
- Keep rounding residues out of the noisy split contest (tree, boosting).

## [0.1.1] - 2026-12-24

### Fixed

- Oblivious trees honour `min_samples_leaf` and `min_child_weight`.
- Check the sample weights of every model and eval set.
- Probabilistic regression never takes a line-search step that raises the
  training negative log-likelihood.
- Average the out-of-bag R² over the targets of multi-output forests.
- All-zero monotone constraints constrain nothing.
- Bound every search of probabilistic regression, so that extreme parameters
  cannot hang.

## [0.1.0] - 2026-12-24

First release of Bamboo Forest: tree-based learning with a Rust core and
Python and JavaScript packages.

### Added

- Random forests (`RandomForestClassifier`, `RandomForestRegressor`): bagging
  with out-of-bag scores, extra trees, honest trees, quantile regression
  forests, proximities in or out of bag.
- Gradient boosting (`BoostClassifier`, `BoostRegressor`) with ten losses,
  multi-output regression, oblivious trees by default, ordered target
  statistics with combinations of 2 to 4 categorical features, ordered
  boosting, minimal variance sampling, quantile-refitted leaves and early
  stopping.
- Probabilistic regression (`ProbabilisticRegressor`) with 20 distributions
  plus multivariate normal and Student-t, natural gradients, and right-, left-
  and interval-censored targets.
- Isolation forests (axis-parallel, extended, SCiForest and generalized cuts),
  density forests, random tree embeddings, and ordered target and frequency
  encoders.
- Data in place: numpy, pandas, polars and Arrow tables read without copying;
  numerical, categorical, text and vector features; native missing values.
- Geographic features (containing region, nearest geometry, distances to
  WKT, WKB or GeoJSON layers) stored in the model.
- Exact TreeSHAP values and interactions, one versioned binary format shared
  by Python and JavaScript, exact ONNX export of forests, boosters and
  isolation forests, and scikit-learn compatibility without depending on it.

[0.6.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/quangtiencs/bamboo-forest/releases/tag/v0.1.0
