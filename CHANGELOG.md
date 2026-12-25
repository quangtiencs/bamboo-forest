# Changelog

Every release of Bamboo Forest, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may
break the API). Each section is also the release's notes on
[GitHub](https://github.com/quangtiencs/bamboo-forest/releases).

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

[0.5.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/quangtiencs/bamboo-forest/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/quangtiencs/bamboo-forest/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/quangtiencs/bamboo-forest/releases/tag/v0.1.0
