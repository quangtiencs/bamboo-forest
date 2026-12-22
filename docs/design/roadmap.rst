Roadmap
=======

Living status list. Update it in the same change that starts or finishes an item.

Implemented
-----------

* Core: strided zero-copy views; quantile and greedy-log-sum binning; histogram
  learner with depth-wise / leaf-wise / oblivious growth, best / random
  splitters, shared / honest leaves, native categorical and missing handling;
  ordered target statistics (``OrderedTargetEncoder`` transformer) and frequency
  encoding (``FrequencyEncoder`` transformer).
* Random forest (classification, multi-output regression, OOB score, MDI
  importances); boosting (9 losses, multiclass, early stopping, 12 metrics,
  ordered target statistics for high-cardinality categoricals, minimal variance
  sampling);
  NGBoost-style probabilistic regression with 16 distributions (CDF, quantiles,
  prediction intervals, CRPS); isolation forest (standard and extended, sample
  weights); random trees
  embedding; density estimation trees and forests.
* Exact SHAP values and SHAP interaction values (TreeSHAP) for forests, boosters
  and probabilistic regression; leaf indices (``apply``); monotone and
  interaction constraints for every growth policy; quantile regression forests;
  right-censored targets (survival) in probabilistic regression; density forests
  with a random splitter and a background tail; cross-validated pruning of
  density trees.
* Native binary format (versioned, checksummed, metadata); Python ↔ JS interop;
  exact ONNX export of forests and boosters.
* Python package (numpy, pandas, polars, mappings, vector and text features,
  label by column name, pickle); TypeScript package for Node and browsers.

Planned
-------

Data
   Text: multi-token categorical-set splits in the core, n-grams, text input in
   JavaScript; Arrow C data interface input;
   one-hot encoder as a transformer.
Discretisation
   Per-feature ``max_bins``; uniform and k-means binners; exact (non-binned)
   splits for small data.
Trees / boosting
   CatBoost ordered boosting, several
   permutations / priors and categorical feature combinations; GOSS sampling; random split-score noise (``random_strength``);
   leaf refitting for L1 / quantile losses (Newton leaves already beat
   scikit-learn's refitted HGB leaves on our quantile benchmark); a size-dependent
   default learning rate
   (CatBoost's log-linear rule was tried: no consistent gain without ordered
   boosting, so the default stays 0.08); interventional SHAP; faster oblivious levels
   (histogram pooling); multi-output regression boosting.
Probabilistic regression
   Zero-inflated NB, hurdle models, Tweedie, left / interval censoring, mixtures,
   separate trees per parameter.
Isolation forest
   SCiForest, generalized isolation forest.
Embeddings
   One-hot leaf embeddings as a transformer on top of ``apply`` (available on
   forests, boosters and probabilistic regression), forest proximities.
Density
   Smooth leaves, the improvements listed in
   :doc:`../algorithms/unsupervised`.
Distribution
   ONNX export of isolation forests (custom score post-processing) and of
   target-statistics boosters (as a preprocessing graph); PyPI and npm publishing (wheels via maturin, CI matrix).
