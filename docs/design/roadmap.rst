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
  importances); boosting (9 losses, multiclass, multi-output regression, early
  stopping, 12 metrics,
  ordered target statistics for high-cardinality categoricals, minimal variance
  sampling, split-score noise, refitted leaves for absolute-error and quantile
  losses, CatBoost's ordered boosting, pairs of categorical features encoded by
  target statistics);
  NGBoost-style probabilistic regression with 20 distributions (hurdle gamma / log-normal included) (CDF, quantiles,
  prediction intervals, CRPS) and multivariate normal / Student-t outcomes
  (Cholesky-factored precision, closed-form Fisher information); isolation forest (standard, extended, generalized and SCiForest,
  sample weights); random trees
  embedding; density estimation trees and forests.
* Exact SHAP values (path-dependent and interventional) and SHAP interaction values (TreeSHAP) for forests, boosters
  and probabilistic regression; leaf indices (``apply``), one-hot leaf embeddings
  and proximities (in bag, or out of bag for bagged forests); monotone and
  interaction constraints for every growth policy; quantile regression forests;
  right-, left- and interval-censored targets (survival) in probabilistic
  regression; density forests
  with a random splitter and a background tail; linear leaves (distribution
  elements); cross-validated pruning of
  density trees.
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

Planned
-------

Data
   Arrow input in JavaScript.
Trees / boosting
   Greedy (in-tree) categorical combinations of higher order, as CatBoost's
   ``max_ctr_complexity`` (CatBoost's default still leads pairs on Amazon: AUC
   0.882 against 0.876);
   a size-dependent
   default learning rate
   (CatBoost's log-linear rule was tried: no consistent gain, so the default
   stays 0.08); faster oblivious levels
   (histogram pooling).
Probabilistic regression
   Mixtures, hurdle counts, separate trees per parameter.
Density
   The improvements listed in :doc:`../algorithms/unsupervised`.
Distribution
   ONNX export of extended isolation forests; the first PyPI / npm release
   (``.github/workflows/release.yml`` builds and smoke-tests abi3 wheels for
   manylinux x86_64 / aarch64, macOS x86_64 / arm64 and Windows x64, the sdist and
   the npm tarball, and publishes them from a ``v*`` tag once the ``pypi`` trusted
   publisher and the ``NPM_TOKEN`` secret are configured).

Not planned
-----------

GOSS sampling
   LightGBM's gradient-based one-side sampling is unstable in practice (its
   estimate of the split gain has a high variance at small sampling rates).
   Minimal variance sampling (``sampling="mvs"``) already covers gradient-based
   subsampling with a lower variance.
Several target-statistics priors and counter statistics
   CatBoost computes each categorical statistic with several priors and adds the
   category frequency ("Counter"). Measured on Amazon and Adult (mean of three
   splits): prior weights 0.3, 1 and 5 move the AUC by at most 0.002, so several
   priors would add near-duplicate columns; frequency columns raise Amazon's AUC
   from 0.855 to 0.860 without pairs and barely move it with
   ``cat_combinations=2`` (0.876 → 0.878) or on Adult.
Multi-token categorical-set splits
   YDF's "contains any of the tokens in *S*" splits need a set-valued column
   kind, a split condition, a greedy search that rescans rows for every candidate
   token (histograms cannot score a union of tokens) and support in prediction,
   SHAP, the native format and every growth policy. Text (and ``mode="all"``
   geographic regions) already become 0/1 features, one token per split; a set
   split mainly saves splits on synonyms, too little for its cost.
One-hot encoder as a transformer
   Bamboo's models split on categorical features natively (one-vs-rest splits up
   to ``max_cat_onehot`` categories), so they never need one-hot inputs. Encoding
   features for other models is left to ``sklearn.preprocessing.OneHotEncoder``.
