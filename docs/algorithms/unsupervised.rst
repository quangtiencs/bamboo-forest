Unsupervised models
===================

Isolation forest
----------------

Liu, Ting & Zhou (ICDM 2008), as in scikit-learn: each tree is grown on
``max_samples`` rows (default ``min(256, n)``) with random features and uniform
random thresholds up to depth :math:`\lceil\log_2 \text{max\_samples}\rceil`.
A leaf with :math:`n` training rows at depth :math:`d` scores
:math:`d + c(n)`, :math:`c(n) = 2H(n-1) - 2(n-1)/n`, and

.. math:: \text{score\_samples}(x) = -2^{-E[h(x)]/c(\text{max\_samples})}.

``contamination="auto"`` uses the offset -0.5; a float sets the offset to that
percentile of the training scores. Categorical features are split by random
category subsets; missing values follow a random side.

Extended isolation forest
~~~~~~~~~~~~~~~~~~~~~~~~~

Axis-parallel cuts produce rectangular artefacts in the score map: a point that is
abnormal only *jointly* (e.g. off a correlated direction, but inside every marginal
range) is hard to isolate. ``method="extended"`` (Hariri, Kind & Brunner, *Extended
Isolation Forest*, TKDE 2021) cuts with random hyperplanes
:math:`\sum_j n_j (x_j - p_j) \le 0`: the normal :math:`n` has
``extension_level + 1`` non-zero standard normal coordinates on random features
(``None`` = all), and the intercept :math:`p` is uniform in the node's bounding box.
Path lengths and scores are computed as above. Missing values lie on the hyperplane
(their term is 0). Only numerical features are supported.

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> t = rng.normal(size=2000)
   >>> X = np.vstack([np.column_stack([t, t + 0.1 * rng.normal(size=2000)]), [[2.0, -2.0]]])
   >>> def rank(method):
   ...     s = bamboo.IsolationForest(n_estimators=300, method=method).fit(X).score_samples(X)
   ...     return int((s[:-1] < s[-1]).sum())   # inliers judged more abnormal
   >>> rank("extended") < rank("standard")
   True

Random trees embedding
----------------------

Totally random trees (random feature, uniform threshold) of depth ``max_depth``;
a sample is encoded by the one-hot indicator of its leaf in every tree, as in
scikit-learn's ``RandomTreesEmbedding``.

Density estimation trees and forests
------------------------------------

A density estimation tree (Ram & Gray, KDD 2011; mlpack's ``DET``) is a
piecewise-constant density: a leaf with :math:`n_l` of :math:`N` points and
volume :math:`V_l` has density :math:`n_l/(N V_l)`. Minimising the integrated
squared error greedily means choosing, at each node, the split maximising
:math:`n_L^2/V_L + n_R^2/V_R - n^2/V`. Growth stops at ``max_leaf_size`` points
(children keep at least ``min_leaf_size``); optional cost-complexity pruning is
controlled by ``prune_alpha``. The root box is the data's bounding box, padded by
0.1% of each range (constant dimensions get width 1).

A single tree is discontinuous and high-variance. :class:`~bamboo.DensityForest`
averages trees grown on random subsamples (``sample_fraction``) with optional
random dimension subsets (``max_features``); averaging smooths the estimate and
improves the held-out log-likelihood (tested).

Candidate improvements, from the literature:

* Random forest density estimation with consistency guarantees — Wen & Hang,
  *Random Forest Density Estimation*, ICML 2022.
* Discrepancy-based adaptive partitions — Li, Yang & Wong, *Density estimation via
  discrepancy based adaptive sequential partition*, NeurIPS 2016.
* Bayesian partitions — Wong & Ma, *Optional Pólya tree and Bayesian inference*,
  Annals of Statistics 2010.
* Smooth leaf models instead of constants — Meyer, *Density estimation with
  distribution element trees*, Statistics and Computing 2018.
* Boosting for densities — Awaya & Ma, *Unsupervised tree boosting for learning
  probability distributions*, JMLR 2024.
