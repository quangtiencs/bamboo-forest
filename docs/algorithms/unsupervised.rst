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

``fit(X, sample_weight=w)`` draws each tree's subsample with probabilities
proportional to :math:`w` (Efraimidis–Spirakis keys :math:`\log(u)/w_i` without
replacement, inverse-CDF draws with ``bootstrap=True``), so integer weights act
like repeated rows (tested against the repeated data) and zero weights remove
rows; ``contamination`` then takes a weighted quantile. Equal weights fall back to
the unweighted sampler and give the same model.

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

SCiForest
~~~~~~~~~

Random cuts isolate scattered anomalies but not *clustered* ones: a tight group
of anomalies masks itself, because a random cut rarely falls between the group
and the inliers. ``method="sciforest"`` (Liu, Ting & Zhou, *On Detecting Clustered
Anomalies Using SCiForest*, ECML PKDD 2010) chooses cuts:

* each node draws ``n_hyperplanes`` (default 10) hyperplanes over
  ``extension_level + 1`` random features (default 2), with coefficients uniform
  in :math:`[-1, 1]` divided by the features' standard deviations in the node;
* for each, the training projections are sorted and the cut maximising the
  standard-deviation gain :math:`(\sigma - (\sigma_L + \sigma_R)/2) / \sigma` is
  found in one pass; the best hyperplane wins;
* each node stores the range of its training projections. When scoring, a point
  projecting outside that range ends its path at that node.

Scores keep the scikit-learn normalisation. On 2-D Gaussian inliers with a tight
cluster of 7.5 % anomalies just outside them, the AUC is 0.987 for SCiForest and
0.854 for the standard forest. Trees store the ranges since format version 6;
ONNX export is not offered for the oblique methods.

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
controlled by ``prune_alpha``. As in the original DET, ``cv_folds=k`` (k ≥ 2)
chooses ``prune_alpha`` from a fixed grid by k-fold cross-validated held-out
log-likelihood (ties go to stronger pruning) and refits on all rows. On 5 000
points it lifts the held-out log-likelihood of a single tree on a uniform 3-D cube
from -0.217 to -0.005 (truth: 0) and on a 2-D Gaussian from -3.006 to -2.963, and
leaves the other benchmarks below unchanged, at about 20× the fit time. The root box is the data's bounding box, padded by
0.1% of each range (constant dimensions get width 1).

Outside the root box a tree has zero density, so a single test point beyond the
training range would make the held-out log-likelihood :math:`-\infty`. The
estimate is therefore the mixture :math:`(1-w)\,\hat p + w\,q` with a broad
diagonal Gaussian :math:`q` (training mean, twice the training standard deviation)
and ``tail_weight`` :math:`w = 10^{-3}` by default (0 restores the pure tree
estimate). Inside the data the density changes by 0.1%.

A single tree is discontinuous and high-variance. :class:`~bamboo.DensityForest`
averages trees grown on random subsamples (``sample_fraction``) with optional
random dimension subsets (``max_features``); averaging smooths the estimate and
improves the held-out log-likelihood (tested). ``splitter="random"`` draws one
random threshold per candidate dimension (keeping the best by ISE gain), in the
spirit of random-partition forests (Wen & Hang 2022). In our benchmarks it helps
on flat, bounded densities but loses to the greedy splitter on peaked ones, so the
greedy splitter stays the default.

Held-out mean log-likelihood on 5 000 training / 5 000 test points (higher is
better); KDE bandwidth tuned by 3-fold cross-validation:

==========================  ============  ============  =============
Data                        KDE (CV)      DensityTree   DensityForest
==========================  ============  ============  =============
Gaussian, 2-D               **-2.839**    -3.006        -2.868
Gaussian mixture, 2-D       **-2.712**    -2.906        -2.765
Banana, 2-D                 -1.805        -1.932        **-1.793**
Correlated Gaussian, 5-D    **-3.828**    -4.687        -4.159
Uniform cube, 3-D           -0.166        -0.217        **-0.026**
Fit time                    ~5.5 s        < 0.01 s      0.02-0.05 s
==========================  ============  ============  =============

Trees win where the density has sharp edges (bounded supports) and lose some
log-likelihood to kernels on smooth, peaked densities in higher dimension, at a
fraction of the cost.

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
