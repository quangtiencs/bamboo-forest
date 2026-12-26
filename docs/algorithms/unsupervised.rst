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
   ...     s = bamboo_forest.IsolationForest(n_estimators=300, method=method).fit(X).score_samples(X)
   ...     return int((s[:-1] < s[-1]).sum())   # inliers judged more abnormal
   >>> rank("extended") < rank("standard")
   True

Generalized isolation forest
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The extended forest draws the intercept in the node's bounding box. Outside the
convex hull of the rows, inside the box, the hyperplane misses every row: one
branch is empty and a level of depth is spent without isolating anything, more
often as the dimension grows (about one node in ten in 10 dimensions, in the
tests). ``method="generalized"`` (Lesouple, Baudoin, Spigai & Tourneret,
*Generalized isolation forest for anomaly detection*, Pattern Recognition Letters
2021) projects the node's rows on the random normal and draws the cut uniformly
between the smallest and largest projection, as the standard forest does on one
feature, so both branches always hold rows (the trees store the cut as a point on
the hyperplane, in the extended forest's format). ``extension_level`` works as for the
extended forest; a node whose rows all project to one value becomes a leaf.

The paper reports accuracy similar to the extended forest; so do our runs (AUC,
mean of 5 seeds, 200 trees): 0.852 against 0.850 on 2-D correlated Gaussians with
2 % uniform outliers, 0.970 / 0.975 in 10 dimensions, 1.000 / 1.000 in 40, 0.985
/ 0.984 on breast cancer with malignant cases as rare anomalies, and 0.687 / 0.790
on the digits with zeros as anomalies (where the standard forest, 0.806, is
best). The empty branches of the extended forest are not only waste, though: a
point outside the convex hull of the rows but inside their bounding box falls on
the empty side and is isolated at once. On the off-axis example above, the
outlier ranks among the 4–11 most abnormal of 2 000 rows with the extended forest,
26–38 with the generalized one and 40–52 with the standard one (5 seeds). Prefer
the extended forest for anomalies that are only abnormal across features; use the
generalized one when every level of depth should separate rows.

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
ONNX export is not offered for the oblique methods (extended, generalized,
SCiForest).

Random trees embedding
----------------------

Totally random trees (random feature, uniform threshold) of depth ``max_depth``;
a sample is encoded by the one-hot indicator of its leaf in every tree, as in
scikit-learn's ``RandomTreesEmbedding``.

With ``oblique=True`` a drawn numerical feature is combined with others that
vary in the node into a sparse direction :math:`\sum_j \pm x_j/\sigma_j`
(:math:`\sigma_j` over the training rows; ``oblique_features`` features on
average, at least 2, by default 3), cut at a threshold uniform between the
node's smallest and largest projection, as the sparse oblique splits of
supervised trees (:doc:`trees`) without their search. A row missing a feature
of the direction follows a random side, as for axis-aligned splits;
categorical features keep their random subsets.

The cuts rarely make a better encoding. With a linear model on the leaves
(logistic or ridge regression; ``benchmarks/unsupervised_oblique.py``, 100
trees of depth 5, three splits; AUC, accuracy for orthant and covertype, R² for
regression):

========================  =======  =======  =======  =======
Data                      Axis     k = 2    k = 3    k = 5
========================  =======  =======  =======  =======
sparse parity             0.535    0.534    0.532    0.555
orthant                   0.860    0.760    0.761    0.751
trunk                     0.985    0.986    0.985    0.984
adult                     0.899    0.894    0.891    0.887
bank-marketing            0.902    0.896    0.894    0.893
credit-g                  0.734    0.768    0.761    0.711
electricity               0.873    0.866    0.865    0.859
phoneme                   0.927    0.930    0.922    0.923
covertype                 0.735    0.726    0.720    0.721
california                0.738    0.689    0.629    0.597
house_sales               0.806    0.777    0.769    0.733
diamonds                  0.970    0.958    0.954    0.947
bike_sharing              0.897    0.675    0.634    0.539
abalone                   0.436    0.436    0.445    0.452
========================  =======  =======  =======  =======

Axis-aligned leaves are indicators of intervals of single features, which a
linear model reuses well; a random direction mixes features whose own
thresholds matter (the hour of a day in bike_sharing: R² 0.897 against 0.675).
Oblique cuts win only on credit-g (0.768 against 0.734) and, slightly, phoneme
and abalone. The option stays off by default.

Spectral embeddings of forest kernels
-------------------------------------

``ForestSpectralEmbedding`` is the encoder of random forest autoencoders (Vu,
Kapar, Wright & Watson, *Autoencoding Random Forests*, NeurIPS 2025): a
low-dimensional embedding in which samples are close when they share leaves.
A fitted tree model (a random forest, booster, probabilistic regressor,
adversarial random forest or random trees embedding; by default
``RandomTreesEmbedding()``) and its :math:`n` training rows define the kernel

.. math::

   k(x, x') = \frac{1}{B} \sum_{b=1}^{B}
   \frac{\mathbb{1}[x \text{ and } x' \text{ share a leaf of tree } b]}{n_b(x)},

with :math:`n_b(x)` the number of training rows in the leaf of :math:`x`. On the
training rows :math:`K = \frac{1}{B}\sum_b S_b`, where :math:`S_b` replaces a
vector by its mean over each leaf of tree :math:`b`, an orthogonal projection:
:math:`K` is symmetric, positive semi-definite and doubly stochastic, its
eigenvalues lie in :math:`[0, 1]` and the constant vector has eigenvalue one.
The embedding is the diffusion map of its leading eigenpairs after the constant
one, :math:`Z = \sqrt{n}\, V \Lambda^t` (``n_components`` columns, diffusion time
:math:`t` = ``diffusion_time``).

The eigenpairs come from a block Krylov method with restarts and Rayleigh–Ritz
extraction (``linalg::top_eigenpairs``; Musco & Musco, NeurIPS 2015) that only
multiplies by :math:`K` through leaf means, :math:`O(nB)` per vector: the dense
:math:`n \times n` matrix is never formed, and the constant vector is deflated
rather than computed. The starting block comes from ``random_state`` and every
sum adds fixed blocks of rows in a fixed order, so the embedding does not depend
on ``n_jobs``; each eigenvector's sign is fixed by its largest entry.

New samples are embedded by the Nyström extension
:math:`z(x) = k(x, \cdot)\, Z \Lambda^{-1}`. For this kernel it is an average over
the trees of one vector per leaf, the mean of :math:`Z` over the leaf's training
rows divided by :math:`\Lambda`, so ``transform`` costs one prediction of a
forest with ``n_components`` outputs and returns :math:`Z` exactly on the
training rows (:math:`K Z \Lambda^{-1} = Z`). The model stores the source model
and these leaf vectors; it does not keep the training rows. A leaf that no
training row reaches is skipped (and a sample reaching only such leaves gets
NaN). Components beyond the kernel's rank (few distinct rows, few or shallow
trees) are zero, with eigenvalue 0, and ``fit`` warns.

Only the encoder is implemented. The paper's decoders (nearest neighbours in
the embedding, then sampling in the intersection of their leaves, or a
constrained optimisation) need the training rows and a nearest-neighbour index
at prediction time; they are not planned.

On the digits (1 347 training and 450 test images), a 5-nearest-neighbour
classifier on 10 components reaches 0.916 accuracy with the default totally
random trees (0.533 on 2 components), 0.962 with a supervised random forest of
200 trees (0.822 on 2), against 0.980 on the 64 raw pixels. An adversarial
random forest, also unsupervised (``ForestSpectralEmbedding(AdversarialRandomForest())``),
reaches 0.936: its trees split where the data differ from synthetic rows, so
its leaves follow the data more closely than totally random ones, for six to
nine times the fit time (1.0 s against 0.17 s; 4.0 s against 0.46 s on 15 000
california rows of 8 features). Deeper totally random
trees make sparser kernels and worse embeddings (0.876 at depth 8, 0.609 at depth
20, 100 trees), so the default keeps ``RandomTreesEmbedding``'s depth 5. Fitting
100 trees and 10 components takes 0.7 s on 10 000 rows and 4.8 s on 100 000
(10 features, Apple M2, 8 threads); ``transform`` takes 0.08 s on 100 000 rows.

Density estimation trees and forests
------------------------------------

:class:`~bamboo_forest.DensityForest` averages density estimation trees; a single tree
on all rows (a density estimation tree, DET) is ``DensityForest(n_estimators=1,
sample_fraction=1.0)`` (a separate ``DensityTree`` class was removed: it was this
configuration under another name, ADR-23). The tables below call it "one tree".

A density estimation tree (Ram & Gray, KDD 2011) is a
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
estimate). Inside the data the density changes by 0.1%. Log-densities are
computed in log space (log-sum-exp over the trees and the two mixture terms):
far from the data the Gaussian's density underflows (beyond about 38 of its
standard deviations), and computing the logarithm of the density gave
:math:`-\infty` for two of the 5 160 held-out california rows (an average of
132 rooms per household).

A single tree is discontinuous and high-variance. :class:`~bamboo_forest.DensityForest`
averages trees grown on random subsamples (``sample_fraction``) with optional
random dimension subsets (``max_features``); averaging smooths the estimate and
improves the held-out log-likelihood (tested). ``splitter="random"`` draws one
random threshold per candidate dimension (keeping the best by ISE gain), in the
spirit of random-partition forests (Wen & Hang 2022). In our benchmarks it helps
on flat, bounded densities but loses to the greedy splitter on peaked ones, so the
greedy splitter stays the default.

Random rotations
~~~~~~~~~~~~~~~~

Cells are boxes, so a density concentrated along a diagonal needs a staircase
of small leaves. Cutting each node along a different direction would make the
leaves polytopes, whose volumes have no cheap exact form (exact polytope volume
is #P-hard). ``rotation=True`` instead grows every tree on
:math:`z = Q\,(x - \mu)/\sigma`: the features standardized over the training
rows, turned by a random orthogonal matrix :math:`Q` of the tree's own (uniform
on the orthogonal group: Gram–Schmidt on a Gaussian matrix; random rotation
ensembles, Blaser & Fryzlewicz, JMLR 2016). Leaves stay boxes in :math:`z`, with
exact volumes, and since :math:`|\det Q| = 1` the density of :math:`x` is that of
:math:`z` times :math:`\prod_j 1/\sigma_j`, which every leaf value includes.
Each tree integrates to one (tested), and the forest averages trees cut along
different directions. A model stores :math:`\mu`, :math:`\sigma` and every
:math:`Q` (format version 10); prediction costs :math:`d^2` more operations per
row and tree.

Held-out mean log-likelihood (``benchmarks/unsupervised_oblique.py``, default
``DensityForest``, three splits of 5 000 / 5 000 points for simulations and
75 % / 25 % of at most 20 000 rows of the numerical columns of real datasets),
constant / linear leaves:

====================================  =========================  =========================
Data (dimension)                      Axis                       Rotation
====================================  =========================  =========================
Correlated pair, scales 1 and 10 (2)  -4.026 / -4.002            -3.983 / **-3.969**
Gaussian, random covariance (10)      -23.938 / -23.481          -23.195 / **-22.838**
Two moons (2)                         -1.118 / -1.086            -1.087 / **-1.066**
Elongated mixture (5)                 -6.737 / -6.435            -6.579 / **-6.276**
Uniform cube (3)                      **-0.024** / -0.025        -0.249 / -0.214
adult (6)                             -32.668 / **-31.869**      -36.817 / -36.291
bank-marketing (7)                    -29.225 / **-28.304**      -30.370 / -29.976
credit-g (7)                          -18.517 / **-17.115**      -20.636 / -20.234
electricity (7)                       15.917 / **16.390**        11.958 / 12.537
phoneme (5)                           -4.370 / **-4.082**        -4.843 / -4.566
covertype (10)                        9.650 / **10.317**         8.714 / 9.215
california (8)                        -17.482 / **-17.078**      -19.610 / -19.216
house_sales (20)                      -69.046 / **-65.573**      -75.040 / -73.923
diamonds (6)                          -0.216 / **0.551**         -2.006 / -1.298
bike_sharing (8)                      -15.005 / **-14.193**      -17.101 / -16.667
abalone (7)                           11.874 / **12.426**        12.010 / 12.419
====================================  =========================  =========================

Rotations win on every
smooth, correlated simulation, and lose on the uniform cube, whose edges are
axis-aligned, and on the real datasets: their features are mostly integers,
counts or bounded measurements, with point masses and edges that boxes in the
original coordinates follow and rotated boxes smear. ``rotation`` stays off by
default; it suits continuous, correlated features.

Held-out mean log-likelihood on 5 000 training / 5 000 test points (higher is
better); KDE bandwidth tuned by 3-fold cross-validation:

==========================  ============  ============  =============
Data                        KDE (CV)      One tree      DensityForest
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

Linear leaves (distribution elements)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A constant leaf cannot follow a gradient inside its box, so a smooth density needs
many small leaves. ``leaf_model="linear"`` makes every leaf a *distribution
element* (Meyer, *Density estimation with distribution element trees*, Statistics
and Computing 2018): the product of one linear density per dimension on the
leaf's box,

.. math:: \hat p(x) = \frac{n_l}{N V_l} \prod_d (1 + s_d u_d),
   \qquad u_d = 2\frac{x_d - a_d}{b_d - a_d} - 1 \in [-1, 1],\ |s_d| \le 1,

which still integrates to :math:`n_l / N` over the leaf (tested). The slope is the
moment estimate :math:`\hat s = 3\,\overline{u_d}` (:math:`E[u] = s/3`), shrunk
by :math:`\max(0, 1 - 6/(n_l \hat s^2))`. Under a flat leaf
:math:`\mathrm{Var}(\hat s) = 3/n_l`, so a slope survives only beyond twice its
noise variance: a positive-part James–Stein rule with a doubled threshold, since
the plain rule (:math:`3/(n_l \hat s^2)`) lost log-likelihood on unpruned trees,
whose leaves hold 5–10 points. Splits are still chosen by the constant-leaf ISE.
Leaves store the log-density and the slopes, and prediction tracks the leaf's box
along the path.

Held-out mean log-likelihood on the benchmarks above, constant / linear leaves:

========================  ===============  ===================  ===================
Data                      One tree         Tree, ``cv_folds``   DensityForest
========================  ===============  ===================  ===================
Gaussian, 2-D             -3.008 / -3.004  -2.969 / **-2.914**  -2.868 / -2.862
Gaussian mixture, 2-D     -3.532 / -3.534  -3.518 / **-3.448**  -3.395 / -3.386
Banana, 2-D               -1.907 / -1.887  -1.907 / -1.887      -1.774 / **-1.750**
Correlated Gaussian, 5-D  -5.556 / -5.355  -5.556 / -5.355      -5.140 / **-4.984**
Uniform cube, 3-D         -0.226 / -0.239  -0.006 / -0.006      -0.032 / -0.035
Exponential, 2-D          -2.169 / -2.174  -2.169 / **-2.092**  -2.034 / -2.030
Beta(2, 5), 2-D           0.798 / 0.789    0.870 / **0.944**    0.940 / 0.942
========================  ===============  ===================  ===================

(Different draws from the first table.) Linear leaves help where leaves are large
(pruned trees, forests) and the density has gradients, and cost little elsewhere;
on the flat cube they can only add noise. The default stays ``"constant"``.

Candidate improvements, from the literature:

* Random forest density estimation with consistency guarantees — Wen & Hang,
  *Random Forest Density Estimation*, ICML 2022.
* Discrepancy-based adaptive partitions — Li, Yang & Wong, *Density estimation via
  discrepancy based adaptive sequential partition*, NeurIPS 2016.
* Bayesian partitions — Wong & Ma, *Optional Pólya tree and Bayesian inference*,
  Annals of Statistics 2010.
* Boosting for densities — Awaya & Ma, *Unsupervised tree boosting for learning
  probability distributions*, JMLR 2024.

Adversarial random forests
--------------------------

:class:`~bamboo_forest.AdversarialRandomForest` (Watson, Blesch, Kapar & Wright,
*Adversarial random forests for density estimation and generative modeling*,
AISTATS 2023) is a density for mixed tables, numerical and categorical columns
with missing values, that can also generate rows.

Training is a game between a random forest and its own samples. Synthetic rows
are first drawn from the product of the marginals (every column resampled
independently), and a random forest (``n_estimators`` trees, ``max_features``
candidates per node, bootstrap) learns to tell the real rows from them. While
its out-of-bag accuracy exceeds ``0.5 + delta``, new synthetic rows are drawn
from the forest itself (a tree uniformly, a leaf with probability its share of
the real rows, then every feature independently from the real values of that
leaf) and a new forest is trained against them. The loop also stops after
``max_iter`` refits, or as soon as the accuracy stops falling (the forest with
the lowest accuracy is kept); ``accuracies_`` records every round. Out-of-bag
accuracies below one half are expected once the two sets look alike: a row
left out of a tree's bootstrap tips the balance of its leaves towards the other
class.

When the forest can no longer tell the two apart, the features are close to
independent within each leaf, so every leaf is modelled as a product of
univariate distributions:

* a leaf holding fewer than ``min_samples_leaf`` real rows is removed by
  deleting the split that isolates it, its sibling subtree taking over the
  region (growth cannot enforce it: it counts synthetic rows too);
* the weight of a leaf is its share of the real rows (its coverage);
* a numerical feature follows a normal distribution truncated to the leaf's
  interval (from the splits on the path, unbounded at the edges), with the mean
  and standard deviation of the leaf's real values; the standard deviation is
  floored at :math:`10^{-3}` of the feature's, or of :math:`\max(|\mu|, 1)` for
  a constant feature, whose samples then spread around its value with that
  standard deviation instead of repeating it (with leaves of at least 5 rows,
  floors of :math:`10^{-2}` to :math:`10^{-1}` lowered the held-out
  log-likelihood on every real dataset below, by up to 25 nats on house_sales,
  and raised it by at most 0.05 on the smooth simulations);
* a categorical feature follows the leaf's frequencies over the categories its
  path admits;
* a missing value (NaN, a missing or unseen category) has the leaf's share of
  missing values, in the leaves that missing values reach (the default
  direction of every split on the feature); observed values share the rest.

Shares of categories and of missing values are m-estimates: ``smoothing``
pseudo-rows (default 1) are added to every leaf, spread by the overall
frequencies, so a category or a missing value seen in training keeps a positive
probability wherever it can fall, and the overall shares stay those of the data
(a uniform pseudo-count doubled the share of missing values in small leaves).
Plain frequencies (``smoothing=0``) gave a log-likelihood of :math:`-\infty` on
up to 0.8% of the test rows of the mixed datasets below (credit-g; adult 0.4%,
bank-marketing 0.1%, one split), the default on none. A category no training
row has, or a missing value in a feature without missing training values, still
has probability zero.

The density is the average over trees of the coverage times the leaf's
product density,

.. math::

   p(x) = \frac{1}{B} \sum_{b=1}^{B} w_{b}(x) \prod_{j} f_{bj}(x_j),

where :math:`w_b(x)` and :math:`f_{bj}` belong to the leaf of tree :math:`b`
holding :math:`x` (densities for numerical values, probabilities for categories
and missing values; it integrates to one, tested). ``sample`` draws a tree
uniformly, a leaf by coverage, then every feature from its leaf distribution,
with one random stream per block of 1 024 rows, so samples depend on
``random_state`` and not on ``n_jobs``; they come back in the format of the
training data (pandas or polars frames with their categories, Arrow tables,
mappings or numpy arrays).

Held-out mean log-likelihood (``benchmarks/adversarial.py``, default settings,
the splits of the random rotation table above: numerical columns only) and
mean fit time (Apple M2, 8 threads):

====================================  ===============  ===============  ===============
Data (dimension)                      Adversarial      DensityForest    Fit time (s)
====================================  ===============  ===============  ===============
Correlated pair, scales 1 and 10 (2)  -4.248           **-4.026**       0.61 / 0.02
Gaussian, random covariance (10)      **-21.331**      -23.938          1.36 / 0.11
Two moons (2)                         -1.334           **-1.118**       0.64 / 0.02
Elongated mixture (5)                 **-5.579**       -6.737           1.12 / 0.05
Uniform cube (3)                      -0.233           **-0.024**       0.38 / 0.03
adult (6)                             **-18.181**      -32.668          2.75 / 0.07
bank-marketing (7)                    **-14.767**      -29.225          2.55 / 0.10
credit-g (7)                          **2.828**        -18.517          0.10 / 0.00
electricity (7)                       **24.436**       15.917           3.39 / 0.18
phoneme (5)                           **-1.480**       -4.370           0.59 / 0.03
covertype (10)                        **17.374**       9.650            7.17 / 0.25
california (8)                        **-15.089**      -17.482          2.31 / 0.25
house_sales (20)                      **-21.956**      -69.046          11.49 / 0.37
diamonds (6)                          **8.148**        -0.216           3.33 / 0.17
bike_sharing (8)                      **6.560**        -15.005          2.46 / 0.09
abalone (7)                           **15.680**       11.874           0.69 / 0.05
====================================  ===============  ===============  ===============

Adversarial random forests win on every real dataset, by 2.4 (california) to 47
(house_sales): their integer-valued and bounded columns make many leaves of
nearly tied values, which a truncated normal with a small standard deviation
follows and a box with a constant density cannot. Density estimation trees win on three of the
simulations: the uniform cube, whose flat density with sharp edges suits boxes,
the correlated pair and the two moons.

``min_samples_leaf`` sets that trade-off. Leaves of at least 2 real rows (the
default) gave a higher log-likelihood than leaves of 5 on all 11 real datasets,
by 0.3 (california) to 5.7 (bike_sharing), and a lower one on the 5
simulations, by 0.06 to 0.25 (``min_samples_leaf=5`` also wins the correlated
pair and the two moons against density estimation trees); leaves of 1 lost to
leaves of 2 on all but phoneme. On smooth data, raise it.

They cost 10 to 40 times the fit time: every round trains a forest on twice the
rows, and the loop runs 0 to 8 refits (house_sales: out-of-bag accuracy 0.97, 0.78, 0.59, 0.53, then about 0.51).

Three settings shorten the fit (``benchmarks/adversarial.py --tuning``, same
splits, held-out mean log-likelihood on the slowest real datasets above):

===========  =======  ===================  ======================  ==============  ==============
Data         Default  ``n_estimators=20``  ``n_estimators=20``,    ``max_iter=2``  ``delta=0.05``
                                           ``min_samples_leaf=5``
===========  =======  ===================  ======================  ==============  ==============
adult        -18.18   -19.02               -20.77                  -18.18          -18.18
electricity  24.44    23.76                22.83                   24.44           24.44
covertype    17.37    15.82                15.03                   17.73           17.92
house_sales  -21.96   -469.21              -31.22                  -22.16          -21.91
diamonds     8.15     7.40                 5.80                    8.15            8.15
===========  =======  ===================  ======================  ==============  ==============

Twenty trees make every round about five times faster (ten times on house_sales,
where the weaker discriminator also stops the loop after 3 refits instead of 5
to 8) and cost 0.7 to 1.6 in log-likelihood. With so few trees, 2-row leaves are
risky: on house_sales, 1 to 3 of the 5 000 test rows of a split fall in leaves
of nearly constant values in every tree and get log-densities near
:math:`-10^6`, which drag the mean to -469 (the median, -27.4, still beats -30.2
with leaves of 5), so pair few trees with ``min_samples_leaf=5``. ``max_iter``
and ``delta`` change nothing where the loop stops early by itself (1 or 2 refits
on adult, electricity and diamonds) and cut the time by about a quarter to two
thirds where it runs long (covertype, house_sales), for at most 0.2 in
log-likelihood: the last rounds, with an accuracy already near one half, barely
improve the density (covertype even gains 0.4 to 0.5 without them).

On every column of the same datasets (categorical ones and missing values
included, which ``DensityForest`` cannot take), the held-out mean
log-likelihood is -26.65 on adult (14 columns, 8 categorical), -23.92 on
bank-marketing (16, 9), -15.36 on credit-g (20, 13), 1.46 on diamonds (9, 3)
and 4.68 on bike_sharing (12, 4), for fits of 0.1 to 4.4 s. On covertype (54
columns, 44 categorical) it is 13.04 on two splits; on the third, 2 of the
5 000 test rows hold a soil type that none of the 15 000 training rows has, and
get a density of zero.

Synthetic data are judged by training a random forest on them and scoring it on
real test rows ("train on synthetic, test on real"). The generator is fitted on
the training rows with their label as one more categorical column and draws as
many rows; the real training rows give the ceiling and the product of the
marginals the floor (mean of three 75 % / 25 % splits of at most 20 000 rows):

==============  =======================  =======================  =======================
Data            Real (acc. / AUC)        Marginals                Adversarial
==============  =======================  =======================  =======================
adult           0.854 / 0.901            0.751 / 0.509            0.842 / 0.883
bank-marketing  0.905 / 0.928            0.881 / 0.647            0.890 / 0.893
credit-g        0.756 / 0.784            0.688 / 0.524            0.716 / 0.715
electricity     0.881 / 0.950            0.551 / 0.501            0.804 / 0.885
phoneme         0.898 / 0.956            0.693 / 0.494            0.836 / 0.906
==============  =======================  =======================  =======================

The synthetic rows keep most of the relation between the features and the
label: 0.02 to 0.07 AUC below the real rows, against none at all for the
marginals; credit-g, with 750 training rows for 21 columns, loses the most.
Generating them (fit and sample) takes 0.1 to 4.4 s. Smaller leaves keep more
of the relation (``--tuning``): leaves of 2 rows, the default, gave an AUC 0.004
to 0.026 above leaves of 5 on four of the datasets (equal on adult), and leaves
of 10 lost up to 0.013 more (0.001 better on adult); leaves of 1 were worse than 2 on credit-g (0.680
against 0.715).

Conditional densities and sampling given some observed columns (imputation) and
sampling from JavaScript are planned; generative forests (Nock & Guillame-Bert,
ICML 2023) only if a synthetic-data benchmark shows a gap
(:doc:`../design/roadmap`).
