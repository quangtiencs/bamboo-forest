Boosting
========

Gradient boosting in Bamboo Forest is Newton boosting: at iteration :math:`t` the gradients and
hessians of the loss at the current raw scores are computed, one tree is grown
with the learner of :doc:`trees`, its leaf values are multiplied by
``learning_rate`` and added to the raw scores.

Losses
------

.. list-table::
   :header-rows: 1

   * - Loss
     - Link
     - Gradient :math:`g`
     - Hessian :math:`h`
   * - squared_error
     - identity
     - :math:`f - y`
     - 1
   * - absolute_error
     - identity
     - :math:`\mathrm{sign}(f - y)`
     - 1
   * - huber (δ)
     - identity
     - residual clipped to :math:`[-δ, δ]`
     - 1
   * - quantile (α)
     - identity
     - :math:`\mathbb{1}[f \ge y] - α`
     - 1
   * - poisson
     - log
     - :math:`e^f - y`
     - :math:`e^f`
   * - gamma
     - log
     - :math:`1 - y e^{-f}`
     - :math:`y e^{-f}`
   * - tweedie (p)
     - log
     - :math:`-y e^{(1-p)f} + e^{(2-p)f}`
     - :math:`-y(1-p) e^{(1-p)f} + (2-p) e^{(2-p)f}`
   * - cross_entropy (``y`` in [0, 1])
     - logit
     - :math:`p - y`
     - :math:`p(1-p)`
   * - log_loss (binary)
     - logit
     - :math:`p - y`
     - :math:`p(1-p)`
   * - log_loss (multiclass)
     - softmax
     - :math:`p_k - \mathbb{1}[y = k]`
     - :math:`p_k(1-p_k)`
   * - squared_error (2-D ``y``)
     - identity
     - :math:`f_k - y_k`
     - 1

Gradients are verified against finite differences in the core's tests.

Ordered boosting
~~~~~~~~~~~~~~~~

In plain boosting the gradient of a row comes from a model fitted on that row,
so the gradients that choose the splits are biased towards the training data
(CatBoost's *prediction shift*). ``boosting_type="ordered"`` (Prokhorenkova et
al., *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018) draws
``n_permutations`` random permutations of the rows (default 4, used in turn by
the iterations). For each it keeps *supporting models* :math:`A_j` fitted only on
the first :math:`2^j` rows of the permutation; the row at position :math:`p \ge 1`
takes its gradient from :math:`A_{\lfloor \log_2 p \rfloor}`, which never saw it
(position 0 from the base score). The tree structure is grown on these ordered
gradients. Every iteration then adds the new structure to each :math:`A_j`, with
Newton leaf values over the gradients of its own prefix, applied to the rows it
serves (positions below :math:`2^{j+1}`). The final model's leaf values are Newton
steps over the ordinary gradients of the rows in each leaf, as in CatBoost. Per
permutation this stores about :math:`4n` scores and costs :math:`6n` gradient
evaluations per iteration. Monotone constraints, honest trees and MVS sampling are
not supported with it.

5-fold cross-validated RMSE / log-loss, 300 trees, oblivious growth, plain →
ordered: diabetes 59.28 → 58.27, Friedman #1 (500 rows) 3.453 → 3.516, (3 000
rows) 3.166 → 3.133, California housing (2 000 rows) 0.531 → 0.547, breast
cancer 0.081 → 0.090, noisy ``make_classification`` (1 000 rows) 0.388 → 0.395;
with two high-cardinality categorical features (300 and 80 levels, target
statistics, 3 000 rows, 3 seeds) 1.201 → 1.197. Depth-wise trees gave the same
picture. The effect is small and depends on the data, so ``"plain"`` stays the
default.

Leaf refitting (absolute error, quantile)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The absolute-error and quantile losses have a constant gradient and a unit
hessian, so a Newton leaf value is an average of :math:`\pm 1` and :math:`-α`,
:math:`1-α`: at most ``learning_rate`` per iteration, whatever the scale of
:math:`y`. With ``leaf_refit=True`` (default), the tree structure still comes
from the gradients, but each leaf is then set to the weighted α-quantile (the
median for absolute error) of the residuals :math:`y - f` of the rows that grew
it; minimal
variance sampling keeps its inverse-probability weights. Monotone constraints
turn refitting off (refitted values would ignore the constraints' bounds).

Validation pinball loss on 20 000 rows, 500 trees, Student-t (2 df) noise:

===========================  =============  ===============  ============
Loss                         Newton leaves  Refitted leaves  scikit-learn
===========================  =============  ===============  ============
absolute error, ``y`` ~ 1e3  373.68         **140.63**       141.90
quantile 0.9, ``y`` ~ 1e3    171.99         89.88            **89.52**
quantile 0.1, ``y`` ~ 1e3    163.65         81.63            **80.47**
absolute error, ``y`` ~ 1    0.1477         **0.1406**       0.1419
quantile 0.9, ``y`` ~ 1      **0.0886**     0.0899           0.0895
quantile 0.1, ``y`` ~ 1      **0.0795**     0.0816           0.0805
===========================  =============  ===============  ============

On unit-scale targets Newton leaves are as good (slightly better for extreme
quantiles); on large-scale targets they cannot move fast enough, hence the default.

Multi-output regression
~~~~~~~~~~~~~~~~~~~~~~~

``BoostRegressor.fit(X, Y)`` with a 2-D ``Y`` of ``K`` columns minimises
:math:`\sum_k (y_k - f_k)^2 / 2`, CatBoost's ``MultiRMSE``. Each iteration grows
one tree with ``K``-dimensional leaves: the split gain sums the gain of every
output, so the structure is shared and the leaf values are per output. Other
losses raise an error with a 2-D ``Y``. Categorical target statistics are
computed for each output column, early stopping pools the outputs into one
RMSE (or MAE, R²), and SHAP values, ``apply`` and ONNX export cover every
output.

On three related targets (3 000 rows), one joint model of 300 trees matched
three separate models within 4 % RMSE, in half the training time.

.. testcode::

   import numpy as np
   import bamboo_forest

   rng = np.random.default_rng(0)
   X = rng.uniform(size=(500, 3))
   Y = np.column_stack([X[:, 0] + X[:, 1], X[:, 0] - X[:, 2]])
   model = bamboo_forest.BoostRegressor(n_estimators=50).fit(X, Y)
   print(model.predict(X[:4]).shape, model.n_outputs_)

.. testoutput::

   (4, 2) 2

Defaults
--------

CatBoost's: oblivious trees of depth 6, ``l2_reg=3``, 254 bins, 80% row
subsampling, learning rate 0.08. ``growth="leafwise"`` with
``max_leaf_nodes=31`` grows unbalanced trees instead. The number of trees is
chosen from the data (``n_estimators="auto"``): early stopping on 10% of the
rows held out, then a refit on every row with 1.1 times the best number of
trees, or early stopping on the eval set when one is given. On the 51 datasets
of TabArena-Lite this removes 3.9% of the error of a fixed 500 trees for 1.2
times the fit time (:doc:`defaults`).

CatBoost picks its learning rate from the data size. We compared both choices
over 500 iterations (``benchmarks/compare.py`` problems, 25% held out):

=========================  =========  ===================  ==============================
Problem (rows)             CatBoost   Bamboo Forest, 0.08  Bamboo Forest, CatBoost's rate
=========================  =========  ===================  ==============================
classification 5 000       0.9408     0.9432               0.9336 (0.034)
classification 20 000      0.9822     0.9828               0.9824 (0.062)
classification 100 000     0.9777     0.9733               0.9776 (0.123)
regression 5 000 (R²)      0.9494     0.9482               0.9471 (0.089)
regression 20 000 (R²)     0.9543     0.9540               0.9534 (0.110)
regression 100 000 (R²)    0.9587     0.9594               0.9585 (0.142)
=========================  =========  ===================  ==============================

Given the same rate, the two libraries match. The size-dependent rate only
pays off on the largest classification problem. On TabArena-Lite, the number
of trees a dataset wants does not follow its size either (:doc:`defaults`), so
the rate stays fixed and the number of trees is measured instead.

Row sampling
------------

``sampling="uniform"`` (default) keeps each row with probability ``subsample``.
``sampling="mvs"`` is minimal variance sampling (Ibragimov & Gusev, *Minimal
Variance Sampling in Stochastic Gradient Boosting*, NeurIPS 2019): row :math:`i` is kept with probability :math:`p_i = \min(1, \hat g_i/\mu)`,
:math:`\hat g_i = \sqrt{\lVert g_i\rVert^2 + \lambda \lVert h_i\rVert^2}`, and its
gradient and hessian are divided by :math:`p_i`, so split scores stay unbiased
while rows that matter are sampled more often. :math:`\lambda = (\sum|g| /
\sum h)^2` and :math:`\mu` (from a strided subset of at most 16 384 rows) makes
the expected sample size ``subsample · n``. On 100 000 rows (``make_classification``,
held-out AUC):

==========  =============  =============
subsample   uniform        mvs
==========  =============  =============
0.8         0.9676         0.9676
0.2         0.9666         0.9676
0.1         0.9652         0.9672
==========  =============  =============

MVS keeps the accuracy of large samples at small ones; at the default rate the
two are equal, so uniform sampling stays the default.

Split-score noise
-----------------

``random_strength`` (default 0, off) adds Gaussian noise to the score of every
candidate split of an oblivious level, like CatBoost's parameter of the same
name. The standard deviation is ``random_strength`` times
:math:`\sum g^2 / \sum h`, the expected gain of a split on pure noise, times
:math:`m / (1 + m)` with :math:`m = n e^{-t \eta}` at iteration :math:`t`, so
the noise fades once the model has fitted the data. Noise is drawn from the
per-feature generators, so models stay deterministic and independent of the
number of threads. Only thresholds with a positive gain compete; a gain below
:math:`10^{-10}` times the level's parent scores (or the largest term of its
sum) is zero up to rounding and does not compete, so the draws do not depend
on the order in which statistics were summed (rows split across workers,
platforms whose math library rounds differently).

Measured effect: none on the 100 000-row benchmarks (accuracy 0.9733–0.9738,
R² 0.9592–0.9594 for strengths 0–64); on six small noisy problems (1 200 training
rows) ``random_strength=16`` lowered the regression MSE by 4 % and left the
classification log-loss unchanged. It is therefore off by default.

Categorical features
--------------------

Low-cardinality categorical features use native set splits (see :doc:`trees`).
With many categories, set splits overfit and rare categories share a bin, so by
default (``cat_encoding="auto"``, above 16 categories) a feature is replaced by
**ordered target statistics** as in CatBoost (Prokhorenkova et al., *CatBoost:
unbiased boosting with categorical features*, NeurIPS 2018):

.. math:: \text{ts}_i = \frac{\sum_{j \prec i,\, c_j = c_i} y_j + a\, p}{\#\{j \prec i : c_j = c_i\} + a}

where :math:`\prec` is a random permutation of the training rows, :math:`p` the
target mean and :math:`a` = ``cat_prior_weight``. A row's own target never enters
its feature, which removes the target leakage of plain mean encoding. Multiclass
losses get one statistic per class. At prediction time the statistics of all
training rows are used; unseen categories get the prior. The statistics are stored
in the model (format version 3).

On a synthetic binary task with one categorical feature of 1 000 (10 000)
categories, test AUC rises from 0.730 to 0.826 (0.670 to 0.759) with target
statistics; CatBoost reaches 0.831 (0.764).

Categorical combinations
~~~~~~~~~~~~~~~~~~~~~~~~

An interaction between two categorical features (the effect of a store depends
on the region) is invisible to the statistics of each feature alone, and a tree
needs two splits with enough rows in every branch to find it. With
``cat_combinations=m`` (2 to 4) every subset of 2 to ``m`` categorical features
(native or encoded) also becomes one categorical feature, whose categories are
the combinations of codes seen in training, encoded by ordered target statistics
as above (a missing code is one more category; a combination unseen in training
gets the prior). This is CatBoost's feature combinations made static: CatBoost
combines greedily, inside each tree, the categorical features already split on
(``max_ctr_complexity``, default 4); Bamboo Forest adds all subsets once, before
training.

Importances and SHAP values of a combination are shared equally by its features
(the explanation is computed with one column per combination and folded
linearly, so every row still sums to the raw prediction). Under interaction
constraints a combination is formed only when one group holds all its features.
Models store the combinations seen in training and their statistics (format
version 8); ONNX export is not offered, since no ONNX operator looks up a tuple
of categories.

Mean of three stratified 70/30 splits, early stopping on 15 % of the training
rows (``benchmarks/catboost_gap.py``, results in
``benchmarks/results/catboost_gap.json``; CatBoost 1.2.10, 8-core arm64):

============================================  ==================  ===============  ========
Model                                         Log-loss            AUC              Time
============================================  ==================  ===============  ========
Amazon (9 categorical), Bamboo Forest         0.1628              0.8521           0.2 s
Amazon, Bamboo Forest ``cat_combinations=2``  0.1486              0.8751           0.3 s
Amazon, Bamboo Forest ``cat_combinations=3``  0.1485              0.8777           0.6 s
Amazon, Bamboo Forest ``cat_combinations=4``  0.1480              0.8801           1.0 s
Amazon, CatBoost without combinations         0.1587              0.8565           2.7 s
Amazon, CatBoost default                      **0.1435**          **0.8804**       3.9 s
Adult (8 categorical), Bamboo Forest          0.2780              0.9281           0.7 s
Adult, Bamboo Forest ``cat_combinations=2``   0.2825              0.9260           0.9 s
Adult, Bamboo Forest ``cat_combinations=3``   0.2832              0.9253           2.1 s
Adult, Bamboo Forest ``cat_combinations=4``   0.2842              0.9248           2.5 s
Adult, CatBoost without combinations          0.2759              0.9293           3.5 s
Adult, CatBoost default                       **0.2755**          **0.9294**       5.4 s
============================================  ==================  ===============  ========

On a synthetic task whose target depends on the pair of a 30- and a 20-category
feature (5 000 rows), the RMSE falls from 1.93 to 1.24. Combinations help when
categorical features interact (Amazon's access rights) and add noisy statistics
when they mostly do not (Adult, where the numerical features matter most).

``cat_combinations="auto"``, the default of ``BoostClassifier`` and
``BoostRegressor``, combines only the features encoded by target statistics
(above 16 categories with ``cat_encoding="auto"``), in subsets of 2 up to the
largest size (at most 4) that adds at most 256 combinations: pairs up to 23
encoded features, all four sizes up to 9. A tree splits on a native feature
directly and finds its interactions with two splits; an encoded feature is one
statistic, which hides them. On TabArena-Lite, combining every categorical
feature loses 1.2% (4-way: qsar-biodeg 16%, Marketing_Campaign 21%, both of
few categories), while ``"auto"`` touches 5 of the 51 datasets and removes
25% of Amazon's error (:doc:`defaults`). ``BoostRanker`` keeps ``1``. An integer
combines every categorical feature, as before.

CatBoost's statistics: priors and counters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CatBoost's sources (``catboost/private/libs/algo/online_ctr.cpp`` and
``options/catboost_options.cpp``) describe every categorical feature and every
combination, by default, with:

* ``Borders`` statistics :math:`(\text{count in class} + \text{prior}) /
  (\text{count} + 1)` for the priors 0, 0.5 and 1, one column each, ordered along
  a permutation as above (regression targets are first binarized at a border);
* a ``Counter``: the number of training rows of the category divided by the
  largest such number, computed on all rows (it does not use the target, so it
  is not ordered and is the same at training and prediction time).

Each statistic is then quantized into 15 uniform bins. ``cat_priors`` and
``cat_counter=True`` reproduce the first two: priors are fractions of each
statistic target's range (exactly CatBoost's for 0/1 targets), with weight
``cat_prior_weight``; the frequency tables are stored with the model (format
version 9) and exported to ONNX as lookup tables.

Several priors matter for CatBoost because its single prior is a fixed 0.5:
with priors 0 and 1 its Amazon AUC (pairs only, ``max_ctr_complexity=2``) is
0.878, with the prior 0.5 alone 0.869 (Amazon's positive rate is 0.94, so rare
categories are pulled far from it). Two priors differ by :math:`1 / (n + 1)`,
which also tells a tree how many rows a statistic rests on. Bamboo Forest's single
statistic already uses the target mean as prior, and the extra columns add
little: Amazon AUC 0.8751 → 0.8768 with pairs and priors (0, 0.5, 1), 0.8521 →
0.8571 without pairs and with frequencies (but 0.8751 → 0.8720 with pairs and
frequencies), and no change on Adult (±0.0006). They are therefore off by
default. The prior weight barely matters either: ``cat_prior_weight`` 0.3, 1 and
5 give Amazon AUC 0.8503, 0.8521 and 0.8525, Adult 0.9284, 0.9281 and 0.9283.

The rest of the gap to CatBoost on Amazon with pairs (0.875 against 0.879) does
not come from the CatBoost options we could isolate. Measured on CatBoost with
pairs: no permutations (``has_time``) 0.879, plain boosting 0.879, L2 instead of
Cosine split scores 0.880, no bootstrap 0.880, ``random_strength=0`` 0.878,
statistics in 255 bins 0.878, ``model_size_reg=0`` 0.880; only a learning rate
of 0.08 with almost no ``l2_leaf_reg`` brought it down, to 0.868 (Bamboo Forest already
uses ``l2_reg=3``). The corresponding changes to Bamboo Forest did not close the gap:
several permutations of the statistics (one per tree, 4 or 16), first-order split
scores as in CatBoost's score calculators (gradient sums over row counts, no
regularization), 16 to 64 uniform bins for the statistics and a learning rate of
0.03 changed the AUC by −0.005 to +0.0015, so none of them was kept. What Bamboo Forest
does not reproduce is CatBoost's greedy in-tree combinations, whose candidates
also include the numerical and one-hot splits already in the tree
(``AddTreeCtrs`` in ``greedy_tensor_search.cpp``); that is the most likely
remaining cause, not a measured one.

Early stopping
--------------

With ``eval_set`` (or ``validation_fraction``) and ``early_stopping_rounds``,
training stops when the validation metric has not improved by ``tolerance`` for
that many rounds; the model is truncated to the best iteration
(``best_iteration_``).

``eval_metric`` may list several metrics, all recorded after each iteration.
Metrics with a parameter take it after a colon (``pinball:0.9``,
``huber:1.0``, ``tweedie_deviance:1.5``); without it, they take the loss's
parameter, so ``eval_metric=["pinball", "mae"]`` for a 0.9-quantile loss
watches ``pinball:0.9``. A tracker per metric counts the rounds since its last
improvement, by its own ``tolerance`` (one value, or one per metric: their
scales differ), and ``early_stopping_rule`` combines them:

* ``"first"`` (default): the first metric alone stops training; the others
  are only recorded, so adding metrics never changes the model.
* ``"any"``: training stops as soon as one metric has not improved for
  ``early_stopping_rounds`` rounds.
* ``"all"``: training stops once no metric has improved for that many rounds
  (every one is stale), for instance when neither the pinball loss nor the
  absolute error keeps falling.

Whatever the rule, the model keeps the trees up to the first metric's best
iteration: a model can only be cut at one iteration, the rule decides when to
stop and the first metric where to cut.

For any other rule, ``early_stopping`` takes a function called after each
iteration with a :class:`~bamboo_forest.StopInfo`: the iteration, the training
and validation losses and metrics, the first metric's best iteration so far
and the history. It returns ``None`` to go on, or the iteration whose trees
to keep. It runs alone or with ``early_stopping_rounds`` (whichever stops
first), with or without validation data:

.. doctest::

   >>> import numpy as np
   >>> rng = np.random.default_rng(0)
   >>> X = rng.random((2000, 4))
   >>> y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.random(2000) > 1).astype(int)
   >>> def gap(info):
   ...     # Stop when the validation loss is 0.05 above the training loss.
   ...     if info.validation["log_loss"] - info.train["log_loss"] > 0.05:
   ...         return info.best_iteration
   ...     return None
   >>> clf = bamboo_forest.BoostClassifier(n_estimators=1000, learning_rate=0.3,
   ...                                     eval_metric="auc", early_stopping=gap)
   >>> clf = clf.fit(X[:1500], y[:1500], eval_set=(X[1500:], y[1500:]))
   >>> clf.n_trees_ == clf.best_iteration_ + 1 < 1000
   True

The core calls the function after each iteration with the values it has
just computed; the history it passes grows by appending, so a call costs the
same at every iteration (1 000 iterations on 20 000 rows: no measurable
difference in training time). Its exceptions end ``fit`` unchanged. In a
distributed fit, only the first worker calls it and every worker follows its
decision, so that a rule depending on time or state cannot make the workers
disagree.

Every iteration records the loss on all training rows (those row
subsampling left out included) and on the validation rows, measured by the
loss's own metric (RMSE for squared error, log loss, NDCG for rankers...);
``training_history_`` holds both curves with the eval metrics' values, names
and directions (``evals_result_`` the same curves as a dict, by data set then
metric name), and the native format stores them (version 11). The training
loss costs one pass over the predictions per iteration, by chunks of rows
summed in a fixed order; distributed, every worker sums its rows (or query
groups) and the sums are reduced, so the curve is the same as on one machine.
On 200 000 rows and 30 features, it adds about 9% to the training time of
symmetric trees (the fastest growth) and 1 to 2% to depth-wise trees.
Metrics: rmse, mae, r2, huber, pinball, Poisson / gamma / Tweedie deviance,
log loss, multiclass log loss, accuracy, AUC; rankers take ranking metrics
(:doc:`ranking`).
