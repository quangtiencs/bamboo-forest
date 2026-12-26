Causal forests
==============

:class:`~bamboo_forest.CausalForest` estimates how the effect of a treatment
varies across people: the conditional average treatment effect
:math:`\tau(x) = E[Y(1) - Y(0) \mid X = x]` of a binary or continuous treatment
:math:`W` on an outcome :math:`Y`, with confidence intervals. It follows causal
forests (Wager & Athey, JASA 2018) in the form of generalized random forests
(Athey, Tibshirani & Wager, Annals of Statistics 2019). The trees are grown by
the shared builder of ``models::grf`` (ADR-40), not by the gradient learner of
the other supervised models.

The estimates are causal only under the usual assumptions: no unmeasured
confounder (given :math:`X`, the treatment is as good as random) and overlap
(every kind of row has a chance of being treated and untreated). The forest
cannot check either.

Orthogonalization
-----------------

The outcome and the treatment are first centred on their conditional means
(Robinson 1988): :math:`\tilde Y = Y - \hat m(X)` and :math:`\tilde W = W - \hat
e(X)`, with :math:`m(x) = E[Y \mid X = x]` and :math:`e(x) = E[W \mid X = x]`
(the propensity score for a binary treatment). Without ``y_hat`` or
``treatment_hat``, each is the out-of-bag prediction of a regression forest
(``max(50, n_estimators / 4)`` trees on half-samples drawn without replacement,
leaves of at least 5 rows), so that no row is predicted by trees that saw it.
Centring removes the part of the outcome explained by the features and the part
of the treatment that the features predict, so a confounder that drives both
does not pass for an effect. Known randomization probabilities are best passed
as ``treatment_hat``.

Splits
------

Each tree estimates, in every leaf, the slope of :math:`\tilde Y` on
:math:`\tilde W`. Splits look for the largest change in that slope (the
gradient criterion of generalized random forests). In a node :math:`P` with
slope :math:`\hat\tau_P` and means :math:`\bar W_P, \bar Y_P`, each row gets the
pseudo-outcome

.. math::

   \rho_i = \frac{(\tilde W_i - \bar W_P)\left(\tilde Y_i - \bar Y_P - \hat\tau_P (\tilde W_i - \bar W_P)\right)}{\operatorname{Var}_P(\tilde W)}

and the split maximizes :math:`\sum_{c \in \{L, R\}} (\sum_{i \in c} \rho_i)^2 /
|c|`, the variance reduction of a regression tree on :math:`\rho`. The sums only
need five moments of the rows (:math:`\sum 1, \sum \tilde W, \sum \tilde Y,
\sum \tilde W^2, \sum \tilde W \tilde Y`), so a node builds one histogram of
moments per candidate feature over the binned features and scans it as the
other learners do: numerical thresholds with missing values sent to either side,
categories sorted by their mean pseudo-outcome. ``max_features`` features are
drawn per node (all of them by default).

A split is allowed only if each child keeps:

* ``min_samples_leaf`` rows whose treatment is above the node's mean
  treatment and as many below it (treated and control rows for a binary
  treatment), so that every leaf can estimate a slope;
* ``alpha`` of the node's treatment variation :math:`\sum (\tilde W - \bar W_P)^2`.

``imbalance_penalty`` subtracts ``imbalance_penalty × (1 / size_L + 1 / size_R)``
from the gain, sizes measured by the same treatment variation.

Honesty and prediction
----------------------

Each tree draws ``sample_fraction`` of the rows without replacement. With
``honest=True`` (the default), ``honest_fraction`` of them choose the splits and
the others fill the leaves; a leaf that none of the second part reaches is
removed (the split above it goes, its sibling takes over the region). A leaf
stores the means of :math:`\tilde W, \tilde Y, \tilde W^2, \tilde W \tilde Y`
over its estimation rows, and a prediction averages these four moments over the
trees before taking the slope:

.. math::

   \hat\tau(x) = \frac{\overline{\tilde W \tilde Y} - \overline{\tilde W}\;\overline{\tilde Y}}{\overline{\tilde W^2} - \overline{\tilde W}^2},

which is the weighted least-squares slope with the forest weights
:math:`\alpha_i(x)` (how often row :math:`i` shares a leaf with :math:`x`, each
tree's leaf weighing one). ``oob_prediction_`` holds the same estimate for each
training row from the trees whose subsample left it out.

Confidence intervals
--------------------

Trees are grown in groups of ``ci_group_size`` (2 by default) whose subsamples
come from one half-sample of the data (little bags, Sexton & Laake 2009). With
:math:`\psi_b` the mean, over the leaf of tree :math:`b`, of the influence
:math:`(\tilde W - \bar W)(\tilde Y - \bar Y - \hat\tau (\tilde W - \bar W))`,
the spread of the group means of :math:`\psi`, minus the share due to the trees
within a group, estimates the variance of their average; dividing by the squared
treatment variance gives :math:`\operatorname{Var}(\hat\tau(x))`
(``predict(X, return_std=True)``, ``predict_interval``). A small or negative
difference is replaced by its posterior mean under a flat prior on positive
values, so the variance stays positive. The intervals are pointwise and assume
the forest's bias is small next to its noise, which needs enough data: on the
benchmark below, 95% intervals cover the true effect 84% to 92% of the time.

Average effects
---------------

``average_treatment_effect(target)`` (binary treatments) averages doubly robust
scores built from the out-of-bag effects :math:`\hat\tau_i` and the nuisance
estimates, with :math:`\hat\mu_0 = \hat m - \hat e \hat\tau` and
:math:`\hat\mu_1 = \hat m + (1 - \hat e) \hat\tau`:

``all``
   :math:`\frac1n \sum \hat\tau_i + \frac{W_i (Y_i - \hat\mu_{1,i})}{\hat e_i} - \frac{(1 - W_i)(Y_i - \hat\mu_{0,i})}{1 - \hat e_i}`
   (augmented inverse-propensity weighting).
``treated`` / ``control``
   The same scores restricted to the treated (control) rows, reweighting the
   other group by :math:`\hat e / (1 - \hat e)` (resp. its inverse).
``overlap``
   Rows weighted by :math:`\hat e (1 - \hat e)`, the rows whose treatment is least
   predictable: it stays finite when propensities near 0 or 1 make the others
   explode (they raise an error at exactly 0 or 1).

Standard errors come from the scores' empirical variance; sample weights weight
the scores.

Differences from the reference implementation
---------------------------------------------

The method follows generalized random forests, with the choices of the rest of
Bamboo Forest: features are binned (``max_bins``), categories are native (sorted
by their mean pseudo-outcome at each node) and missing values are routed to the
better side, where the reference expects numerical inputs. ``max_features``
defaults to every feature where the reference draws
:math:`\min(\lceil\sqrt p\rceil + 20, p)`, the same for up to 20 or so features.
Clustered standard errors, parameter tuning, best linear projections and tests
of calibration are not offered.

Benchmark
---------

The simulations of Wager & Athey (2018): ten uniform covariates, effect
:math:`\tau(x) = \varsigma(x_1)\varsigma(x_2)` with
:math:`\varsigma(u) = 1 + 1/(1 + e^{-20(u - 1/3)})`, a randomized treatment
(:math:`e = 0.5`) or a confounded one (:math:`e(x) = (1 + B_{2,4}(x_3))/4`,
:math:`m(x) = 2x_3 - 1`), unit normal noise; three seeds, 2 000 test points.
EconML 0.17's ``CausalForestDML`` gets random forests as nuisance models, like
the ones ``CausalForest`` uses inside; both grow 2 000 trees and keep their
other defaults (``benchmarks/causal_survival.py``):

==========  =====  =============  ===========  ============  ==============  =========  =============
treatment   rows   library        effect RMSE  95% coverage  interval width  ATE error  fit + predict
==========  =====  =============  ===========  ============  ==============  =========  =============
randomized  2 000  Bamboo Forest  **0.195**    0.880         0.678           0.018      1.0 s
                   EconML         0.198        0.876         0.673           **0.014**  5.9 s
randomized  8 000  Bamboo Forest  **0.122**    0.924         0.480           **0.003**  4.8 s
                   EconML         0.126        0.932         0.497           0.006      19.4 s
confounded  2 000  Bamboo Forest  **0.212**    0.841         0.669           0.033      1.0 s
                   EconML         0.220        0.841         0.666           **0.024**  5.6 s
confounded  8 000  Bamboo Forest  **0.136**    0.897         0.478           **0.005**  4.5 s
                   EconML         0.144        0.902         0.510           0.009      18.6 s
==========  =====  =============  ===========  ============  ==============  =========  =============

Both libraries estimate the effects equally well (Bamboo Forest's error is 1% to
6% lower) with intervals of the same width and coverage: below the nominal 95%
at 2 000 rows, where the forest's bias at the steps of :math:`\tau` is not small
next to its noise, and closer to it at 8 000. Every average-effect interval
covered the true average. Bamboo Forest fits and predicts in a sixth to a
quarter of the time (all 8 cores of an Apple M2 for both).

The parameters: see :doc:`/api/parameters` (``causal``).
