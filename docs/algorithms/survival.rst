Survival forests
================

:class:`~bamboo_forest.SurvivalForest` estimates the survival curve
:math:`S(t \mid x) = P(T > t \mid X = x)` of a duration :math:`T` (time to an
event: death, failure, churn) from right-censored data: for some rows the event
had not happened by the end of follow-up, and only that time is known
(``censored=True``). The method assumes that censoring is independent of the
duration given the features. :class:`~bamboo_forest.ProbabilisticRegressor`
fits parametric distributions to the same kind of data (:doc:`probabilistic`);
a survival forest makes no assumption on the shape of the curve.

Splits
------

Splits maximize the log-rank statistic between the two children (random
survival forests, Ishwaran, Kogalur, Blackstone & Lauer, Annals of Applied
Statistics 2008). With :math:`d_k` events and :math:`Y_k` rows at risk at the
node's event time :math:`t_k`, of which :math:`d_{L,k}` and :math:`Y_{L,k}` in
the left child,

.. math::

   \frac{\left(\sum_k d_{L,k} - Y_{L,k} \frac{d_k}{Y_k}\right)^2}
        {\sum_k \frac{Y_{L,k}}{Y_k}\left(1 - \frac{Y_{L,k}}{Y_k}\right)\frac{Y_k - d_k}{Y_k - 1} d_k}.

A node with more than 128 distinct event times groups them into 128 intervals
holding about as many events each, so that a bin of a feature's histogram holds
the events and the exits of every interval; the statistic is computed on the
intervals. Features are binned (``max_bins``) as for the other models; numerical
thresholds send missing values to either side, categories
are sorted by their share of events, and ``max_features`` features
(:math:`\sqrt p` by default) are drawn per node. Each child keeps at least
``min_samples_leaf`` rows, ``alpha`` of the node's rows and ``alpha`` of its
events (and at least one event). Splits count rows: sample weights only enter
the curves.

Trees are grown as in generalized random forests (Athey, Tibshirani & Wager,
Annals of Statistics 2019, ADR-40): ``sample_fraction`` of the rows drawn
without replacement, of which ``honest_fraction`` choose the splits and the
others fill the leaves when ``honest`` (the default); a leaf that none of the
second part reaches is removed.

Curves
------

A tree keeps, for each leaf, its estimation rows, so the model holds about
``4 × n_estimators × n × sample_fraction × (1 - honest_fraction)`` bytes of row
indices (1 GB for a million training rows with the defaults; ``honest=False``
doubles it). The curve at :math:`x` weights
each training row by :math:`\alpha_i(x)`, how often it shares a leaf with
:math:`x` (each tree's leaf weighing one), and takes the Kaplan–Meier estimate
of the weighted rows,

.. math::

   \hat S(t \mid x) = \prod_{t_k \le t} \left(1 - \frac{\sum_{i:\,T_i = t_k,\ \text{event}} \alpha_i(x)}{\sum_{i:\,T_i \ge t_k} \alpha_i(x)}\right),

or, with ``prediction_type="nelson-aalen"``, :math:`\exp(-\hat H(t \mid x))` with
the Nelson–Aalen cumulative hazard :math:`\hat H = \sum_{t_k \le t} d_k / Y_k`
of the same weighted rows. Curves are step functions of the training event
times (``unique_times_``), equal to one before the first; ``predict_survival``
and ``predict_cumulative_hazard`` evaluate them at any times. ``predict`` gives
the restricted mean survival time, the area under the curve up to the last
training event time, so that a higher value means a longer expected duration,
and ``score`` is Harrell's concordance index of it
(:func:`~bamboo_forest.concordance_index`): among the pairs whose order is
known, the share where the row that failed first had the higher risk.

Defaults
--------

The reference implementation uses leaves of at least 15 rows and all features
(for up to 20 or so of them). On the datasets below, leaves of 15 left the
smallest one (137 rows) without a single split, a concordance of 0.5, and
:math:`\sqrt p` candidate features gave a higher concordance on three of five
datasets. Mean concordance over five 75 / 25 splits, 500 trees (candidate
features, minimum leaf size):

=================  ==========  ==============  ==========  ==============
dataset            all, ≥ 15   sqrt(p), ≥ 15   all, ≥ 5    sqrt(p), ≥ 5
=================  ==========  ==============  ==========  ==============
WHAS500            0.735       0.750           0.743       **0.752**
GBSG2              0.668       0.673           0.679       **0.682**
veterans           0.500       0.500           **0.707**   0.697
ACTG 320 (AIDS)    **0.742**   0.729           0.736       0.731
flchain            0.922       0.920           **0.925**   **0.925**
=================  ==========  ==============  ==========  ==============

So the defaults are ``min_samples_leaf=5`` and ``max_features="sqrt"``.

Benchmark
---------

The real datasets shipped with scikit-survival, five random 75 / 25 splits.
Both libraries grow 500 trees and keep their other defaults; scikit-survival
0.28's ``RandomSurvivalForest`` gets one-hot categories and median-imputed
missing values (flchain). Harrell's concordance index of each library's risk
score and the integrated Brier score of the curves (lower is better) between the
10th and 80th percentiles of the test event times
(``benchmarks/causal_survival.py``):

===============  =====  ========  =========  =========  ===========  ===========  ========
dataset          rows   censored  C, Bamboo  C, sksurv  IBS, Bamboo  IBS, sksurv  speed-up
===============  =====  ========  =========  =========  ===========  ===========  ========
GBSG2            686    56%       **0.682**  0.675      **0.155**    0.156        9×
WHAS500          500    57%       0.752      **0.754**  0.162        **0.158**    10×
veterans         137    7%        **0.697**  0.695      0.192        **0.180**    49×
flchain          7 874  72%       0.925      **0.932**  0.059        **0.057**    30×
ACTG 320 (AIDS)  1 151  92%       **0.731**  0.725      0.043        0.043        11×
===============  =====  ========  =========  =========  ===========  ===========  ========

The concordance is level: higher on three datasets, and no difference exceeds
0.007. scikit-survival's curves have a slightly lower Brier score on three
datasets (by 0.002 to 0.012); its trees see more rows (a bootstrap of every
row, leaves of 3 rows) than honest trees on half-samples, which trade some
precision for curves estimated on rows that did not choose the splits. Fit and
prediction take 1/9 to 1/49 of scikit-survival's time (all 8 cores of an Apple
M2 for both).

The parameters: see :doc:`/api/parameters` (``survival``).
