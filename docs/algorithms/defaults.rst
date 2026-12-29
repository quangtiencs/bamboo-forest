Defaults
========

A model with its default parameters should be close to its tuned self, so
that ``fit(X, y)`` is enough. Three defaults are chosen from the data or the
task rather than fixed: boosters pick their number of trees
(``n_estimators="auto"``) and the categorical features they combine
(``cat_combinations="auto"``), and classification forests estimate their
leaves on held-out rows (``honest=None``). All three were chosen, and the
alternatives below rejected, on the 51 datasets of TabArena-Lite
(``benchmarks/defaults.py``).

Protocol
--------

TabArena-Lite is the first split of every dataset of the TabArena benchmark:
38 classification (30 binary) and 13 regression OpenML tasks with 499 to
100 000 training rows, numerical, categorical and missing values. Each
dataset uses folds 0, 1 and 2 of the task's first repeat when it has at most
20 000 rows, fold 0 otherwise. Errors are TabArena's: ``1 - AUC`` (binary),
log loss (multiclass) and RMSE (regression). A variant is compared with a
reference by the geometric mean over datasets of its error ratio (0.95: 5%
less error), with the number of datasets where it wins or loses by more than
0.1%, and the geometric mean of its fit-time ratio (Apple M2, 8 threads).

Random forests
--------------

Against the forests of version 0.7 (scikit-learn's: fully grown trees,
bootstrap, ``sqrt`` features for classification, all for regression, 100
trees):

=============================================  =====  ======  =====  =====  =====  ====
Variant                                        all    binary  multi  regr.  W / L  time
=============================================  =====  ======  =====  =====  =====  ====
extra trees (``splitter="random"``)            0.987  0.993   0.951  0.996  22/27  1.14
extra trees without bootstrap                  1.032  1.027   1.082  1.015  18/32  1.50
oblique splits                                 0.976  0.988   0.921  0.985  30/13  1.87
``min_samples_leaf=3``                         0.954  0.973   0.810  1.009  34/16  0.72
``min_samples_leaf=5``                         0.950  0.967   0.790  1.024  33/17  0.61
``max_features=0.33``                          0.994  1.010   0.867  1.043  22/22  0.99
300 trees                                      0.944  0.979   0.754  0.996  46/5   2.82
honest, ``honest_fraction=0.5``                0.920  0.945   0.706  1.020  35/16  0.64
honest, 0.3                                    0.911  0.946   0.672  1.005  36/15  0.82
honest, 0.2                                    0.905  0.942   0.662  1.001  36/14  0.90
honest, 0.1                                    0.915  0.956   0.670  1.001  31/20  0.96
honest 0.5, extra trees                        0.946  0.959   0.785  1.028  31/20  0.75
honest 0.2, oblique splits                     0.902  0.941   0.661  0.991  42/9   1.65
**default** (honest 0.2, classification only)  0.905  0.942   0.662  1.000  30/7   0.92
=============================================  =====  ======  =====  =====  =====  ====

Honest leaves for classification
   A fully grown classification tree has pure leaves, so each tree votes 0 or
   1 and the forest's probabilities are vote shares: coarse (ties in the
   ranking that AUC measures) and overconfident (zeros that log loss punishes).
   Honest trees (Wager & Athey 2018) grow their structure on part of the rows
   and estimate the class frequencies of the leaves on the others, which
   gives each tree graded, held-out probabilities. With 20% of each tree's
   rows held out, classification errors fall by 5.8% (binary) and 34%
   (multiclass), more than three times as many trees (2.1% and 25%) at a third
   of their cost, and more than larger leaves, which smooth the same way but
   lose resolution. Holding out more rows starves the structure (0.5: binary
   0.945), fewer leaves the estimates noisy (0.1: 0.956). The losses are on
   clean, separable problems (hazelnut-spread +11%, splice +7%), where pure
   leaves are right.

Regression keeps adaptive leaves
   A regression leaf's mean is already graded, so honesty only costs rows:
   0.5 adds 2% error, 0.2 is level (6 wins, 7 losses). ``RandomForestRegressor``
   keeps ``honest=False``; its ``honest_fraction`` default is 0.2 as well,
   for when honesty is asked for (calibrated or inferential uses).

Extra trees and oblique splits stay options
   Random thresholds (Geurts et al. 2006) gain 1.3% alone, lose 2.8% on top
   of honest leaves (0.946 against 0.920 at 0.5), and lose without bootstrap.
   Oblique splits are the most consistent gain on regression (13 of 13
   datasets, 1.5% on average) and add 0.4% on top of honest leaves (1% on
   regression, 0.15% on classification), but cost
   1.7 to 1.9 times the fit time and take SHAP values, ONNX export,
   monotone and interaction constraints and distributed fits away from the
   default model. They are the first option to try on numerical regression
   problems (``oblique=True``).

Distributed fits
   A distributed fit cannot hold rows out (honest leaves draw their rows by
   position, see :doc:`distributed`), so a classifier left at ``honest=None``
   grows adaptive leaves there; ``honest=True`` is rejected by name.

Boosting
--------

Version 0.7 grew a fixed 500 trees at learning rate 0.08. How many trees a
dataset wants varies far more than that: the test error of 3000 iterations at
four learning rates (``benchmarks/defaults.py curves``) is lowest after a
"budget" (learning rate times trees) of less than 1 to more than 200, from
noisy binary problems (blood-transfusion, bank-marketing: 2 to 7) to smooth
regressions (houses, physiochemical-protein: over 200). Against 500 trees at 0.08:

==============  =========  =========  =========  =========
Trees           rate 0.02  rate 0.04  rate 0.08  rate 0.16
==============  =========  =========  =========  =========
500             1.022      0.995      1.000      1.038
1000            0.988      0.994      1.020      1.067
2000            0.986      1.014      1.050      1.100
3000            0.997      1.030      1.071      1.122
==============  =========  =========  =========  =========

The best fixed choice (2000 trees at 0.02) is 1.4% better than 500 trees at
0.08, while stopping each dataset at its best iteration at 0.08 would remove
6.7% of the error. The
budget does not follow the size of the data either (correlation of the
logarithms 0.13): CatBoost's default learning rate, which grows with the
number of rows, cannot find it (it was also tried on the problems of
``benchmarks/compare.py``, see :doc:`boosting`). The number of trees has to
be measured on held-out rows, as scikit-learn's histogram gradient boosting
does with ``early_stopping="auto"``:

==================================================  =====  ======  ======  ======  =====  =====
Variant (against 500 trees at 0.08)                 all    binary  multi   regr.   W / L  time
==================================================  =====  ======  ======  ======  =====  =====
``random_strength=1``                               0.999  0.998   0.997   1.000   19/25  1.12
``boosting_type="ordered"``                         1.021  1.022   1.003   1.031   11/39  1.55
stop early on 10% held out, rate 0.08               0.982  0.980   0.988   0.982   34/16  0.85
stop early on 10% held out, rate 0.04               0.974  0.971   0.979   0.978   37/14  1.67
same, then refit on every row (1.1 x trees), 0.04   0.954  0.957   0.921   0.968   43/7   4.12
**default**: same at rate 0.08 (``boost_auto``)     0.961  0.965   0.932   0.971   40/9   1.21
==================================================  =====  ======  ======  ======  =====  =====

``n_estimators="auto"`` (``BoostClassifier``, ``BoostRegressor``)
   Without validation data, 10% of the rows are held out (stratified by
   class for classification, whole query groups for ranking), boosting
   stops when the loss on them has not improved for ``early_stopping_rounds``
   iterations (100 by default), and the model is refitted on every row with
   1.1 times the best number of trees (the refit sees 1/0.9 times as many
   rows). Stopping alone gains 1.8%, but leaves 10% of the rows out of the
   model; the refit gains 3.9%, on small datasets as well (4.1% below 5000
   rows), where the rows matter most. A learning rate of 0.04 adds 0.7% at
   3.4 times the fit time, so 0.08 stays. The fit costs 1.2 times as long as
   500 trees: the search stops early on most datasets, and the refit is
   often shorter than 500 trees.

   With ``eval_set`` (or ``validation_fraction``), boosting stops early on it
   and keeps the best iteration, like CatBoost's ``use_best_model``; there is
   no refit (the rows of the eval set are not training rows). At most 5000
   trees are grown. Below 200 rows nothing is held out and 500 trees are
   grown; so are distributed fits without an eval set (rows cannot be held
   out across workers), and fits whose held-out or kept rows all have zero
   weight. An ``early_stopping`` function runs on the held-out rows. The two
   parts of the rows are copied (as ``float64``) for the search, like
   ``validation_fraction``. An integer ``n_estimators`` grows that many trees,
   as before. ``n_trees_`` is the number grown, ``training_history_`` that of
   the refit (training loss only).

Split-score noise and ordered boosting stay off
   ``random_strength=1`` (CatBoost's default) is level (19 wins, 25 losses),
   ordered boosting loses 2.1% at 1.55 times the cost.

Oblique splits stay off
   They gained +0.002 to +0.003 in score on boosters (:doc:`trees`) at four
   times the fit time.

``BoostRanker`` and ``ProbabilisticRegressor`` keep 500 iterations: no ranking
or distributional dataset was part of these runs. ``BoostRanker`` accepts
``n_estimators="auto"`` (query groups are held out whole).

Toward CatBoost's other defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On top of ``n_estimators="auto"`` (``boost_auto`` above, which combines no
categorical features), the remaining differences from CatBoost were measured.
Combinations of categorical features are formed on datasets whose subsets
stay within 256 (23 of 51), the others keep none:

=========================================================  =====  ======  ======  ======  =====  =====
Variant (against ``boost_auto``)                           all    binary  multi   regr.   W / L  time
=========================================================  =====  ======  ======  ======  =====  =====
learning rate 0.05 (patience 160)                          0.998  0.997   0.997   0.999   30/18  1.62
learning rate 0.04 (patience 200)                          0.996  0.998   0.986   0.999   32/15  2.07
``binning="greedy_logsum"`` (CatBoost's borders)           1.002  1.004   0.996   1.003   15/22  0.96
``sampling="mvs"``                                         1.004  1.007   0.996   1.004   16/31  1.10
``cat_priors=(0, 0.5, 1)``                                 1.003  1.002   1.000   1.007   4/10   1.07
``cat_counter=True``                                       1.000  1.000   1.000   1.000   7/7    1.04
``cat_combinations=2`` (every categorical feature)         1.010  1.014   1.010   1.002   5/16   1.40
``cat_combinations=4`` (every categorical feature)         1.012  1.020   1.002   1.001   5/17   1.62
**default**: ``cat_combinations="auto"``                   0.995  0.990   1.004   1.000   3/1    1.10
=========================================================  =====  ======  ======  ======  =====  =====

``cat_combinations="auto"`` (``BoostClassifier``, ``BoostRegressor``)
   Combines only the features encoded by target statistics (above 16
   categories), in subsets of 2 up to the largest size (at most 4) that adds
   at most 256 combinations. Combining every categorical feature removes 25%
   of Amazon_employee_access's error (9 features of 67 to 7518 categories)
   but adds 11% to 21% to credit-g, Marketing_Campaign, qsar-biodeg and
   in_vehicle_coupon_recommendation, whose categories are few: a tree splits
   on those directly and finds their interactions, while an encoded feature
   is one statistic that hides them. Choosing between the two on the 10% held
   out by ``n_estimators="auto"`` does not work: the held-out log loss
   preferred the combinations on every fold of qsar-biodeg and seismic-bumps,
   whose test error they raised by 1% to 23%. ``"auto"`` touches 5 datasets:
   Amazon_employee_access (−25%), Diabetes130US (−1.7%), kddcup09_appetency,
   SDSS17 (level) and students_dropout_and_academic_success (+2.9%, eight
   features of 17 to 46 categories, multiclass), and costs 1.1 times the fit
   time (3.6 times on Amazon). Against 500 trees, the two defaults remove
   4.4% of the error.

A lower learning rate and the other statistics of CatBoost stay off: none
gains more than 0.4%, the learning rate at twice the fit time.

On the TabArena leaderboard
---------------------------

TabArena's own pipeline scores the same defaults differently. Each model,
wrapped as an AutoGluon model, is fitted by 8-fold bagging on the first split
of the 51 TabArena-Lite datasets. It is then ranked by Elo against the 138
entries of the leaderboard (TabArena of 2026-12-23: default, tuned and
ensembled configurations of every method), calibrated so that
scikit-learn's random forest scores 1000 (95% intervals of about ±50 for
boosters, ±85 for forests). The rows below are default configurations:

======================================================  ====  ====
Model (default configuration)                           Elo   Rank
======================================================  ====  ====
CatBoost                                                1339  69
**Boosting, default**                                   1309  77
Boosting, 10 000 trees stopped on AutoGluon's folds     1298  79
Boosting, ``n_estimators="auto"`` without combinations  1291  83
Boosting, 500 trees (version 0.7)                       1154  115
LightGBM                                                1147  117
**Random forest, default** (honest classification)      1049  127
ExtraTrees (scikit-learn)                               1010  132
Random forest, adaptive leaves (version 0.7)            1008  133
RandomForest (scikit-learn)                             1000  134
======================================================  ====  ====

Elo counts wins rather than their size, so the same changes weigh more here:
``n_estimators="auto"`` beats 500 trees on 80% of the datasets (+137 Elo),
and honest leaves beat adaptive ones on 66% (+41 Elo). With nothing but
``fit(X, y)``, the booster matches a wrapper that stops it on the folds
AutoGluon holds out, with the metric being scored (it wins 49% of the
datasets against it).
``cat_combinations="auto"`` adds 18 Elo: few datasets change, but on Amazon
the error goes from 25% above CatBoost's (its largest win) to 4% below.
CatBoost's remaining lead is on small datasets with few or no categorical
features (polish_companies_bankruptcy, qsar-biodeg, maternal_health_risk,
airfoil_self_noise, diabetes, blood-transfusion-service-center: 6% to 11%
less error than Bamboo Forest), which none of the variants above changes.

The table is a snapshot of the comparison that chose the defaults. The
README's chart places the defaults on the full leaderboard: ``make tabarena``
(``benchmarks/tabarena/``) reruns the default booster and random forest under
the same protocol on request, into ``benchmarks/results/tabarena.json``; the
caption under the chart gives the date and version of the run (ADR-43,
ADR-44).
