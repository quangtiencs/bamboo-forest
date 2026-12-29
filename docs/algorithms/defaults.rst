Defaults
========

A model with its default parameters should be close to its tuned self, so
that ``fit(X, y)`` is enough. Two defaults are chosen from the data or the
task rather than fixed: boosters pick their number of trees
(``n_estimators="auto"``), and classification forests estimate their leaves
on held-out rows (``honest=None``). Both were chosen, and the alternatives
below rejected, on the 51 datasets of TabArena-Lite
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
**default**: same at rate 0.08                      0.961  0.965   0.932   0.971   40/9   1.21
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
