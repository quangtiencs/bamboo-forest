Feature importance
==================

:mod:`bamboo_forest.importance` offers three measures; each is computed in the
core (``importance`` module) from a fitted model, and
:doc:`../user_guide/inspection` shows how to use and draw them.

Mean decrease in impurity
-------------------------

Every split records its gain: the decrease of the training loss it brings
(variance for regression forests, the Gini impurity for classification
forests, the regularised second-order gain for boosting). A tree's gains are
summed per feature and normalised to sum to one; ``feature_importances_`` is
their mean over the trees, normalised again (Breiman 2001). An oblique split
shares its gain equally among its features, a column of target statistics
credits its categorical feature, and a combination of categorical features
shares its gain equally among them.

:func:`~bamboo_forest.importance.mdi` returns the per-tree shares as well, so
their spread over the trees is available. Two biases are known (Strobl et al.
2007, *Bias in random forest variable importance measures*): gains are
measured on the training rows, where deep trees also split on noise, and a
feature with many distinct values offers more candidate splits, hence more
chances of a large gain by chance. Binned features soften the second (at most
``max_bins`` thresholds per feature), not the first.

Permutation importance
----------------------

Permutation importance (Breiman 2001; Fisher, Rudin & Dominici 2019, *All
models are wrong, but many are useful*) is

.. math::

   I_j = \frac{1}{R} \sum_{r=1}^{R} \left( s(f, X, y) - s(f, X^{\pi_r}_j, y) \right)

for a score :math:`s` (to maximise; the sign is flipped for losses), where
:math:`X^{\pi_r}_j` is :math:`X` with column :math:`j` reordered by the random
permutation :math:`\pi_r` of the rows. A permutation keeps the column's
marginal distribution and breaks its link with the target and with the other
columns. :math:`I_j` is therefore what the model loses without the column,
on the rows given: on held-out rows, what it needs to generalise.

* Columns are the model's *inputs*, as given to ``fit``: a text column, a
  vector column or a point geometry is permuted as a whole, with the features
  derived from it (tokens, dimensions, geographic layers), since permuting a
  derived feature alone would produce rows no input can.
* A group of columns is permuted by one permutation, so the group keeps its
  joint distribution. Correlated columns should be grouped. Permuted alone,
  a column either looks unimportant (its information remains in the others)
  or too important: its values meet values of the other columns they never
  meet in the data, where the model extrapolates (Hooker, Mentch & Zhou
  2021, *Unrestricted permutation forces extrapolation*). The example
  :ref:`sphx_glr_auto_examples_applications_plot_feature_importance.py`
  shows both.
* Each permutation is drawn from the seed, the group and the repeat only, and
  predictions are reduced in a fixed order, so results do not depend on
  ``n_jobs``.
* Scores are computed by the core's metrics on the ``predict`` view
  (probabilities for classifiers; class codes as targets), averaged over the
  outputs of multi-output regressors, per query group for ranking metrics,
  and from the ``nll`` and ``crps`` views for probabilistic regression.
  ``log_loss`` is the binary or multiclass log loss as the model has two or
  more classes.

A model is scored :math:`1 + R \times (\text{number of groups})` times; each
score is one prediction pass over the rows.

SHAP values
-----------

:func:`~bamboo_forest.importance.shap` wraps the exact TreeSHAP algorithms of
:doc:`trees` (path-dependent, interventional and interaction values) and adds
the values of the model's features for every row: the inputs, then the
features a pipeline derives from them, read by the core's ``features`` view so
that a model loaded in JavaScript gets the same matrix. The mean absolute SHAP
value of a feature (Lundberg et al. 2020) is its average contribution to the
raw output, in the unit of that output (a probability for forest classifiers,
log-odds for binary boosters).
