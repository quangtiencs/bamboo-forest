Feature importance
==================

:mod:`bamboo_forest.importance` gathers three ways to ask which features a
fitted model relies on, and :mod:`bamboo_forest.plotting` draws their results
with matplotlib (an optional dependency: ``pip install bamboo_forest[plot]``).

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - function
     - what it measures
     - on which data
   * - :func:`~bamboo_forest.importance.mdi`
     - the split gains stored in the trees
     - the training data (free)
   * - :func:`~bamboo_forest.importance.permutation`
     - the score drop when a column is shuffled
     - any labelled rows; held-out rows for honest estimates
   * - :func:`~bamboo_forest.importance.shap`
     - every feature's exact contribution to every prediction
     - the rows you explain

All three run in the native core, so they work on forests, boosters, rankers
and probabilistic regressors, with categorical, text, vector and geographic
features. Causal and survival forests give split-gain importances
(:func:`~bamboo_forest.importance.mdi`) and partial dependence, but no
permutation importance or SHAP values: they predict no observed target to score
or decompose. See :doc:`../algorithms/importance` for
the definitions.

.. testsetup::

   import matplotlib
   matplotlib.use("Agg")

Permutation importance
----------------------

Shuffle a column across the rows, rescore the model and compare with the
score on the intact data: the drop is what the model loses without the
column's information. On held-out data it measures what the model needs to
generalise, not what it memorised.

.. doctest::

   >>> from bamboo_forest import importance
   >>> rng = np.random.default_rng(0)
   >>> X = rng.random((1000, 4))
   >>> y = 3 * X[:, 0] + X[:, 1] + 0.1 * rng.normal(size=1000)
   >>> X_train, X_test, y_train, y_test = X[:800], X[800:], y[:800], y[800:]
   >>> model = bamboo_forest.RandomForestRegressor(n_estimators=50).fit(X_train, y_train)
   >>> perm = importance.permutation(model, X_test, y_test, n_repeats=10)
   >>> perm.feature_names[perm.order()[:2]].tolist()
   ['f0', 'f1']
   >>> perm.metadata["scoring"], round(perm.metadata["baseline_score"], 2)
   ('r2', 0.98)
   >>> perm.importances.shape  # one score drop per column and repeat
   (4, 10)

The score is that of the estimator's ``score`` (accuracy, R², NDCG@10, mean
log-likelihood) unless ``scoring`` names another: any metric of the core
(``"log_loss"``, ``"auc"``, ``"rmse"``, ``"poisson_deviance"``,
``"ndcg@5"``...), or ``"crps"`` for probabilistic regression. Importances are
signed so that positive means the model got worse, whether the score is to be
maximised or minimised. Rankers need the query groups (``group=``), weights go
in ``sample_weight``.

Permutation works on the *input* columns: a text column, a vector column or a
point-geometry column is shuffled as a whole, with every feature derived from
it. Correlated columns share their importance (shuffling one leaves its
information in the other); permute them together under one name:

.. doctest::

   >>> import pandas as pd
   >>> df = pd.DataFrame({"lat": X[:, 0], "lng": X[:, 0] + 0.01 * X[:, 2], "noise": X[:, 3]})
   >>> clf = bamboo_forest.BoostClassifier(n_estimators=50).fit(df, y > 2)
   >>> grouped = importance.permutation(clf, df, y > 2, columns={"position": ["lat", "lng"]})
   >>> grouped.feature_names.tolist()
   ['position']

Mean decrease in impurity
-------------------------

:func:`~bamboo_forest.importance.mdi` reads the split gains of every tree: its
mean is the model's ``feature_importances_``, its standard deviation is over
the trees, and ``importances`` holds the per-tree shares. It costs nothing but
is measured on the training data, where a model may split on noise, and it
favours features with many distinct values.

.. doctest::

   >>> gains = importance.mdi(model)
   >>> bool(np.allclose(gains.importances_mean, model.feature_importances_))
   True
   >>> gains.importances.shape  # features x trees
   (4, 50)

SHAP values
-----------

:func:`~bamboo_forest.importance.shap` returns a
:class:`~bamboo_forest.importance.ShapExplanation`: the exact SHAP values of
the rows, their base values, and the values of the model's features as the
model sees them (category codes, text tokens, geographic distances). Its
:meth:`~bamboo_forest.importance.ShapExplanation.importance` averages the
absolute values per feature:

.. doctest::

   >>> explanation = importance.shap(model, X_test)
   >>> explanation.values.shape, explanation.data.shape
   ((200, 4), (200, 4))
   >>> raw = explanation.base_values + explanation.values.sum(axis=1)
   >>> bool(np.allclose(raw, model.predict(X_test)))
   True
   >>> explanation.importance().order()[0]
   np.int64(0)

Classifiers with several classes, multi-output regressors and probabilistic
regressors have several outputs: their charts take ``output=`` (a class, a
distribution parameter or a position). ``interactions=True`` adds SHAP
interaction values, ``background=`` gives interventional values.

Charts
------

Every function of :mod:`bamboo_forest.plotting` takes a result above, draws
into ``ax`` or a new figure of ``figsize`` (inches), labels its axes with what
the values measure, uses matplotlib's tight layout, and returns the axes:

.. doctest::

   >>> from bamboo_forest import plotting
   >>> ax = plotting.plot_importance(perm, figsize=(6, 3))
   >>> ax.get_xlabel()
   'decrease in r2 after permutation'
   >>> ax = plotting.plot_shap_summary(explanation, figsize=(7, 3.5))
   >>> ax = plotting.plot_shap_waterfall(explanation, row=0, top=3)

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - function
     - draws
   * - :func:`~bamboo_forest.plotting.plot_importance`
     - bars, the most important feature on top; error bars of one standard
       deviation for permutation importance
   * - :func:`~bamboo_forest.plotting.plot_permutation`
     - box plots of the permutation repeats
   * - :func:`~bamboo_forest.plotting.plot_importance_comparison`
     - several methods side by side, each scaled to its largest importance
   * - :func:`~bamboo_forest.plotting.plot_shap_summary`
     - a beeswarm of SHAP values, coloured by the feature value
   * - :func:`~bamboo_forest.plotting.plot_shap_dependence`
     - the SHAP value of a feature against its value, coloured by an
       interacting feature
   * - :func:`~bamboo_forest.plotting.plot_shap_waterfall`
     - one prediction built up from the expected value
   * - :func:`~bamboo_forest.plotting.plot_shap_interactions`
     - a heat map of mean absolute SHAP interaction values

The example :ref:`sphx_glr_auto_examples_applications_plot_feature_importance.py`
draws each of them on real data.

.. testcleanup::

   import matplotlib.pyplot as plt
   plt.close("all")
