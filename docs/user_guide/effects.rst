Feature effects
===============

Importances say *which* features a model uses; :mod:`bamboo_forest.inspection`
shows *how* the prediction changes with each of them.
:func:`~bamboo_forest.inspection.partial_dependence` varies one input column at
a time over a grid of values, on a sample of rows, and returns everything
:mod:`bamboo_forest.plotting` draws (matplotlib, an optional dependency:
``pip install bamboo_forest[plot]``). :doc:`../algorithms/effects` gives the
definitions.

.. testsetup::

   import matplotlib
   matplotlib.use("Agg")

.. doctest::

   >>> from bamboo_forest import inspection
   >>> rng = np.random.default_rng(0)
   >>> X = rng.random((2000, 3))
   >>> y = 3 * X[:, 0] + np.where(X[:, 2] > 0.5, X[:, 1], -X[:, 1])
   >>> model = bamboo_forest.BoostRegressor().fit(X[:1500], y[:1500])
   >>> effects = inspection.partial_dependence(model, X[1500:], y[1500:])
   >>> effects
   PartialDependence(3 features, 500 rows, prediction)
     FeatureEffect('f0', numerical, 30 grid values, 500 rows, 1 output(s))
     FeatureEffect('f1', numerical, 30 grid values, 500 rows, 1 output(s))
     FeatureEffect('f2', numerical, 30 grid values, 500 rows, 1 output(s))

Each :class:`~bamboo_forest.inspection.FeatureEffect` holds, for its grid of
values (the column's quantiles between the 2.5% and 97.5% levels, all its
values when it has few, or its most frequent categories):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - attribute
     - what it is
   * - ``ice``
     - *individual conditional expectation*: the prediction of every row with
       the feature set to each grid value (rows x grid x outputs)
   * - ``average``
     - *partial dependence*: the mean of the ICE curves
   * - ``ale``
     - *accumulated local effects*: prediction changes measured only on rows
       near each value, accumulated (numerical features)
   * - ``mean_prediction``, ``mean_target``
     - *conditional means*: the mean prediction and, given ``y``, the mean
       target of the rows whose value is nearest each grid value
   * - ``missing``
     - the prediction of every row with the feature missing
   * - ``values``, ``counts``
     - the feature's value in every row, and the rows nearest each grid value

.. doctest::

   >>> f0, f1 = effects["f0"], effects["f1"]
   >>> round(float(f0.average[-1, 0] - f0.average[0, 0]), 1)  # about 3 x 0.95
   2.8
   >>> round(f1.effect_range(), 1), round(f1.heterogeneity(), 2)  # flat on average, not row by row
   (0.0, 0.25)

``f1`` raises the prediction when ``f2 > 0.5`` and lowers it otherwise: its
partial dependence is flat, its ICE curves are not. Partial dependence hides
interactions; :meth:`~bamboo_forest.inspection.FeatureEffect.heterogeneity`
(the spread of the ICE curves once each is shifted to mean zero) reveals
them.

When to trust which curve
-------------------------

* **Partial dependence** sets a column while keeping the others, so with
  correlated columns it asks the model about rows that never occur (latitude
  of San Francisco with longitude of Los Angeles). There the model
  extrapolates.
* **Accumulated local effects** only compare predictions of rows near each
  value: where they part from partial dependence, the model is extrapolating,
  and ALE is the curve to read.
* **Conditional means** are what the data show: they include the effects of
  every feature correlated with this one. The gap between mean prediction and
  mean target shows where the model is biased; compute effects on held-out
  rows for that.
* **Missing values** are values like any other for Bamboo Forest's trees:
  the ``missing`` predictions show where the model sends them.

Charts
------

:func:`~bamboo_forest.plotting.plot_partial_dependence` draws one feature,
:func:`~bamboo_forest.plotting.plot_partial_dependence_grid` several: by
default the 9 whose partial dependence varies most (``top=None`` draws them
all), on a shared vertical scale so effects compare:

.. doctest::

   >>> from bamboo_forest import plotting
   >>> ax = plotting.plot_partial_dependence(effects, "f0", figsize=(6, 4.5))
   >>> ax.get_ylabel()
   'prediction'
   >>> ax = plotting.plot_partial_dependence(effects, "f1", centered=True)
   >>> axes = plotting.plot_partial_dependence_grid(effects, ncols=3)

Each panel shows thin grey ICE curves, a band holding the middle 80% of all
ICE curves, partial dependence (thick blue), accumulated local effects
(dash-dotted), the mean prediction (dashed orange) and mean target (black
dots) of the rows near each value, a histogram of the feature below, and,
when the feature has missing values, the same marks for them on the right.
The panel title gives the range of the partial dependence and the ICE spread.
``centered=True`` starts every curve at zero (c-ICE) to compare shapes;
classifiers draw the positive class, or every class for multi-class
probabilities, the 8 most likely when there are more (``output=`` picks
one). Long category names lose their middle to an ellipsis, and when a
panel is too narrow for every category only every n-th is labelled.

Interactive view
----------------

In a notebook (Jupyter, VS Code, Colab), a
:class:`~bamboo_forest.inspection.PartialDependence` displays itself as an
interactive view, and :meth:`~bamboo_forest.inspection.PartialDependence.to_html`
writes the same view to a page:

.. doctest::

   >>> page = effects.to_html(features=["f1", "f2"], centered=True)
   >>> page.startswith("<!DOCTYPE html>")
   True

* on the left, every feature with an importance bar, its kind and whether it
  has missing values; a search box (several words must all match), sorting by
  importance, ICE spread or name, and buttons to select the first 9, every
  match, or none;
* above the panels, a toggle per curve that doubles as its legend, the
  output (a class, or every class together), centring, one vertical scale
  for every panel, the number of ICE curves and of columns;
* a tooltip with every value under the cursor, light and dark colours
  (following the notebook's theme).

The view is one block of HTML holding its data and a small script: no
library, no server, no network, so it works offline and in a file sent by
e-mail. It holds at most 50 ICE curves per feature and output (of those
kept by ``partial_dependence``), fewer when they would exceed about 4 MB
(``to_html(n_ice=...)``): a page of 200 features and 10 classes weighs about
8 MB.

Options
-------

``features`` picks the input columns (a vector column's dimensions by name,
``emb[0]``; text columns cannot be varied), ``grid_size`` and
``percentiles`` the grid, ``n_samples`` (2000) the rows, drawn with
``random_state``. Each grid value costs one prediction of the sampled rows,
ALE two more per feature; predictions run in parallel over the grid values,
and results do not depend on ``n_jobs``. Partial dependence, the band of the
ICE curves (:meth:`~bamboo_forest.inspection.FeatureEffect.band`, from the
quantiles of all curves) and their spread use every sampled row, but only
``n_ice`` (100) curves are kept, so memory does not grow with ``n_samples``:
200 features of a 10-class model take about 60 MB. ``response`` picks the prediction
to explain: ``"raw"`` for log-odds of boosters, ``"score_samples"`` for
isolation forests, ``"log_density"`` for density forests.
:meth:`~bamboo_forest.inspection.PartialDependence.importance` scores the
features by how much their partial dependence varies.

The example :ref:`sphx_glr_auto_examples_applications_plot_feature_effects.py`
draws effects on house prices and census incomes.

.. testcleanup::

   import matplotlib.pyplot as plt
   plt.close("all")
