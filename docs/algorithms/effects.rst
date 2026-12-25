Feature effects
===============

:func:`~bamboo_forest.inspection.partial_dependence` computes, in the core
(``inspection`` module), four views of how a model's prediction :math:`f`
depends on one input column :math:`j`, on a sample of rows
:math:`x^{(1)}, \dots, x^{(n)}`; :doc:`../user_guide/effects` shows how to use
and draw them.

Grid
----

A numerical column runs over the quantiles of its non-missing values at
``grid_size`` levels evenly spaced between ``percentiles`` (2.5% and 97.5% by
default, linear interpolation, duplicates removed), so sparse tails do not
stretch the axis; a column with at most ``grid_size`` distinct values uses
them all. A categorical column uses its ``grid_size`` most frequent
categories. The grid is taken over all rows given; the effects over
``n_samples`` rows drawn without replacement from the seed.

Individual conditional expectation and partial dependence
---------------------------------------------------------

The ICE curve of row :math:`i` (Goldstein, Kapelner, Bleich & Pitkin 2015,
*Peeking inside the black box*) is
:math:`v \mapsto f(v, x^{(i)}_{-j})`: its prediction with column :math:`j` set
to :math:`v` and the other columns kept. Partial dependence (Friedman 2001,
*Greedy function approximation*) is their mean,

.. math::

   \mathrm{PD}_j(v) = \frac{1}{n} \sum_{i=1}^{n} f(v, x^{(i)}_{-j}).

It is the effect of column :math:`j` when :math:`f` is additive in it. Two
things break that reading:

* *interactions*: curves of different shapes average to a curve that matches
  none of them. The heterogeneity reported by
  :meth:`~bamboo_forest.inspection.FeatureEffect.heterogeneity` is the
  standard deviation across rows of the curves shifted to mean zero over the
  grid, averaged over the grid; it is zero exactly when every curve is a
  shifted copy of the others;
* *correlated columns*: the pairs :math:`(v, x^{(i)}_{-j})` include rows that
  do not occur, where the model extrapolates (Hooker, Mentch & Zhou 2021).

Accumulated local effects
-------------------------

ALE (Apley & Zhu 2020, *Visualizing the effects of predictor variables in
black box supervised learning models*) average prediction *differences* over
the rows whose value lies in each grid interval, so no row leaves the
neighbourhood of the data. With grid values :math:`z_0 < \dots < z_G` and
:math:`N_t` the rows in :math:`(z_{t-1}, z_t]` (rows below :math:`z_0` join the
first interval, rows above :math:`z_G` the last),

.. math::

   \mathrm{ALE}_j(z_t) = \sum_{s=1}^{t} \frac{1}{|N_s|} \sum_{i \in N_s}
   \left( f(z_s, x^{(i)}_{-j}) - f(z_{s-1}, x^{(i)}_{-j}) \right),

then shifted so that its mean over the rows, each at the midpoint of its
interval, equals the mean prediction: it is drawn on the scale of the
predictions, next to partial dependence. For an additive :math:`f` both
agree up to a constant; where they differ, :math:`f` is not additive near the
data or partial dependence extrapolates. ALE need an order of the values, so
categorical columns have none. They cost two predictions of the sampled rows
per column.

Conditional means
-----------------

Every sampled row joins the grid value nearest its own value (its category);
the mean prediction and the mean target of each group estimate
:math:`E[f(X) \mid X_j \approx v]` and :math:`E[Y \mid X_j \approx v]`
(conditional expectations). They mix the effect of column :math:`j` with
those of correlated columns, which is what the data show; their gap is the
model's bias near :math:`v`. Targets of classifiers are one-hot class codes,
so their means are class frequencies, comparable with probabilities. Rows
with the column missing form their own group, as do their predictions with
the column set to missing.

Importance
----------

:meth:`~bamboo_forest.inspection.PartialDependence.importance` scores a
numerical feature by the standard deviation of its partial dependence over
the grid, and a categorical one by its range divided by 4 (Greenwell,
Boehmke & McCarthy 2018, *A simple and effective model-based variable
importance measure*). Like partial dependence it ignores interactions.

Cost, memory and determinism
----------------------------

A column costs one prediction of the sampled rows per grid value, one with
the column missing, and two for ALE. These predictions are independent: they
run in parallel, each on one thread, so a sample smaller than the core's
prediction chunk still uses every core, and the results do not depend on
``n_jobs``.

The full ICE curves (:math:`n \times G \times k` values per column) never
outlive their column: columns are computed a few at a time, as many as fit in
64 MB of predictions, and each column's curves are reduced at once to what
the result keeps, computed on all :math:`n` rows: partial dependence, the
quantiles of the curves at 5, 10, 25, 50, 75, 90 and 95% at every grid value
(plain and shifted to start at zero), their spread, the same for the
predictions with the column missing, and the curves of ``n_ice`` rows drawn
from the seed (the same rows for every column). With the column's value in
every row, kept for its histogram, a result holds about
:math:`8 \, p \, (k \, G \, (n_{ice} + 18) + n)` bytes for :math:`p` columns:
the rows add 8 bytes per row and column, not :math:`8 \, k \, G`. With 200
columns, 10 classes, 30 grid values and 2000 rows, 61 MB instead of 1 GB for
every curve. Summarizing as
the curves are computed is the approach of decision-forest libraries that
draw only partial dependence; keeping quantiles and a sample of curves keeps
what ICE adds (the spread that reveals interactions) at a fixed cost.
