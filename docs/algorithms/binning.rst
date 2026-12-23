Discretisation (binning)
========================

Trees are grown on small integer *bins* instead of raw values: split search costs
``O(bins)`` per feature and node instead of ``O(rows)``, and the binned matrix
(``uint8`` when a feature has at most 256 bins) is cache friendly.

Layout of a feature's bins:

* numerical: ``len(edges) + 1`` value bins, bin ``b`` holding
  ``edges[b-1] < x <= edges[b]``;
* categorical: one bin per category seen in training; when there are more than
  ``max_categorical_bins`` the rarest share one "other" bin;
* the **last bin always holds missing values** (``NaN``, negative or unseen
  category codes).

A split "bin ≤ t" is stored as the raw threshold ``x <= edges[t]``, so prediction
needs no binner and binned / raw predictions agree exactly.

Quantile binning (default)
--------------------------

Follows scikit-learn's ``HistGradientBoosting``: with at most ``max_bins``
distinct values the edges are the midpoints between consecutive values (splits
are then exact, as in a non-histogram tree); otherwise they are the inner
quantiles of up to ``binning_subsample`` (200 000) rows.

Greedy log-sum binning
----------------------

CatBoost's ``GreedyLogSum``: starting from one bin, repeatedly split the bin whose
best split increases :math:`\sum_b \log w_b` most (:math:`w_b` = rows in bin
:math:`b`), never separating equal values. It produces balanced bins for skewed
features. Select it with ``binning="greedy_logsum"``.

Uniform and k-means binning
---------------------------

``binning="uniform"`` splits ``[min, max]`` into ``max_bins`` intervals of equal
width; ``binning="kmeans"`` runs one-dimensional k-means (Lloyd iterations from
centres at the quantiles, ``O(k log m)`` per iteration on the sorted distinct
values) and puts the edges halfway between consecutive centres, so dense regions
get narrow bins and large gaps stay boundaries. Both move every edge to the
midpoint between the two distinct values around it and merge empty intervals, as
scikit-learn's ``KBinsDiscretizer`` strategies of the same names would after
dropping empty bins. Uniform bins suit bounded features; on heavy-tailed ones most
rows fall in the first bins.

Exact splits
------------

``binning="exact"`` gives every distinct value of a numerical feature its own bin
(all rows are read, ``binning_subsample`` and ``max_bins`` are ignored), up to
65 534 values; above that it falls back to 65 534 quantile bins. Splits are then
those of a non-histogram tree. Split search costs ``O(distinct values)`` per
feature and node, so it is meant for small data.

Per-feature budgets
-------------------

``max_bins`` may be a mapping ``{feature: bins}`` in Python (core parameter
``feature_max_bins``, one value per core feature, ``0`` = ``max_bins``): a coarse
grid for a noisy feature, a fine one for a feature whose exact thresholds matter.

Point masses (zero-inflated features)
-------------------------------------

Counts, amounts and readings at rest are often *zero-inflated*: one value holds
most rows. Quantile edges then collapse on it and are de-duplicated, so with 70 %
zeros about 70 % of the bin budget is lost, the non-zero values get the remaining
~30 %, and zero shares a bin with its smallest neighbours. The same happens to any
heavily repeated value (a default, a cap, a sentinel).

With ``point_masses=True`` (the default), every value holding at least one bin's
share of the rows (``count × max_bins ≥ n``) is an *atom*: it gets a bin of its
own (edges on both sides), and the binning method places the other
``max_bins − 2 × atoms`` bins on the remaining values only. When there are more
atoms than half the budget, the heaviest win. Trees can then split ``x ≤ 0``
against ``x > 0`` and ``x < 0`` against ``x ≥ 0``, and the continuous part keeps
its full resolution. A feature without atoms is binned exactly as before, and the
setting applies to every method except ``"exact"`` (which needs none).

On 40 000 rows of eight features with 75 % zeros (signed log-normal otherwise),
boosting with ``max_bins=32`` reaches a validation RMSE of 0.327 with atoms
against 0.395 without (quantile binning), and 0.308 against 0.314 with the default
254 bins; k-means binning goes from 0.735 to 0.319, since its quantile start
otherwise collapses on zero.

Adding a binner
---------------

Binners live in ``crates/bamboo-core/src/binning/``; a new method only has to
return sorted, strictly increasing edges from the non-missing values of a column.
