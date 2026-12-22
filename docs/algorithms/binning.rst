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

Adding a binner
---------------

Binners live in ``crates/bamboo-core/src/binning/``; a new method only has to
return sorted, strictly increasing edges from the non-missing values of a column.
