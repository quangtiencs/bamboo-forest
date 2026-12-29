Distributed fits
================

Random forests, boosting and rankers can be fitted on rows split across workers (Spark
executors, or any framework that can start processes and exchange addresses).
The design is in ADR-25; this page lists what is reduced and what is not
available. :doc:`../user_guide/distributed` shows how to run it (Spark, or any
framework through :mod:`bamboo_forest.distributed`).

One learner, exact sums
-----------------------

Every worker runs the same tree learner on its shard of the rows. Whenever a
decision depends on the rows, the statistics behind it are summed across
workers first (an *allreduce*), so every worker takes the same decision:

==============================  ==================================================
Decision                        Reduced statistics
==============================  ==================================================
node totals, leaf values        :math:`G_k, H_k` and the row count of the node
best split                      the gradient histograms of the node (of the
                                smaller child; its sibling is the parent minus it)
features drawn at a node        the bin range of each drawn feature (a feature
                                that is constant in the node is replaced)
oblivious levels                the child counts and histograms of every segment
                                of the level, in one message
initial score                   weighted sums, or an exact weighted quantile
refitted leaves (quantile and   an exact weighted quantile per leaf: a bisection
absolute-error losses)          on the bit patterns of the values, one reduction
                                of every leaf's cumulative weight per step
MVS sampling                    :math:`\sum |g|, \sum h` and the scores of
                                about :math:`2^{14}` rows, chosen from their
                                numbers, that set the threshold
split-score noise               :math:`\sum g^2, \sum h` and the row count
out-of-bag score                hits and counts, or the sums behind :math:`R^2`
==============================  ==================================================

Nothing is averaged across workers and nothing is approximated: the model is
the one a single machine grows from all the rows, up to the order of floating
point sums. That order can only matter when two splits have exactly the same
gain (tiny nodes, mirrored categorical splits): a different but equally good
split is then chosen.

Every worker ends with the same model. Each reduction is a ring allreduce
(reduce-scatter then allgather): every worker sends and receives about twice
the message size whatever the number of workers, and the reduction order is
fixed by the number of workers, so the workers agree bit for bit.

Row sampling
------------

A standalone fit draws its rows from one generator, in row order. In a
distributed fit every row has a number, and draws from its number and the seed
alone (a counter-based generator), so the sample does not depend on which
worker holds the row, nor on the number of workers:

* forests with ``bootstrap=True`` give each row a Poisson(``max_samples``)
  weight, the limit of the multinomial draw of a standalone bootstrap (Oza &
  Russell, *Online bagging and boosting*, 2001); without bootstrap a row is
  kept with probability ``max_samples``;
* boosting keeps a row with probability ``subsample`` (or its MVS
  probability).

The front ends number rows by their position in the input: the offset of the
Dask partition or Ray block plus the position in it, Spark's
``monotonically_increasing_id`` taken before the rows are redistributed. Each
worker keeps its numbers as runs of consecutive values (16 bytes a run), and
the MVS threshold is solved on rows chosen from their numbers as well. Without
numbers (:func:`bamboo_forest.distributed.fit_worker` called without them),
rows are numbered by worker in rank order, so the sample then depends on how
the rows are split.

Models with row sampling therefore match standalone models statistically
(same out-of-bag scores up to noise), not bit for bit; without sampling they
match up to rounding. The same seed and the same input give the same model on
1, 2 or 100 workers.

Bins
----

Bins are learned once, on the driver, from a sample of the rows (the front
ends' ``sample_rows``, 200 000 by default): a standalone fit learns them from at
most 200 000 of its rows, and a larger sample is subsampled the same way. Workers then bin their rows chunk by
chunk as they arrive and keep only the bins (one byte per value, two above 256
bins), so the raw rows are never held in full.

Rankers
-------

A ranking loss reads every row of a query group, and nothing else: with each
group on one worker, gradients stay local and the reductions above are
unchanged, so a distributed ranker is exact too. Workers gather their group
ids once and all stop with the same error if a group is on two of them; the
front ends place groups (:doc:`ranking`).

Not available
-------------

These parameters depend on a permutation or a draw over all rows, or keep
every row; a distributed fit rejects them by name before any work rather than
approximating them:

* ``boosting_type="ordered"`` (supporting models follow a permutation of all
  rows) and ordered target statistics for categorical features
  (``cat_encoding="target"``, or ``"auto"`` with more than 16 categories: pass
  ``cat_encoding="native"``);
* honest leaves (``honest=True``) and quantile regression forests
  (``store_leaf_targets``). A classifier left at ``honest=None``, whose
  leaves are honest on one machine, grows adaptive leaves instead;
* ``binning="exact"`` (every distinct value of every row);
* text and geographic features (feature pipelines);
* ``validation_fraction`` (a held-out split of all rows: pass an eval set).
  For the same reason, boosters left at ``n_estimators="auto"`` stop early on
  the eval set, or grow 500 trees without one, instead of holding rows out;
* categories given as labels (strings): a vocabulary learned from a sample
  could miss some, so categorical features are integer codes, whose
  cardinality is taken over every row.

Forests fitted on distributed rows do not store their bags, so out-of-bag
proximities are not available for them (in-bag proximities are).

Cost and memory
---------------

A tree costs one reduction of a histogram per split (the smaller child), and
one per level for oblivious trees; a histogram holds
:math:`\sum_f \text{bins}_f \times (2K+1)` numbers. Deep forests (``max_depth``
unlimited, ``min_samples_leaf=1``) send one histogram per node down to the
smallest ones: limit ``max_depth`` or raise ``min_samples_leaf`` for large data.
Forests grow up to one tree per thread at once, each on its own lane; trees
are assigned to lanes by their number, so every worker uses the number of
lanes the most constrained worker (fewest threads, tightest memory) allows.

A worker holds its binned rows, targets and weights, gradients, and per
concurrent tree its row indices and the histograms of the open nodes. A
``memory_limit`` per worker lowers the number of concurrent trees to fit, and
fails before training, on every worker, when even one tree does not fit.
Without a limit (the default) every thread grows a tree.
