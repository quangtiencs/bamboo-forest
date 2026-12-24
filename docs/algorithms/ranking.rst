Learning to rank
================

:class:`~bamboo_forest.BoostRanker` is Newton boosting (:doc:`boosting`) with a
loss defined over the rows of a *query group*: a search query and its
documents, a user and the items shown to them. Only the order of the scores
within a group matters, so every loss is unchanged when all the scores of a
group shift together; the initial score is 0 and ``predict`` returns raw
scores (identity link).

Groups
------

Every row carries a group id (``group``: any ids, rows of a group in any
order, or the name of a column). A missing id (NaN, ``None``, null) is an
error: it names no group, and the rows without one are not ranked against each
other. The core groups rows by id once; a group's
rows are ordered by their number (their position, or the row numbers of a
distributed fit) and the group draws its random numbers (YetiRank's noise,
XE-NDCG's gains, sampled pairs) from a generator seeded by its smallest row
number and the iteration. Gradients are therefore the same whatever the number
of threads, the order of the groups, or the worker that holds them.

Sample weights are per group: the rows of a group carry its weight, which
multiplies the group's gradients and hessians and weights its metric.

Losses
------

Let :math:`s_i` be the score and :math:`y_i` the label of row :math:`i` of a
group, :math:`\sigma` = ``rank_sigma`` and
:math:`\rho_{ij} = 1 / (1 + e^{\sigma (s_i - s_j)})` the pairwise logistic
probability that a pair with :math:`y_i > y_j` is misordered. Pairwise losses
add, for each chosen pair with weight :math:`w_{ij}`,

.. math::

   g_i \mathrel{-}= \sigma w_{ij} \rho_{ij}, \quad g_j \mathrel{+}= \sigma w_{ij} \rho_{ij},
   \qquad h_i, h_j \mathrel{+}= \sigma^2 w_{ij} \rho_{ij} (1 - \rho_{ij}).

.. list-table::
   :header-rows: 1
   :widths: 18 50 32

   * - ``loss``
     - Pairs and weights
     - Reference (and implementations matched)
   * - ``pairwise``
     - every pair with different labels, :math:`w_{ij} = 1`
     - RankNet (Burges et al., ICML 2005); XGBoost ``rank:pairwise``, CatBoost
       ``PairLogit``
   * - ``lambdarank``
     - every pair with different labels, :math:`w_{ij} = |\Delta
       \mathrm{NDCG}_{ij}|` (``rank_metric="ndcg"``) or :math:`|\Delta
       \mathrm{AP}_{ij}|` (``"map"``, relevant: label > 0), the change of the
       metric when :math:`i` and :math:`j` swap places in the current ranking
     - LambdaMART (Burges, *From RankNet to LambdaRank to LambdaMART*, 2010);
       XGBoost ``rank:ndcg`` / ``rank:map``, LightGBM ``lambdarank``
   * - ``yetirank``
     - neighbours in ``rank_permutations`` rankings of :math:`s + \varepsilon`
       with logistic noise :math:`\varepsilon = \log(u / (1 - u))`; classic
       weights :math:`(y_i - y_j)\, b^{p}` with :math:`b` = ``rank_decay`` and
       :math:`p` the position of the pair; with ``rank_metric="ndcg"`` or
       ``"map"`` the weight is the change of the metric in the perturbed
       ranking, over pairs at most ``rank_neighbors`` apart (YetiLoss); weights
       are averaged over the permutations
     - YetiRank (Gulin et al., 2011), YetiLoss (Lyzhin et al., *Which tricks
       are important for learning to rank?*, ICML 2023); CatBoost ``YetiRank``
   * - ``xendcg``
     - not pairwise: cross-entropy between :math:`\mathrm{softmax}(s)` and
       :math:`\phi_i \propto 2^{y_i} - \gamma_i`, :math:`\gamma_i \sim U(0, 1)`
       drawn every iteration, with the third-order approximation of its gradient
       and the diagonal hessian :math:`\rho_i (1 - \rho_i)`
     - XE-NDCG (Bruch et al., *An alternative cross entropy loss for
       learning-to-rank*, WWW 2019); LightGBM ``rank_xendcg``
   * - ``query_rmse``
     - not pairwise: :math:`\tfrac12 \sum_i (s_i - y_i - \overline{s - y})^2`,
       the squared error after removing the group's mean residual
     - CatBoost ``QueryRMSE``
   * - ``query_softmax``
     - not pairwise: :math:`-\sum_i y_i \log \mathrm{softmax}(\sigma s)_i`
       (labels :math:`\ge 0` act as target weights)
     - CatBoost ``QuerySoftMax``

LambdaMART details follow the two reference implementations:

* gains are :math:`2^{y} - 1` (``rank_exp_gain=True``, labels :math:`\le 31`)
  or :math:`y`, discounts :math:`1 / \log_2(2 + p)`; :math:`|\Delta
  \mathrm{NDCG}|` is divided by the group's maximum DCG at ``rank_top_k``;
* ``rank_top_k`` keeps the pairs with at least one row in the first
  ``rank_top_k`` positions of the current ranking (LightGBM's
  ``lambdarank_truncation_level``, XGBoost's ``topk`` pair method);
  ``rank_pairs_per_sample`` instead draws that many partners with a different
  label for every row (XGBoost's ``mean`` pair method);
* ``rank_score_normalize`` divides each pair's weight by :math:`0.01 + |s_i -
  s_j|`, and ``rank_normalize`` multiplies the group's gradients and hessians
  by :math:`\log_2(1 + \Lambda) / \Lambda`, :math:`\Lambda` the sum of its pair
  gradients, so that groups with many pairs do not dominate (both on by
  default, as in both libraries);
* :math:`|\Delta \mathrm{AP}|` is computed in :math:`O(1)` per pair from
  prefix sums: when a relevant row moves from position :math:`a` down to
  :math:`b`, :math:`R \cdot \Delta \mathrm{AP} = n_b / b - n_a / a -
  \sum_{a < p < b,\ \mathrm{rel}} 1/p` (:math:`n_p` relevant rows in the first
  :math:`p`), and symmetrically when it moves up.

Rows whose group has a single row, or whose labels are all equal, get zero
gradients and hessians: they do not move the leaves (with ``l2_reg > 0``).

Metrics
-------

``eval_metric`` and :func:`~bamboo_forest.ranking_score` rank the rows of each
group by decreasing score, ties counted against the more relevant row (a
constant model is not rewarded), and average over the groups (group weights):

=====================  =========================================================
Name                   Value on a group
=====================  =========================================================
``ndcg[@k]``           DCG / ideal DCG with gains :math:`2^y - 1`; 1 when no row
                       has a gain (any order is ideal)
``ndcg_linear[@k]``    the same with gains :math:`y`
``map[@k]``            average precision (relevant: label > 0) over
                       :math:`\min(R, k)`; 1 without relevant rows
``mrr[@k]``            1 / position of the first relevant row (0 when none)
``err[@k]``            expected reciprocal rank (Chapelle et al., CIKM 2009),
                       grades :math:`(2^y - 1) / 2^{y_{\max}}`
``precision@k``        relevant rows among the first :math:`\min(k, m)`
``recall@k``           relevant rows among the first :math:`k` over all relevant
                       rows (groups without relevant rows are left out)
``query_auc``          fraction of the pairs with different labels in order
                       (ties count ½; groups with one label are left out)
=====================  =========================================================

The default metric is NDCG over the whole group (MAP with
``rank_metric="map"``).

Distributed fits
----------------

A ranking loss needs every row of a group at once, but nothing more: once each
group lives on a single worker, gradients are local and the histograms are
reduced exactly as for regression, so a distributed ranker grows the model a
single machine grows (row sampling keys on row numbers, YetiRank's noise on
each group's smallest row number). Workers exchange their group ids before training and refuse a
group found on two workers. The front ends place groups:

* Spark partitions the rows by group (``group_col``: integer ids kept, others
  hashed with ``xxhash64``);
* Dask and Ray find the partitions (blocks) that share a group and give each
  set of linked partitions to one worker (Dask: the worker holding most of
  their rows; Ray: consecutive sets balanced by rows). Keep the rows of a group
  together (or sorted by group) so that the work stays spread.

Benchmark
---------

MSLR-WEB10K (Qin & Liu, 2013; 136 features, relevance 0 to 4), every library
with its default ranker and parameters (no tuning, no early stopping), mean of
three seeds on an Apple M2 with 8 cores; test NDCG computed by
:func:`~bamboo_forest.ranking_score` for all
(`benchmarks/ranking.py <https://github.com/quangtiencs/bamboo-forest/blob/main/benchmarks/ranking.py>`_):

=============================  ========  ========  =========  ========
Fold 1 (723 412 rows,          NDCG@1    NDCG@5    NDCG@10    fit (s)
6 000 training queries)
=============================  ========  ========  =========  ========
Bamboo Forest, YetiRank        0.4830    0.4848    0.5040     59
Bamboo Forest, LambdaMART      0.4818    0.4867    0.5042     109
CatBoost, YetiRank             0.4782    0.4821    0.5021     343
LightGBM, LambdaMART           0.4901    0.4849    0.5031     6
XGBoost, LambdaMART            0.4899    0.4855    0.5043     9
=============================  ========  ========  =========  ========

NDCG@10 is level across libraries (within 0.002); CatBoost's YetiRank, the
same loss, takes 6 times longer. LightGBM and XGBoost grow 100 trees by
default (500 here): they fit 6 to 18 times faster and lead at NDCG@1. On the 10 000-row sample of MSLR-WEB10K (87 queries), YetiRank
leads at NDCG@10: 0.430, against 0.426 (CatBoost), 0.408 (XGBoost) and 0.400
(LightGBM).

Not implemented yet
-------------------

* Unbiased LambdaMART (Hu et al., WWW 2019; XGBoost ``lambdarank_unbiased``,
  LightGBM's ``position`` input): position-bias estimation from click logs.
* StochasticRank (Ustimenko & Prokhorenkova, ICML 2020) and
  ``YetiRankPairwise`` / ``PairLogitPairwise`` (CatBoost's variants that solve
  each leaf's values from the pairwise hessian matrix).
* LambdaLoss metric-driven bounds (Wang et al., CIKM 2018) and the LambdaMART
  ERR / MRR weights of CatBoost's ``LambdaMart``.
* Sampling whole groups (CatBoost's ``sampling_unit="Group"``).
