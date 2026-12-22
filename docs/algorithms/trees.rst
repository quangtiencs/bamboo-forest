Trees
=====

One learner for every supervised model
--------------------------------------

All supervised trees are grown by a single histogram learner from per-row
gradients :math:`g_{ik}` and hessians :math:`h_{ik}` with :math:`K` outputs. A
node's statistics are :math:`G_k = \sum g_{ik}`, :math:`H_k = \sum h_{ik}` and the
gain of a split into children :math:`L, R` is

.. math::

   \text{gain} = S(L) + S(R) - S(P), \qquad
   S(A) = \sum_k \frac{T_{\lambda_1}(G_k)^2}{H_k + \lambda_2}

with the L1 soft-threshold :math:`T_{\lambda_1}`. Leaf values are the Newton step
:math:`-T_{\lambda_1}(G_k)/(H_k+\lambda_2)`.

* **Regression forests** use :math:`g = -y, h = 1, \lambda = 0`: the gain is the
  variance reduction times the node size and leaves hold means.
* **Classification forests** use one-hot targets: the summed variance reduction
  over the one-hot outputs *equals the Gini impurity decrease*
  (:math:`\sum_k p_k(1-p_k) = 1 - \sum_k p_k^2`) and leaves hold class frequencies,
  exactly what scikit-learn averages in ``predict_proba``.
* **Boosting** uses the gradients of a loss (one multi-output tree per iteration
  for softmax).
* **Probabilistic regression** uses natural gradients of a distribution.

Orthogonal configuration
------------------------

Growth policy (``growth``)
   ``depthwise`` expands all nodes of a level (scikit-learn, XGBoost);
   ``leafwise`` always expands the leaf with the largest gain, bounded by
   ``max_leaf_nodes`` (LightGBM); ``oblivious`` uses one split per level for all
   nodes (CatBoost symmetric trees: fast inference, strong regularisation).
   Without a leaf limit, depth-wise and leaf-wise build the same tree.

Splitter (``splitter``)
   ``best`` scans all bins; ``random`` evaluates one random threshold per
   candidate feature (Extremely Randomized Trees).

Leaf values (``honest``)
   *Shared / adaptive*: the rows that chose the structure estimate the leaves.
   *Honest / held-out* (Wager & Athey 2018): a fraction ``honest_fraction`` of the
   rows is held out of structure learning and only estimates the leaf values,
   which removes the adaptivity bias (useful for calibrated estimates and
   inference).

Feature sampling (``max_features``)
   Per node for depth-wise / leaf-wise trees, per level for oblivious trees.

Efficiency
----------

* Rows of a node are a contiguous segment of one index buffer, partitioned in
  place.
* When all features are candidates, only the smaller child's histogram is built;
  the larger one is the parent's minus the smaller (*subtraction trick*).
* Oblivious levels accumulate each segment's piecewise-constant gain into a
  difference array over thresholds, so a level costs one gain evaluation per
  non-empty (segment, bin) pair.
* Forest trees are built in parallel; for single big trees histogram construction
  is parallel over features. Results never depend on the number of threads.

Missing values and categories
-----------------------------

Missing values have their own bin; for each candidate threshold both directions
are evaluated and the best is stored as the split's ``default_left``. If no
missing value reached the node, missing values follow the larger child.

Categorical splits send a *set* of categories left. With at most
``max_cat_onehot`` categories in the node, one-vs-rest splits are tried;
otherwise categories are sorted by the smoothed gradient ratio
:math:`G/(H + \text{cat\_smooth})` and the best prefix is chosen (the optimal
binary partition for one output, Fisher 1958; LightGBM's approach).
