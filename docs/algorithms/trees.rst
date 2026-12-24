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
   ``depthwise`` expands all nodes of a level;
   ``leafwise`` always expands the leaf with the largest gain, bounded by
   ``max_leaf_nodes``; ``oblivious`` uses one split per level for all
   nodes (CatBoost symmetric trees: fast inference, strong regularisation).
   Without a leaf limit, depth-wise and leaf-wise build the same tree.
   A level's split applies to every node, so oblivious trees accept it only if
   every non-empty leaf it creates keeps ``min_samples_leaf`` rows and
   ``min_child_weight`` hessian; empty leaves are allowed (a split need not
   separate every node). Large limits therefore make oblivious trees shallower.

Splitter (``splitter``)
   ``best`` scans all bins; ``random`` evaluates one random threshold per
   candidate feature, as Extremely Randomized Trees (Geurts et al. 2006) do.
   The threshold is drawn in bin space, uniformly among the bin boundaries
   between the node's smallest and largest value: with quantile bins this is
   close to a uniform draw of the node's quantiles, not of its value range.
   Oblivious levels draw one of the boundaries next to a non-empty bin, and
   categorical features one candidate set.

Leaf values (``honest``)
   *Shared / adaptive*: the rows that chose the structure estimate the leaves.
   *Honest / held-out* (Wager & Athey 2018): a fraction ``honest_fraction`` of the
   rows is held out of structure learning and only estimates the leaf values,
   which removes the adaptivity bias (useful for calibrated estimates and
   inference).

Feature sampling (``max_features``)
   Per node for depth-wise / leaf-wise trees, per level for oblivious trees.
   In a node, features constant over its rows do not count: they are skipped and
   others drawn until ``max_features`` varying ones are searched (or none is
   left), as in Breiman's forests. Otherwise sparse or one-hot columns stop trees
   early: on covertype (100 000 rows, 44 binary columns of 54) a default random
   forest's accuracy went from 0.835 to 0.915 with this rule. Where those early
   stops acted as regularisation, fully grown trees rank slightly worse (adult AUC
   0.915 to 0.908, as scikit-learn's forest); ``min_samples_leaf=5`` more than
   restores it (adult 0.916, amazon 0.825 to 0.828).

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
binary partition for one output, Fisher 1958).

Monotone constraints
--------------------

``monotone_constraints`` forces single-output models (regression, binary
boosting, one-parameter distributions such as Poisson) to be non-decreasing
(``1``) or non-increasing (``-1``) in chosen numerical features, all other
features fixed. The guarantee is structural (XGBoost's method):

* every node carries a range :math:`[l, u]` for its value; leaf values and the
  values used to score candidate splits are clamped to it, and the gain is
  computed at the clamped values
  (:math:`-(2(Gw + \lambda_1|w|) + (H + \lambda_2) w^2)`);
* a split on a constrained feature whose clamped children are in the wrong
  order is rejected; otherwise its children get the ranges :math:`[l, m]` and
  :math:`[m, u]` (swapped for ``-1``) with :math:`m` the mean of the two
  children values. Every leaf left of the split is then at most :math:`m` and
  every leaf right of it at least :math:`m`, whatever happens below;
* oblivious trees split every node of a level at once, so a node where the
  order would be violated is not rejected. It contributes no gain and both
  children start from the parent's value, and the ranges still guarantee
  monotonicity;
* honest (held-out) leaf values are clamped to the same ranges.

Sums of monotone trees are monotone, so boosters and forests are too; tests
check the predictions on grids for every growth policy.

Quantile regression forests
---------------------------

``store_leaf_targets=True`` keeps, for every tree, the training targets of each
leaf. Then
:math:`\hat F(y \mid x) = \sum_i w_i(x) \, 1\{y_i \le y\}` with
:math:`w_i(x) = \frac1T \sum_t w_i \, 1\{i \in L_t(x)\} / W_t(x)`, where
:math:`L_t(x)` is the leaf of :math:`x` in tree :math:`t` and :math:`W_t(x)` its
total sample weight. ``predict_quantiles`` inverts :math:`\hat F`
(Meinshausen, *Quantile Regression Forests*, JMLR 2006).

Leaves are populated with each tree's **out-of-bag** rows when bootstrapping,
and with every row otherwise. In-bag targets are the rows the splits were
chosen on, so their spread within a leaf is too small. On a skewed,
heteroscedastic problem (6 000 rows, 100 trees), nominal 50 / 80 / 90%
intervals covered:

=====================  =====================  =====================
``min_samples_leaf``   in-bag targets         out-of-bag targets
=====================  =====================  =====================
1                      35 / 60 / 70%          39 / 64 / 75%
10                     44 / 76 / 86%          47 / 77 / 89%
30                     47 / 78 / 89%          49 / 79 / 90%
=====================  =====================  =====================

The mean pinball loss is also lower with out-of-bag targets. Leaves of a few
samples cannot describe a distribution, so use ``min_samples_leaf`` of 10 or
more for intervals. The stored targets add one value per (out-of-bag row, tree)
to the model (format version 5).

Interaction constraints
-----------------------

``interaction_constraints`` lists groups of features that may interact. A
root-to-leaf path may only split on features of a single group:

* each node keeps the set of groups that contain every feature used on its path
  (all groups at the root); the candidate features are the union of those
  groups, and ``max_features`` is drawn among them;
* splitting on feature :math:`f` keeps only the groups that contain :math:`f`;
* a feature listed in no group forms a group of its own, so it is only combined
  with itself;
* oblivious trees apply the same rule level by level, since all nodes of a
  level share their path features;
* boosters' target-statistics columns inherit the groups of their categorical
  feature.

Each tree is then a sum of functions of single groups, and so is the ensemble.
``[["a"], ["b"], ["c"]]`` gives an additive model (a GAM, inspectable one
feature at a time). ``[["age", "income"], ["region"]]`` lets age and income
interact but keeps region additive. When the true interaction structure is
known, the constraint usually also helps accuracy.

SHAP values
-----------

``shap_values`` computes exact Shapley values of
:math:`v(S) = \mathbb{E}[f(x) \mid x_S]` per tree with path-dependent TreeSHAP
(Lundberg, Erion & Lee 2018, Algorithm 2), in :math:`O(L D^2)` per tree and row
for :math:`L` leaves and depth :math:`D`. The conditional expectation follows the
training covers: at a split on a feature outside :math:`S` both children are
averaged, weighted by their number of training samples. Ensembles add (boosting)
or average (forests) the per-tree values, so contributions plus the expected
value reproduce the raw output to rounding.

* Oblivious trees are expanded into full binary trees; their empty leaves have
  zero cover and branches that no coalition reaches are skipped.
* Missing values follow the split's learned default direction, exactly like
  prediction.
* Booster target-statistics columns are attributed to their source categorical
  feature (Shapley values are additive over the features of a tree).
* The core test compares every attribution with a brute-force enumeration of
  all coalitions.

``shap_interaction_values`` gives the SHAP interaction values of Lundberg et
al. (Sec. 4.2). For every feature :math:`j` a tree splits on, TreeSHAP is run
twice. In the first run :math:`j` is always present: only the row's branch is
followed at :math:`j`'s splits. In the second it is always absent: the
branches are cover-weighted. Then
:math:`\Phi_{ij} = (\phi_i^{j\,\mathrm{on}} - \phi_i^{j\,\mathrm{off}})/2`
for :math:`i \ne j`, which is half the Shapley interaction index, so the
matrix is symmetric. The diagonal holds the main effects
:math:`\phi_i - \sum_{j \ne i} \Phi_{ij}`, and each row sums to the SHAP
value. A tree costs :math:`2|F_t| + 1` TreeSHAP passes, with :math:`F_t` its
split features. Target-statistics columns are conditioned together with their
source feature. The core test compares the values with an enumeration of the
Shapley interaction index.

Interventional SHAP
~~~~~~~~~~~~~~~~~~~

``shap_values(X, background=Z)`` explains :math:`v(S) = \frac{1}{|Z|}
\sum_{z \in Z} f(x_S, z_{\bar S})`: absent features take the values of a
reference row instead of being integrated out along the training covers
(Lundberg et al. 2020, *From local explanations to global understanding with
explainable AI for trees*). This "interventional" game follows the model, not
the correlations of the training data: a feature the model does not use gets
exactly zero, and an additive model gets its centred shape functions
:math:`g_i(x_i) - \bar g_i`. For one reference row :math:`z` the game is
:math:`2^{|F|}` hybrid evaluations, but a tree only needs one walk:

* at a split where :math:`x` and :math:`z` go the same way, both paths agree
  whatever :math:`S` is;
* where they differ on column :math:`c`, the walk follows :math:`x` (requires
  :math:`c \in S`) and :math:`z` (requires :math:`c \notin S`); a column
  already fixed on one side only continues on that side;
* a leaf reached with the set :math:`A` of columns on the :math:`x` side and
  :math:`B` on the :math:`z` side is the game's value exactly when
  :math:`A \subseteq S` and :math:`S \cap B = \emptyset`, so its value adds
  :math:`\frac{(|A|-1)!\,|B|!}{(|A|+|B|)!} v` to each :math:`\phi_i, i \in A`
  and subtracts :math:`\frac{|A|!\,(|B|-1)!}{(|A|+|B|)!} v` from each
  :math:`\phi_j, j \in B`.

The values for one :math:`(x, z)` pair sum to :math:`f(x) - f(z)`; averaged over
:math:`Z`, the expected value column is the mean raw output on the background.
The cost is one walk per tree, row and background row, so 100–1000 background
rows are typical. Target-statistics columns are players together with their
source feature. The core test compares every pair with a brute-force
enumeration of the hybrid rows.

