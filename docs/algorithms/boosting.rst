Boosting
========

Bamboo Boost is Newton boosting: at iteration :math:`t` the gradients and
hessians of the loss at the current raw scores are computed, one tree is grown
with the learner of :doc:`trees`, its leaf values are multiplied by
``learning_rate`` and added to the raw scores.

Losses
------

.. list-table::
   :header-rows: 1

   * - Loss
     - Link
     - Gradient :math:`g`
     - Hessian :math:`h`
   * - squared_error
     - identity
     - :math:`f - y`
     - 1
   * - absolute_error
     - identity
     - :math:`\mathrm{sign}(f - y)`
     - 1
   * - huber (δ)
     - identity
     - residual clipped to :math:`[-δ, δ]`
     - 1
   * - quantile (α)
     - identity
     - :math:`\mathbb{1}[f \ge y] - α`
     - 1
   * - poisson
     - log
     - :math:`e^f - y`
     - :math:`e^f`
   * - gamma
     - log
     - :math:`1 - y e^{-f}`
     - :math:`y e^{-f}`
   * - tweedie (p)
     - log
     - :math:`-y e^{(1-p)f} + e^{(2-p)f}`
     - :math:`-y(1-p) e^{(1-p)f} + (2-p) e^{(2-p)f}`
   * - log_loss (binary)
     - logit
     - :math:`p - y`
     - :math:`p(1-p)`
   * - log_loss (multiclass)
     - softmax
     - :math:`p_k - \mathbb{1}[y = k]`
     - :math:`p_k(1-p_k)`

Gradients are verified against finite differences in the core's tests.

Defaults
--------

CatBoost's: oblivious trees of depth 6, ``l2_reg=3``, 254 bins, 80% row
subsampling, learning rate 0.08 for 500 iterations. ``growth="leafwise"`` with
``max_leaf_nodes=31`` gives a LightGBM-like model.

Categorical features
--------------------

Low-cardinality categorical features use native set splits (see :doc:`trees`).
With many categories, set splits overfit and rare categories share a bin, so by
default (``cat_encoding="auto"``, above 16 categories) a feature is replaced by
**ordered target statistics** as in CatBoost (Prokhorenkova et al., *CatBoost:
unbiased boosting with categorical features*, NeurIPS 2018):

.. math:: \text{ts}_i = \frac{\sum_{j \prec i,\, c_j = c_i} y_j + a\, p}{\#\{j \prec i : c_j = c_i\} + a}

where :math:`\prec` is a random permutation of the training rows, :math:`p` the
target mean and :math:`a` = ``cat_prior_weight``. A row's own target never enters
its feature, which removes the target leakage of plain mean encoding. Multiclass
losses get one statistic per class. At prediction time the statistics of all
training rows are used; unseen categories get the prior. The statistics are stored
in the model (format version 3).

On a synthetic binary task with one categorical feature of 1 000 (10 000)
categories, test AUC rises from 0.730 to 0.826 (0.670 to 0.759) with target
statistics; CatBoost reaches 0.831 (0.764).

Early stopping
--------------

With ``eval_set`` (or ``validation_fraction``) and ``early_stopping_rounds``,
training stops when the validation metric has not improved by ``tolerance`` for
that many rounds; the model is truncated to the best iteration
(``best_iteration_``). The full metric history is in ``evals_result_``.
Metrics: rmse, mae, r2, huber, pinball, Poisson / gamma / Tweedie deviance,
log loss, multiclass log loss, accuracy, AUC.
