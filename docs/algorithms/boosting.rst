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

Early stopping
--------------

With ``eval_set`` (or ``validation_fraction``) and ``early_stopping_rounds``,
training stops when the validation metric has not improved by ``tolerance`` for
that many rounds; the model is truncated to the best iteration
(``best_iteration_``). The full metric history is in ``evals_result_``.
Metrics: rmse, mae, r2, huber, pinball, Poisson / gamma / Tweedie deviance,
log loss, multiclass log loss, accuracy, AUC.
