"""Training history and early stopping
====================================

A booster records its loss on the training and validation rows after each
iteration, with every eval metric. Here early stopping watches two metrics and
stops once neither has improved for 30 rounds (``early_stopping_rule="all"``);
the model keeps the trees up to the first metric's best iteration.
"""

import numpy as np

import bamboo_forest
from _gallery import panels, save
from bamboo_forest import plotting

rng = np.random.default_rng(1)
X = rng.uniform(0, 1, size=(3000, 6))
logit = 3 * (X[:, 0] - 0.5) + 2 * X[:, 1] * X[:, 2] - 1 + rng.normal(0, 1.2, 3000)
y = (logit > 0).astype(int)
model = bamboo_forest.BoostClassifier(
    n_estimators=2000,
    learning_rate=0.2,
    max_depth=8,
    early_stopping_rounds=30,
    eval_metric=["log_loss", "auc"],
    early_stopping_rule="all",
).fit(X[:2000], y[:2000], eval_set=(X[2000:], y[2000:]))

fig, axes = panels(2, width=4.8, height=3.5)
plotting.plot_training_history(model, ax=list(axes))
save(fig, "early_stopping")
