"""Credit risk that only grows with the loan: monotone constraints
===============================================================

A credit score must be explainable: a client asking for a longer or larger
loan should never look *safer* for it, all else equal. On 1 000 German loans
(the credit-g data, 30% bad), an unconstrained booster learns wiggles from
noise. ``monotone_constraints`` forces the predicted risk to be non-decreasing
in the loan's duration and amount, at little or no cost in accuracy.
"""

# %%
# Data
# ----
# Thirteen categorical and seven numerical features; the target is 1 for a bad
# loan.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

import bamboo_forest

credit = fetch_openml("credit-g", version=1, as_frame=True)
X = credit.data
y = (credit.target == "bad").to_numpy().astype(int)
print(f"{len(y)} loans, {y.mean():.0%} bad")

# %%
# Two boosters
# ------------
# The constraint maps feature names to +1 (non-decreasing), -1 (non-increasing)
# or 0; unlisted features stay free.
constraints = {"duration": 1, "credit_amount": 1}
models = {
    "unconstrained": bamboo_forest.BoostClassifier(n_estimators=300),
    "monotone": bamboo_forest.BoostClassifier(n_estimators=300, monotone_constraints=constraints),
}

# %%
# Ten-fold cross-validated AUC, repeated three times. The constraint costs
# about 0.01 AUC, less than the spread between folds: a small price for a
# score whose behaviour can be stated in advance.
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=0)
for name, model in models.items():
    auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    print(f"{name:>13}: AUC {auc.mean():.3f} ± {auc.std():.3f}")

# %%
# Partial dependence
# ------------------
# For each value of a feature, set every client's feature to that value and
# average the predicted risk. The unconstrained model's curves go up and down;
# the constrained ones never go down.
fitted = {name: model.fit(X, y) for name, model in models.items()}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, feature, unit in zip(axes, constraints, ["months", "DM"], strict=True):
    grid = np.unique(np.quantile(X[feature], np.linspace(0.02, 0.98, 40)).round())
    for (name, model), color in zip(fitted.items(), ["#9c9c9c", "#257de0"], strict=True):
        risk = []
        for value in grid:
            Xv = X.copy()
            Xv[feature] = value
            risk.append(model.predict_proba(Xv)[:, 1].mean())
        ax.plot(grid, risk, color=color, label=name, drawstyle="steps-post")
    ax.set(xlabel=f"{feature.replace('_', ' ')} ({unit})", title=f"Risk against {feature}")
axes[0].set_ylabel("average predicted P(bad)")
axes[0].legend(frameon=False)
plt.show()
