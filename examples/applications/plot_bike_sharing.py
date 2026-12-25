"""Hourly bike rentals: Poisson boosting for counts
================================================

Two years of hourly rentals of the Washington D.C. bike-sharing system
(17 379 hours). The target is a count: never negative, and noisier when it is
large. A booster fitted with the squared error treats a miss of 50 bikes the
same at 3 a.m. and at rush hour, and may predict negative rentals; the Poisson
loss models the log of the expected count, so predictions stay positive and
errors scale with the count.
"""

# %%
# Data
# ----
# Calendar, hour and weather features. The last three months are held out, so
# the models are judged on hours they have not seen, as a forecast would be.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

import bamboo_forest

bikes = fetch_openml("Bike_Sharing_Demand", version=2, as_frame=True)
X, y = bikes.data, bikes.target.to_numpy(float)
test = (X["year"] == 1) & (X["month"] >= 10)
X_train, X_test, y_train, y_test = X[~test], X[test], y[~test], y[test]
print(f"{len(y_train)} training hours, {len(y_test)} held-out hours")

# %%
# Squared error against Poisson
# -----------------------------
# Same booster, two losses. The mean Poisson deviance is the natural score for
# counts (lower is better); it needs positive predictions, so negative ones are
# clipped to 0.1 for the squared-error model.
models = {
    "squared error": bamboo_forest.BoostRegressor(n_estimators=1000),
    "Poisson": bamboo_forest.BoostRegressor(n_estimators=1000, loss="poisson"),
}
predictions = {}
for name, model in models.items():
    pred = model.fit(X_train, y_train).predict(X_test)
    predictions[name] = pred
    print(
        f"{name:>13}: deviance {mean_poisson_deviance(y_test, np.clip(pred, 0.1, None)):6.2f}, "
        f"MAE {mean_absolute_error(y_test, pred):5.1f}, "
        f"negative predictions {np.mean(pred < 0):.1%}"
    )

# %%
# The average day of the held-out months, on working days and on weekends: the
# morning and evening peaks of commuters, and the single afternoon hump of
# weekends. On the right, the spread of the Poisson model's errors against its
# prediction: errors grow with the count, which a constant-variance loss
# ignores.
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
workday = X_test["workingday"].astype(bool).to_numpy()
hours = X_test["hour"].to_numpy()
for ax, mask, title in [(axes[0], workday, "Working days"), (axes[1], ~workday, "Weekends")]:
    ax.plot(
        range(24),
        [y_test[mask & (hours == h)].mean() for h in range(24)],
        "k-",
        lw=3,
        alpha=0.3,
        label="observed",
    )
    for (name, pred), color in zip(predictions.items(), ["#f47230", "#257de0"], strict=True):
        ax.plot(
            range(24),
            [pred[mask & (hours == h)].mean() for h in range(24)],
            color=color,
            label=name,
        )
    ax.set(title=title, xlabel="hour", xticks=range(0, 24, 3))
axes[0].set_ylabel("rentals per hour")
axes[0].legend(frameon=False)
# Right panel: the errors of the Poisson model grow with the predicted count.
pred = predictions["Poisson"]
bins = np.quantile(pred, np.linspace(0, 1, 11))
which = np.clip(np.digitize(pred, bins) - 1, 0, 9)
centres = [pred[which == b].mean() for b in range(10)]
spread = [np.std(y_test[which == b] - pred[which == b]) for b in range(10)]
axes[2].plot(centres, spread, "o-", color="#257de0", label="observed spread")
axes[2].plot(centres, np.sqrt(centres), "--", color="#999999", label="Poisson: √mean")
axes[2].set(
    title="Residual spread (Poisson model)", xlabel="predicted rentals", ylabel="std. of errors"
)
axes[2].legend(frameon=False)
plt.show()

# %%
# The spread grows with the count, roughly like its square root as Poisson
# noise does, but it is 2 to 4.5 times as large: hourly rentals are
# *overdispersed* (weather and events the features do not see). The Poisson
# loss still fits the mean; a distribution for the whole count, such as the
# negative binomial of ``ProbabilisticRegressor``, would also model that extra
# spread.
