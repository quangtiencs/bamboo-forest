"""Faults in Space Shuttle sensors: isolation forests
==================================================

The Statlog shuttle data holds nine sensor readings of the Space Shuttle's
radiator. 92.8% of the readings are in the normal state ("Rad Flow"); the rest
come from five rarer states, which we treat as anomalies (the usual anomaly
detection benchmark keeps all states but the frequent "High" one, class 4).

An isolation forest needs no labels: it isolates each point with random cuts,
and anomalies, being few and different, are isolated in fewer cuts. The labels
here only measure how well each variant ranks the anomalies first.
"""

# %%
# Data
# ----
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import bamboo_forest

shuttle = fetch_openml("shuttle", version=1, as_frame=True)
X = shuttle.data.to_numpy(float)
state = shuttle.target.astype(int).to_numpy()
X, state = X[state != 4], state[state != 4]
is_anomaly = (state != 1).astype(int)
print(f"{len(X)} readings, {is_anomaly.mean():.1%} anomalies")

# %%
# Four isolation forests
# ----------------------
# ``standard`` cuts one sensor at a time (Liu et al. 2008); ``extended`` and
# ``generalized`` cut along random hyperplanes; ``sciforest`` picks, among
# several hyperplanes, the one that best separates the node. ``score_samples``
# is higher for normal points, so its negation ranks anomalies first.
scores = {}
for method in ["standard", "extended", "generalized", "sciforest"]:
    forest = bamboo_forest.IsolationForest(method=method).fit(X)
    scores[method] = -forest.score_samples(X)
    print(
        f"{method:>11}: ROC AUC {roc_auc_score(is_anomaly, scores[method]):.3f}, "
        f"average precision {average_precision_score(is_anomaly, scores[method]):.3f}"
    )

# %%
# All four rank almost every anomaly above almost every normal reading (ROC
# AUC above 0.99), but the precision-recall curves, which only look at the top
# of the ranking, separate them: the axis-aligned forest is best here, since
# these faults show as extreme values of single sensors. Oblique cuts pay off
# when anomalies hide in combinations of features, as in the synthetic
# examples of this gallery.
#
# In production one sets the expected share of anomalies, ``contamination``,
# and ``predict`` flags the points above the matching threshold (-1).
forest = bamboo_forest.IsolationForest(contamination=0.07).fit(X)
flagged = forest.predict(X) == -1
precision = is_anomaly[flagged].mean()
recall = flagged[is_anomaly == 1].mean()
print(
    f"contamination=0.07 flags {flagged.mean():.1%}: precision {precision:.3f}, recall {recall:.3f}"
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for (method, score), color in zip(
    scores.items(), ["#257de0", "#f47230", "#00b894", "#9c9c9c"], strict=True
):
    p, r, _ = precision_recall_curve(is_anomaly, score)
    axes[0].plot(r, p, color=color, label=method)
axes[0].set(xlabel="recall", ylabel="precision", title="Precision-recall", ylim=(0, 1.02))
axes[0].legend(frameon=False, loc="lower left")
bins = np.linspace(scores["standard"].min(), scores["standard"].max(), 60)
axes[1].hist(scores["standard"][is_anomaly == 0], bins, color="#9c9c9c", label="normal", log=True)
axes[1].hist(
    scores["standard"][is_anomaly == 1], bins, color="#b8292a", alpha=0.7, label="anomaly", log=True
)
axes[1].axvline(-forest.offset_, color="black", ls="--", label="contamination=0.07")
axes[1].set(xlabel="anomaly score (standard)", ylabel="readings", title="Scores and threshold")
axes[1].legend(frameon=False)
plt.show()
