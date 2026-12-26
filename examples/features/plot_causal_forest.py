"""Heterogeneous treatment effects
================================

A treatment helps some people more than others: its effect grows with ``x0``
through a smooth step. The treatment is not randomized (people with a high
``x2`` are treated more often, and ``x2`` also raises the outcome), so comparing
treated and untreated rows overstates the effect. ``CausalForest`` centres the
outcome and the treatment on out-of-bag estimates of their conditional means,
then follows how the effect varies with the features: the effect along ``x0``
with 95% confidence intervals (left), and doubly robust average effects next to
the naive difference in means (right).
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, ORANGE, panels, save

rng = np.random.default_rng(0)
n, p = 4000, 6
X = rng.uniform(size=(n, p))


def effect(X: np.ndarray) -> np.ndarray:
    """Return the true treatment effect: a smooth step in x0."""
    return 1.0 + 2.0 / (1.0 + np.exp(-12.0 * (X[:, 0] - 0.5)))


propensity = 0.2 + 0.6 * X[:, 2]
treatment = (rng.uniform(size=n) < propensity).astype(float)
y = 3.0 * X[:, 2] + treatment * effect(X) + rng.normal(size=n)

forest = bamboo_forest.CausalForest(random_state=0).fit(X, y, treatment)

grid = np.linspace(0, 1, 200)
G = np.full((200, p), 0.5)
G[:, 0] = grid
low, high = forest.predict_interval(G, confidence=0.95).T

fig, axes = panels(2, width=4.6)
ax = axes[0]
ax.fill_between(grid, low, high, color=BLUE, alpha=0.2, linewidth=0, label="95% interval")
ax.plot(grid, forest.predict(G), color=BLUE, label="causal forest")
ax.plot(grid, effect(G), color=AQUA, linestyle="--", linewidth=1.5, label="true effect")
ax.set_xlabel("x0 (other features at 0.5)")
ax.set_ylabel("treatment effect")
ax.set_title("Effect along x0")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
naive = y[treatment == 1].mean() - y[treatment == 0].mean()
truth = {"all": effect(X).mean()}
labels, values, errors, colors = [], [], [], []
for target in ("all", "treated", "control", "overlap"):
    estimate, std_error = forest.average_treatment_effect(target)
    labels.append(target)
    values.append(estimate)
    errors.append(1.96 * std_error)
    colors.append(BLUE)
labels.append("difference\nin means")
values.append(naive)
errors.append(0.0)
colors.append(ORANGE)
pos = np.arange(len(labels))
ax.axvline(truth["all"], color=AQUA, linestyle="--", linewidth=1.5, label="true average effect")
for i, (value, error, color) in enumerate(zip(values, errors, colors, strict=True)):
    ax.errorbar(value, i, xerr=error, fmt="o", color=color, ecolor=color, capsize=4, ms=7)
ax.set_yticks(pos, labels)
ax.set_xlabel("average effect (95% interval)")
ax.set_ylim(len(labels) - 0.5, -0.5)
ax.set_title("Average effects")
ax.legend(fontsize=8, loc="upper right")
ax.spines["left"].set_color(DATA)
fig.suptitle(
    f"{n} rows, treatment more likely when x2 (which also raises y) is high",
    color=MUTED,
    fontsize=9,
)
save(fig, "causal_forest")
