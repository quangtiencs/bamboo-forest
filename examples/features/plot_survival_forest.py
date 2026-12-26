"""Survival curves from censored durations
========================================

Durations whose hazard rises and falls with ``x0`` (a sine) and doubles when
``x1 > 0.5``; 40% of them are cut short by the end of follow-up (right-censored).
``SurvivalForest`` splits on the log-rank statistic and estimates every curve
from the training rows that share its leaves: the curves of three individuals
next to the truth (left), and the survival probability at ``t = 1`` along ``x0``
(right). Counting the end of follow-up of the censored rows as an event makes
survival look worse than it is.
"""

import numpy as np

import bamboo_forest
from _gallery import AQUA, BLUE, DATA, MUTED, ORANGE, panels, save

rng = np.random.default_rng(0)
n = 4000
X = rng.uniform(size=(n, 4))


def hazard(X: np.ndarray) -> np.ndarray:
    """Return the true (constant in time) hazard of every row."""
    return 0.5 * np.exp(np.sin(2 * np.pi * X[:, 0])) * np.where(X[:, 1] > 0.5, 2.0, 1.0)


event_time = rng.exponential(1 / hazard(X))
follow_up = rng.exponential(2.0, n)
y = np.minimum(event_time, follow_up)
censored = event_time > follow_up

forest = bamboo_forest.SurvivalForest(random_state=0).fit(X, y, censored)
naive = bamboo_forest.SurvivalForest(random_state=0).fit(X, y)  # censoring ignored

fig, axes = panels(2, width=4.6)
ax = axes[0]
times = np.linspace(0, 4, 200)
people = np.array([[0.25, 0.2, 0.5, 0.5], [0.75, 0.8, 0.5, 0.5], [0.75, 0.2, 0.5, 0.5]])
curves = forest.predict_survival(people, times)
for person, curve, color in zip(people, curves, (BLUE, ORANGE, AQUA), strict=True):
    label = f"x0 = {person[0]:.2f}, x1 = {person[1]:.1f}"
    ax.step(times, curve, where="post", color=color, label=label)
    truth = np.exp(-hazard(person[None, :])[0] * times)
    ax.plot(times, truth, color=color, linestyle="--", linewidth=1.2)
ax.plot([], [], color=MUTED, linestyle="--", linewidth=1.2, label="truth")
ax.set_xlabel("time")
ax.set_ylabel("survival probability")
ax.set_ylim(0, 1.02)
ax.set_title("Survival curves of three individuals")
ax.legend(fontsize=8, loc="upper right")

ax = axes[1]
grid = np.linspace(0, 1, 200)
G = np.full((200, 4), 0.5)
G[:, 0] = grid
G[:, 1] = 0.2
ax.plot(grid, np.exp(-hazard(G)), color=AQUA, linestyle="--", linewidth=1.5, label="truth")
ax.plot(grid, forest.predict_survival(G, [1.0])[:, 0], color=BLUE, label="survival forest")
ax.plot(
    grid,
    naive.predict_survival(G, [1.0])[:, 0],
    color=ORANGE,
    label="censored rows counted as events",
)
ax.set_xlabel("x0 (x1 = 0.2)")
ax.set_ylabel("P(T > 1)")
ax.set_ylim(0, 1)
ax.set_title("Survival at t = 1 along x0")
ax.legend(fontsize=8, loc="lower left")
ax.spines["left"].set_color(DATA)
fig.suptitle(
    f"{n} rows, {censored.mean():.0%} right-censored by an exponential follow-up",
    color=MUTED,
    fontsize=9,
)
save(fig, "survival_forest")
