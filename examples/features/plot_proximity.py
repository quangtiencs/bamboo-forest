"""Random forest proximities
=========================

A map of the wine data from forest proximities: in bag against out of bag.
"""

import numpy as np
from sklearn.datasets import load_wine

import bamboo_forest
from _gallery import AQUA, BLUE, MUTED, ORANGE, bare, panels, save


def mds(similarity: np.ndarray) -> np.ndarray:
    """Classical multidimensional scaling of `1 - similarity` to two dimensions."""
    d2 = (1.0 - similarity) ** 2
    n = len(d2)
    center = np.eye(n) - 1.0 / n
    b = -0.5 * center @ d2 @ center
    vals, vecs = np.linalg.eigh(b)
    top = np.argsort(vals)[::-1][:2]
    return vecs[:, top] * np.sqrt(np.maximum(vals[top], 0))


X, y = load_wine(return_X_y=True)
forest = bamboo_forest.RandomForestClassifier(n_estimators=500, oob_score=True).fit(X, y)
maps = {
    "In-bag proximities": forest.proximity(X),
    "Out-of-bag proximities": forest.proximity(X, oob=True),
}
fig, axes = panels(2, width=4.0)
for ax, (name, prox) in zip(axes, maps.items(), strict=True):
    emb = mds(prox)
    for label, color in enumerate((BLUE, ORANGE, AQUA)):
        ax.scatter(
            *emb[y == label].T,
            s=18,
            c=color,
            edgecolors="white",
            linewidths=0.6,
            label=f"cultivar {label + 1}",
        )
    ax.set_title(name)
    bare(ax)
    ax.set_aspect("auto")
axes[0].legend(fontsize=8, loc="best")
fig.suptitle(
    f"Classical MDS of 1 - proximity, 178 wines (out-of-bag accuracy "
    f"{forest.oob_score_:.3f}); out-of-bag proximities do not overfit the labels",
    color=MUTED,
    fontsize=9,
)
save(fig, "proximity")
