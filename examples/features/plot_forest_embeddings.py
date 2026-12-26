"""Forest embeddings for a linear classifier
=========================================

A linear classifier (scikit-learn's ``SGDClassifier`` with the modified Huber
loss) cannot separate moons, rings or spirals in the raw coordinates. Fed the
features of a forest fitted *without labels*, it can: the one-hot leaves of
``RandomTreesEmbedding``, or the 30 diffusion components of
``ForestSpectralEmbedding`` built on totally random trees (axis-aligned, or
oblique with ``oblique=True``: smoother, diagonal boundaries) or on an
``AdversarialRandomForest``. Colors show the predicted class, darker where the
classifier is more confident; accuracies are on 5 000 test points.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

import bamboo_forest
from _gallery import AQUA, BLUE, MUTED, ORANGE, bare, grid2d, save, style

COLORS = np.array([to_rgb(c) for c in (BLUE, ORANGE, AQUA)])
POINTS = 0.7 * COLORS  # darker than the regions, to stand out on them
MARKERS = ("o", "^", "s")


def moons(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw two interleaved half circles."""
    t = rng.uniform(0, np.pi, n)
    y = rng.integers(0, 2, n)
    x0 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    x1 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    return np.column_stack([x0, x1]) + rng.normal(0, 0.2, (n, 2)), y


def rings(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw a disc inside a ring."""
    y = rng.integers(0, 2, n)
    radius = np.where(y == 0, 1.0, 2.0)
    angle = rng.uniform(0, 2 * np.pi, n)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return X + rng.normal(0, 0.25, (n, 2)), y


def spirals(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw three interleaved spiral arms, one turn each."""
    y = rng.integers(0, 3, n)
    t = rng.uniform(0.25, 1, n)
    angle = 2 * np.pi * t + y * 2 * np.pi / 3
    X = 2 * np.column_stack([t * np.cos(angle), t * np.sin(angle)])
    return X + rng.normal(0, 0.08, (n, 2)), y


def features() -> dict[str, Any]:
    """Unsupervised feature maps, by panel title (None: the raw coordinates)."""
    return {
        "Raw coordinates": None,
        "RandomTreesEmbedding\n(one-hot leaves)": bamboo_forest.RandomTreesEmbedding(),
        "ForestSpectralEmbedding\n(random trees)": bamboo_forest.ForestSpectralEmbedding(
            n_components=30
        ),
        "ForestSpectralEmbedding\n(oblique random trees)": bamboo_forest.ForestSpectralEmbedding(
            bamboo_forest.RandomTreesEmbedding(oblique=True), n_components=30
        ),
        "ForestSpectralEmbedding\n(AdversarialRandomForest)": (
            bamboo_forest.ForestSpectralEmbedding(
                bamboo_forest.AdversarialRandomForest(), n_components=30
            )
        ),
    }


def fit_predict(embedding: Any, X: np.ndarray, y: np.ndarray, *others: np.ndarray) -> list[Any]:
    """Fit the embedding on X alone, a linear classifier on its features and y.

    Returns the classifier's probabilities on each array of `others`.
    """
    if embedding is None:
        transform = StandardScaler().fit(X).transform
    elif isinstance(embedding, bamboo_forest.RandomTreesEmbedding):
        transform = embedding.fit(X).transform
    else:  # dense components with very different scales: standardize them
        scaler = StandardScaler().fit(embedding.fit_transform(X))

        def transform(Z: np.ndarray) -> np.ndarray:
            return scaler.transform(embedding.transform(Z))

    clf = SGDClassifier(loss="modified_huber", alpha=1e-3, max_iter=2000, random_state=0)
    clf.fit(transform(X), y)
    return [clf.predict_proba(transform(Z)) for Z in others]


def shade(proba: np.ndarray) -> np.ndarray:
    """RGB of the predicted class, paler where the classifier hesitates."""
    k = proba.shape[1]
    confidence = (proba.max(axis=1) - 1 / k) / (1 - 1 / k)
    weight = (0.1 + 0.3 * confidence)[:, None]
    return 1 - weight * (1 - COLORS[proba.argmax(axis=1)])


rng = np.random.default_rng(0)
datasets = {"Two moons": moons, "Rings": rings, "Three spirals": spirals}
style()
fig, axes = plt.subplots(len(datasets), 5, figsize=(15, 3.1 * len(datasets)), layout="constrained")
for i, (data_name, make) in enumerate(datasets.items()):
    row = axes[i]
    X, y = make(600, rng)
    X_test, y_test = make(5000, rng)
    lo, hi = X.min(axis=0) - 0.4, X.max(axis=0) + 0.4
    gx, gy, grid = grid2d(tuple(lo), tuple(hi), n=160)
    for ax, (title, embedding) in zip(row, features().items(), strict=True):
        grid_proba, test_proba = fit_predict(embedding, X, y, grid, X_test)
        accuracy = np.mean(test_proba.argmax(axis=1) == y_test)
        ax.imshow(
            shade(grid_proba).reshape(*gx.shape, 3),
            origin="lower",
            extent=(lo[0], hi[0], lo[1], hi[1]),
            interpolation="nearest",
        )
        for label in np.unique(y):
            ax.scatter(
                *X[y == label].T,
                s=9,
                c=[POINTS[label]],
                marker=MARKERS[label],
                edgecolors="white",
                linewidths=0.4,
            )
        bare(ax)
        ax.set_title(f"{title}\naccuracy {accuracy:.3f}" if i == 0 else f"accuracy {accuracy:.3f}")
    row[0].set_ylabel(data_name, color=MUTED, fontsize=10)
fig.suptitle(
    "A linear classifier (SGD, modified Huber loss) on forest features fitted without labels",
    color=MUTED,
    fontsize=9,
)
save(fig, "forest_embeddings")
