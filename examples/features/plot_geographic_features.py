"""Geographic features
===================

Districts and a river, learned from raw coordinates or as layers.
"""

import itertools

import numpy as np
from matplotlib.path import Path

import bamboo_forest
from _gallery import AQUA, MUTED, SEQUENTIAL, TEXT, bare, grid2d, panels, save

# A 10 km x 10 km town in planar coordinates (km): three districts and a river.
DISTRICTS = {
    "west": [(0, 0), (4, 0), (3, 5), (4.5, 10), (0, 10)],
    "south": [(4, 0), (10, 0), (10, 4.5), (6, 5.5), (3, 5)],
    "north": [(3, 5), (6, 5.5), (10, 4.5), (10, 10), (4.5, 10)],
}
BASE = {"west": 3.0, "south": 5.0, "north": 8.0}
RIVER = np.array([(0, 8), (2.5, 6.5), (5, 7.5), (7, 3.5), (10, 2.5)], dtype=float)


def wkt_polygon(ring: list[tuple[float, float]]) -> str:
    """WKT of a polygon given as (x, y) vertices."""
    pts = [*ring, ring[0]]
    return "POLYGON ((" + ", ".join(f"{x} {y}" for x, y in pts) + "))"


def river_distance(p: np.ndarray) -> np.ndarray:
    """Distance (km) from each point to the river polyline."""
    best = np.full(len(p), np.inf)
    for a, b in itertools.pairwise(RIVER):
        t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1))
    return best


def price(p: np.ndarray) -> np.ndarray:
    """Return the true price: a district level plus a premium near the river."""
    level = np.zeros(len(p))
    for name, ring in DISTRICTS.items():
        level[Path(ring).contains_points(p)] = BASE[name]
    return level + 4.0 * np.exp(-river_distance(p) / 0.6)


rng = np.random.default_rng(0)
pts = rng.uniform(0, 10, (1000, 2))
y = price(pts) + rng.normal(0, 0.5, len(pts))
X = {"x": pts[:, 0], "y": pts[:, 1]}

layers = {
    "crs": "planar",
    "layers": [
        {
            "name": "district",
            "calcer": "region",
            "ids": list(DISTRICTS),
            "geometries": [wkt_polygon(r) for r in DISTRICTS.values()],
        },
        {
            "name": "river",
            "calcer": "distance",
            "geometries": ["LINESTRING (" + ", ".join(f"{x} {y}" for x, y in RIVER) + ")"],
        },
    ],
}
plain = bamboo_forest.BoostRegressor(n_estimators=500).fit(X, y)
geo = bamboo_forest.BoostRegressor(
    n_estimators=500, geo_features=[("y", "x")], geo_processing=layers
).fit(X, y)

gx, gy, grid = grid2d((0, 0), (10, 10), 160)
G = {"x": grid[:, 0], "y": grid[:, 1]}
truth = price(grid)
maps = {
    "True price": truth,
    "Coordinates only": plain.predict(G),
    "With district and river layers": geo.predict(G),
}
fig, axes = panels(3)
for ax, (name, values) in zip(axes, maps.items(), strict=True):
    ax.contourf(
        gx,
        gy,
        values.reshape(gx.shape),
        levels=np.linspace(2, 12.5, 15),
        cmap=SEQUENTIAL,
        extend="both",
    )
    for ring in DISTRICTS.values():
        ax.plot(*np.array([*ring, ring[0]]).T, color=TEXT, linewidth=0.8)
    ax.plot(*RIVER.T, color=AQUA, linewidth=1.5)
    rmse = np.sqrt(np.mean((values - truth) ** 2))
    ax.set_title(name if name == "True price" else f"{name}\nerror {rmse:.2f}")
    bare(ax)
fig.suptitle(
    "1 000 noisy sales; error = RMSE against the true price map. The layers are "
    "stored in the model, so serving takes raw coordinates.",
    color=MUTED,
    fontsize=9,
)
save(fig, "geographic_features")
