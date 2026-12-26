"""Save a model from Python and score it from Node.js; predictions must match.

Run through ``make test-interop``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import bamboo_forest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
import { loadBambooForest } from "./src/index.ts";
const [modelPath, xPath, view] = process.argv.slice(2);
const bb = await loadBambooForest();
const model = bb.load(readFileSync(modelPath));
const x = JSON.parse(readFileSync(xPath, "utf8"));
console.log(JSON.stringify(Array.from(model.predict(x, view).values)));
"""


def _cases() -> list[tuple[str, object, object, np.ndarray, str]]:
    """(name, fitted estimator, JS input, expected values, core view)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.1, size=200)
    reg = bamboo_forest.BoostRegressor(n_estimators=50).fit(X, y)
    # Oblique splits: the bin edges they read travel inside the model file.
    oblique = bamboo_forest.RandomForestRegressor(n_estimators=10, oblique=True).fit(X, y)
    rel = np.clip(np.round(X[:, 0] + 1), 0, 3)
    ranker = bamboo_forest.BoostRanker(n_estimators=30).fit(X, rel, np.arange(200) // 10)
    # Geographic features: the geometries travel inside the model file.
    G = np.column_stack([rng.random(300), 10 + rng.random(300), 106 + rng.random(300)])
    label = (G[:, 1] - 10 > G[:, 2] - 106).astype(int)
    geo = bamboo_forest.BoostClassifier(
        n_estimators=30,
        geo_features=[(1, 2)],
        geo_processing={
            "layers": [
                {
                    "name": "district",
                    "calcer": "region",
                    "ids": ["upper", "lower"],
                    "geometries": [
                        "POLYGON ((106 10, 107 11, 106 11, 106 10))",
                        {"type": "Polygon", "coordinates": [[[106, 10], [107, 10], [107, 11], [106, 10]]]},
                    ],
                },
                {"name": "river", "calcer": "distance", "geometries": ["LINESTRING (106 10, 107 11)"]},
                {
                    "name": "bank",
                    "calcer": ["nearest", "distance"],
                    "max_distance": 30_000,
                    "ids": ["west", "east"],
                    "geometries": ["LINESTRING (106 10, 106 11)", "LINESTRING (107 10, 107 11)"],
                },
            ]
        },
    ).fit(G, label)
    # Text features: the vocabulary travels inside the model file, JavaScript
    # passes the raw texts.
    words = ["Cheap pills", "team meeting", "cheap watches!", "meeting notes", None, "Hà Nội"]
    msg = np.array([words[i % 6] for i in range(120)], dtype=object)
    num = rng.normal(size=120)
    target = np.array([("cheap" in (m or "").lower()) + 0.1 * v for m, v in zip(msg, num, strict=True)])
    text = bamboo_forest.RandomForestRegressor(
        n_estimators=10, text_features=["msg"], text_processing={"min_count": 1}
    ).fit({"num": num, "msg": msg}, target)
    payload = {"x": num[:, None].tolist(), "texts": [msg.tolist()]}
    # Spectral embeddings carry their source model inside the file.
    spectral = bamboo_forest.ForestSpectralEmbedding(
        bamboo_forest.BoostRegressor(n_estimators=20), n_components=3
    ).fit(X, y)
    # Adversarial random forests: the density of every row.
    arf = bamboo_forest.AdversarialRandomForest(n_estimators=10).fit(X)
    # Causal forests (treatment effects) and survival forests (restricted mean
    # survival times).
    treatment = (rng.uniform(size=len(y)) < 0.5).astype(float)
    causal = bamboo_forest.CausalForest(n_estimators=20).fit(X, y, treatment)
    durations = np.exp(X[:, 0])
    survival = bamboo_forest.SurvivalForest(n_estimators=10).fit(
        X, durations, censored=X[:, 2] > 1
    )
    return [
        ("boost regressor", reg, X.tolist(), reg.predict(X), "predict"),
        ("boost ranker", ranker, X.tolist(), ranker.predict(X), "predict"),
        ("oblique random forest", oblique, X.tolist(), oblique.predict(X), "predict"),
        ("geographic boost classifier", geo, G.tolist(), geo.predict_proba(G)[:, 1], "predict"),
        ("text random forest", text, payload, text.predict({"num": num, "msg": msg}), "predict"),
        ("spectral embedding", spectral, X.tolist(), spectral.transform(X).ravel(), "transform"),
        ("adversarial random forest", arf, X.tolist(), arf.score_samples(X), "log_density"),
        ("causal forest", causal, X.tolist(), _finite(causal.predict(X)), "predict"),
        ("survival forest", survival, X.tolist(), survival.predict(X), "predict"),
    ]


def _finite(values: np.ndarray) -> np.ndarray:
    """``values``, checked to hold no NaN (which would compare equal)."""
    assert np.all(np.isfinite(values))
    return values


def main() -> int:
    for name, est, X, expected, view in _cases():
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.bamboo_forest"
            x_path = Path(tmp) / "x.json"
            script = ROOT / "js" / ".interop.mjs"
            est.save(model_path)  # type: ignore[attr-defined]
            x_path.write_text(json.dumps(X))
            script.write_text(NODE_SCRIPT)
            try:
                out = subprocess.run(
                    ["node", str(script), str(model_path), str(x_path), view],
                    cwd=ROOT / "js",
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            finally:
                script.unlink()
        got = np.asarray(json.loads(out))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12, err_msg=name)
        print(f"interop OK ({name}): {len(got)} values match between Python and JavaScript")
    return 0


if __name__ == "__main__":
    sys.exit(main())
