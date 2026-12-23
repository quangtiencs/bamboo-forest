"""Save a model from Python and score it from Node.js; predictions must match.

Run through ``make test-interop``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import bamboo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
import { loadBamboo } from "./src/index.ts";
const [modelPath, xPath] = process.argv.slice(2);
const bb = await loadBamboo();
const model = bb.load(readFileSync(modelPath));
const x = JSON.parse(readFileSync(xPath, "utf8"));
console.log(JSON.stringify(Array.from(model.predict(x, "predict").values)));
"""


def _cases() -> list[tuple[str, object, np.ndarray, np.ndarray]]:
    """(name, fitted estimator, X, expected core ``predict`` view)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.1, size=200)
    reg = bamboo.BoostRegressor(n_estimators=50).fit(X, y)
    # Geographic features: the geometries travel inside the model file.
    G = np.column_stack([rng.random(300), 10 + rng.random(300), 106 + rng.random(300)])
    label = (G[:, 1] - 10 > G[:, 2] - 106).astype(int)
    geo = bamboo.BoostClassifier(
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
            ]
        },
    ).fit(G, label)
    return [
        ("boost regressor", reg, X, reg.predict(X)),
        ("geographic boost classifier", geo, G, geo.predict_proba(G)[:, 1]),
    ]


def main() -> int:
    for name, est, X, expected in _cases():
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.bamboo"
            x_path = Path(tmp) / "x.json"
            script = ROOT / "js" / ".interop.mjs"
            est.save(model_path)  # type: ignore[attr-defined]
            x_path.write_text(json.dumps(X.tolist()))
            script.write_text(NODE_SCRIPT)
            try:
                out = subprocess.run(
                    ["node", str(script), str(model_path), str(x_path)],
                    cwd=ROOT / "js",
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            finally:
                script.unlink()
        got = np.asarray(json.loads(out))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12, err_msg=name)
        print(f"interop OK ({name}): {len(got)} predictions match between Python and JavaScript")
    return 0


if __name__ == "__main__":
    sys.exit(main())
