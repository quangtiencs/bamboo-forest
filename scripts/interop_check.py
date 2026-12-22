"""Save a model from Python and score it from Node.js; predictions must match.

Run through ``make test-interop``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import bamboo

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


def main() -> int:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.1, size=200)
    reg = bamboo.BoostRegressor(n_estimators=50).fit(X, y)
    expected = reg.predict(X)
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.bamboo"
        x_path = Path(tmp) / "x.json"
        script = ROOT / "js" / ".interop.mjs"
        reg.save(model_path)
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
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    print(f"interop OK: {len(got)} predictions match between Python and JavaScript")
    return 0


if __name__ == "__main__":
    sys.exit(main())
