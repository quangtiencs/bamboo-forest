"""Smoke-test release artifacts in clean environments.

Installs the wheel from ``dist/`` into a fresh virtual environment and the npm
tarball into a fresh directory, then trains and predicts with each. Run by
``make dist``; nothing here touches the development environment.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import tarfile
import tempfile

PY_CHECK = """
import numpy as np, bamboo_forest
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 4)); y = X[:, 0] + 0.1 * rng.normal(size=300)
m = bamboo_forest.BoostRegressor(n_estimators=20).fit(X, y)
assert m.score(X, y) > 0.8, m.score(X, y)
assert bamboo_forest.__file__.find("site-packages") >= 0, bamboo_forest.__file__
print("wheel OK:", bamboo_forest.__file__)
"""

JS_CHECK = """
import { loadBambooForest, RandomForestRegressor } from "bamboo_forest";
const bb = await loadBambooForest();
const X = Array.from({ length: 200 }, (_, i) => [i / 200, (i * 7) % 13]);
const y = X.map(([a]) => 3 * (a ?? 0));
const m = new RandomForestRegressor(bb, { n_trees: 20 }).fit(X, y);
const p = m.predict([[0.5, 1]]);
if (Math.abs((p[0] ?? 0) - 1.5) > 0.2) throw new Error(`bad prediction ${p[0]}`);
console.log("npm OK:", p[0]);
"""


def run(cmd: list[str], **kw: object) -> None:
    subprocess.run(cmd, check=True, **kw)  # noqa: S603


def main(dist: str) -> None:
    wheels = glob.glob(os.path.join(dist, "*.whl"))
    tarballs = glob.glob(os.path.join(dist, "*.tgz"))
    if len(wheels) != 1 or len(tarballs) != 1:
        sys.exit(f"expected one wheel and one npm tarball in {dist}")
    with tempfile.TemporaryDirectory() as tmp:
        venv = os.path.join(tmp, "venv")
        run(["uv", "venv", "-q", "--python", "3.12", venv])
        py = os.path.join(venv, "bin", "python")
        run(["uv", "pip", "install", "-q", "--python", py, wheels[0]])
        run([py, "-I", "-c", PY_CHECK], cwd=tmp)

        app = os.path.join(tmp, "app")
        pkg = os.path.join(app, "node_modules", "bamboo_forest")
        os.makedirs(pkg)
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(os.path.join(tmp, "npm"), filter="data")
        os.rename(os.path.join(tmp, "npm", "package"), pkg)
        script = os.path.join(app, "check.mjs")
        with open(script, "w") as f:
            f.write(JS_CHECK)
        run(["node", script], cwd=app)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dist")
