"""Shipping a model: native files, ONNX and JavaScript
===================================================

A model trained in a notebook often serves predictions elsewhere: in a Python
service, in an ONNX runtime next to models from other libraries, or in
Node.js and the browser. A Bamboo Forest model has one native format, read by
Python and by the WebAssembly build of the same Rust core, and forests and
boosters export to ONNX trees that reproduce their predictions.
"""

# %%
# A booster for house prices
# --------------------------
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime
from sklearn.datasets import fetch_california_housing

import bamboo_forest

X, y = fetch_california_housing(return_X_y=True)
model = bamboo_forest.BoostRegressor(n_estimators=300).fit(X, y)
expected = model.predict(X)

# %%
# The native format
# -----------------
# ``save`` writes a versioned, checksummed binary file; ``bamboo_forest.load``
# restores the estimator, its parameters and its feature names. Pickle uses the
# same bytes.
folder = Path(tempfile.mkdtemp())
model.save(folder / "houses.bamboo_forest")
loaded = bamboo_forest.load(folder / "houses.bamboo_forest")
print(f"file size: {(folder / 'houses.bamboo_forest').stat().st_size / 1024:.0f} KiB")
print(f"identical predictions after loading: {np.array_equal(loaded.predict(X), expected)}")

# %%
# ONNX
# ----
# ``save_onnx`` writes an ``ai.onnx.ml.TreeEnsemble`` graph (opset 5) with a
# ``double`` input: the same trees and thresholds, so any ONNX runtime gives the
# same predictions up to the rounding of the sum over trees.
model.save_onnx(folder / "houses.onnx")
session = onnxruntime.InferenceSession(str(folder / "houses.onnx"))
onnx_pred = session.run(["prediction"], {"X": X})[0].ravel()
print(f"largest difference with ONNX Runtime: {np.max(np.abs(onnx_pred - expected)):.1e}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
axes[0].scatter(expected, onnx_pred, s=2, alpha=0.3, color="#257de0")
axes[0].plot([0, 5.5], [0, 5.5], color="#999999", lw=0.8)
axes[0].set(
    xlabel="Bamboo Forest prediction",
    ylabel="ONNX Runtime prediction",
    title="Same predictions, two runtimes",
)
axes[1].hist(onnx_pred - expected, bins=50, color="#257de0")
axes[1].set(
    xlabel="ONNX Runtime minus Bamboo Forest", ylabel="rows", title="Differences: rounding only"
)
plt.show()

# %%
# JavaScript
# ----------
# The ``js/`` package of the repository loads the same file in Node.js or a
# browser, with no other dependency (this code is not run here):
#
# .. code-block:: js
#
#    import { readFileSync } from "node:fs";
#    import { loadBambooForest } from "bamboo_forest";
#
#    const bb = await loadBambooForest();
#    const model = bb.load(readFileSync("houses.bamboo_forest"));
#    const prices = model.predict(rows, "predict").values;  // rows: number[][]
#
# The repository's tests save models from Python and check that Node.js gives
# the same predictions to the last bit.
