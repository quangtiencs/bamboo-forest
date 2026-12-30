<p align="center">
  <img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/logo.png" alt="Bamboo Forest" width="320">
</p>

<p align="center">
  <a href="https://github.com/quangtiencs/bamboo-forest/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/node-22.6%2B-green" alt="Node.js 22.6+">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#design">Design</a> ·
  <a href="#development">Development</a> ·
  <a href="https://github.com/quangtiencs/bamboo-forest/blob/main/CHANGELOG.md">Changelog</a>
</p>

**Bamboo Forest** is a family of tree ensembles for **Python**, **Node.js** and **browsers**,
built on one dependency-free Rust core. **Random forests** and **gradient boosting**
predict values and classes, **probabilistic regression** predicts a full conditional
distribution, and **isolation forests**, **density forests** and **random tree
embeddings** describe data without labels. Every model is deterministic and loads
unchanged in Python and JavaScript; supervised models explain their predictions with
exact SHAP values.

The library provides:

- **Data in place:** numpy, pandas, polars and Arrow tables read without copying;
  numerical, categorical, text and vector features; missing values handled natively.
- **Geographic features, in training and serving:** containing region, nearest
  geometry and distance to reference layers (WKT, WKB, GeoJSON), stored in the model
  file, so predictions take raw coordinates in Python, Node.js and browsers.
- **Sparse oblique trees** (`oblique=True`): splits on sparse combinations of features.
- **Distributed training** on Spark, Ray and Dask: exact histogram sums, no approximation.
- **Configurable trees:** depth-wise, leaf-wise or oblivious growth; best or random
  splits; shared or honest leaves; monotone and interaction constraints.
- **Boosting** with ten losses (squared, absolute, Huber, quantile, Poisson, gamma,
  Tweedie, log loss, cross-entropy, multiclass), ordered target statistics for
  categorical features and their combinations, minimal variance sampling, early
  stopping on several metrics or by a rule of your own, and a training history of
  the loss on both sets.
- **20 predictive distributions**, plus multivariate normal and Student-t for correlated
  outputs, fitted by natural gradients: densities, CDF, quantiles, intervals and CRPS;
  right-, left- and interval-censored targets.
- **Feature importance and explanations** (`bamboo_forest.importance`): mean decrease
  in impurity, permutation importance of input columns or groups of them, exact
  TreeSHAP values and interaction values; feature effects (`bamboo_forest.inspection`:
  ICE, partial dependence, accumulated local effects, with an interactive view for
  notebooks); ready-made charts with optional matplotlib (`bamboo_forest.plotting`); leaf
  indices, proximities.
- **Portable models:** one versioned binary format shared by Python and JavaScript, and
  exact ONNX export of forests, boosters and isolation forests.
- **scikit-learn compatibility** (estimator checks, pipelines, `clone`) without
  depending on it.

## Installation

```bash
pip install bamboo_forest
```

Wheels cover Python 3.10+ on Linux (x86_64, aarch64), macOS (x86_64, arm64) and
Windows (x64); numpy is the only dependency. Extras add the distributed front ends,
`pip install "bamboo_forest[spark]"` (or `[dask]`, `[ray]`), and charts, `[plot]`
(matplotlib). The JavaScript package
`bamboo_forest` (Node.js 22.6+, browsers) is not on npm yet: build it from a clone.

To build everything from a clone (needs Rust, `uv` and Node.js):

```bash
make setup   # .venv, npm packages, wasm target
make dev     # build the Python extension in place
make dist    # wheel, sdist and npm tarball in dist/
```

## Gallery

Each figure comes from a script in [`examples/`](https://github.com/quangtiencs/bamboo-forest/tree/main/examples); click a figure to read
its script. `make gallery` redraws
them all (`python examples/features/plot_<topic>.py` runs one).

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_decision_boundaries.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/decision_boundaries.png" alt="Decision boundaries: random forest, extra trees and boosting"></a><br>
<sub>Decision boundaries: random forest, extra trees and boosting</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_prediction_intervals.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/prediction_intervals.png" alt="Prediction intervals when the noise grows with x"></a><br>
<sub>Prediction intervals when the noise grows with x</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_geographic_features.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/geographic_features.png" alt="Districts and a river as geographic layers"></a><br>
<sub>Districts and a river as geographic layers</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_multivariate_regression.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/multivariate_regression.png" alt="Correlated outputs: predicted covariance"></a><br>
<sub>Correlated outputs: predicted covariance</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_censored_survival.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/censored_survival.png" alt="Right-censored durations: censored likelihood"></a><br>
<sub>Right-censored durations: censored likelihood</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_monotone_constraints.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/monotone_constraints.png" alt="Monotone constraints: demand falls with price"></a><br>
<sub>Monotone constraints: demand falls with price</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_isolation_forest.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/isolation_forest.png" alt="Anomaly scores: standard, extended, generalized"></a><br>
<sub>Anomaly scores: standard, extended, generalized</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_density_forest.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/density_forest.png" alt="Density estimation: one tree against forests"></a><br>
<sub>Density estimation: one tree against forests</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_shap_values.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/shap_values.png" alt="Exact TreeSHAP values on California housing"></a><br>
<sub>Exact TreeSHAP values on California housing</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_interaction_constraints.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/interaction_constraints.png" alt="Interaction constraints: an additive fit fills an unseen region"></a><br>
<sub>Interaction constraints: an additive fit fills an unseen region</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_tree_embedding.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/tree_embedding.png" alt="Random tree embedding: a linear model on leaves"></a><br>
<sub>Random tree embedding: a linear model on leaves</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_proximity.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/proximity.png" alt="Forest proximities: in-bag against out-of-bag"></a><br>
<sub>Forest proximities: in-bag against out-of-bag</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_partial_dependence.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/partial_dependence.png" alt="Feature effects: ICE curves, partial dependence and accumulated local effects"></a><br>
<sub>Feature effects: ICE curves, partial dependence and accumulated local effects</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_early_stopping.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/early_stopping.png" alt="Training history: early stopping on two metrics"></a><br>
<sub>Training history: early stopping on two metrics</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_causal_forest.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/causal_forest.png" alt="Causal forest: heterogeneous treatment effects with confidence intervals"></a><br>
<sub>Causal forest: treatment effects with confidence intervals, and doubly robust averages</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_survival_forest.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/survival_forest.png" alt="Survival forest: survival curves from right-censored durations"></a><br>
<sub>Survival forest: survival curves from right-censored durations</sub>
</td>
</tr>
<tr>
<td colspan="2" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/features/plot_forest_embeddings.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/forest_embeddings.png" alt="A linear classifier on forest embeddings fitted without labels: moons, rings and spirals"></a><br>
<sub>A linear classifier on forest embeddings fitted without labels: random tree leaves, and spectral embeddings of axis-aligned or oblique random trees and of an adversarial random forest</sub>
</td>
</tr>
<tr>
<td colspan="2" align="center" valign="top">
<a href="https://github.com/quangtiencs/bamboo-forest/blob/main/examples/applications/plot_feature_effects.py"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/effects_widget.png" alt="The interactive view of feature effects in a notebook"></a><br>
<sub>The interactive view of feature effects in a notebook: search, pick and compare features</sub>
</td>
</tr>
</table>

## Quick start

A probabilistic regressor predicts a distribution per row. Here the noise of `y` grows
with `x0`:

```python
import numpy as np
import bamboo_forest

rng = np.random.default_rng(0)
X = rng.uniform(0, 4, size=(5000, 2))
y = np.sin(2 * X[:, 0]) + rng.normal(0, 0.1 + 0.3 * X[:, 0])

reg = bamboo_forest.ProbabilisticRegressor("normal").fit(X, y)
X_new = np.array([[0.5, 2.0], [2.0, 2.0], [3.5, 2.0]])
reg.predict_params(X_new)          # loc 0.86, -0.65, 0.57   (true 0.84, -0.76, 0.66)
                                   # scale 0.24, 0.71, 1.05  (true 0.25, 0.70, 1.15)
reg.predict_interval(X_new, 0.9)   # 90% intervals, wider where the noise is larger
reg.shap_values(X_new)             # (rows, features + bias, parameters); x1 gets ~0
reg.save("model.bamboo_forest")
```

The same file predicts in Node.js or a browser:

```ts
import { readFileSync } from "node:fs";
import { loadBambooForest } from "bamboo_forest";

const bb = await loadBambooForest();
const model = bb.load(readFileSync("model.bamboo_forest"));
model.predict([[0.5, 2.0], [2.0, 2.0], [3.5, 2.0]]).values;   // 0.86, -0.65, 0.57
```

## Models

| Model | Python | Features |
|---|---|---|
| Random forest | `RandomForestClassifier`, `RandomForestRegressor` | Bagging with out-of-bag scores, extra trees (`splitter="random"`), sparse oblique splits (`oblique=True`, also for boosting), honest trees, quantile regression forests (`predict_quantiles`, `predict_interval`), proximities in or out of bag |
| Gradient boosting | `BoostClassifier`, `BoostRegressor` | 10 losses (squared, absolute, Huber, quantile, Poisson, gamma, Tweedie, log loss, cross-entropy, multiclass), multi-output regression, oblivious trees by default, ordered target statistics with combinations of categorical features (high-cardinality ones by default, or every subset of 2 to 4), ordered boosting, minimal variance sampling, quantile-refitted leaves, early stopping |
| Learning to rank | `BoostRanker` | YetiRank and YetiLoss, LambdaMART (NDCG or MAP pair weights, top-k or sampled pairs), RankNet, XE-NDCG, query RMSE and softmax; NDCG, MAP, MRR, ERR, precision@k, recall@k and query AUC; distributed with each query group on one worker |
| Probabilistic regression | `ProbabilisticRegressor` | 20 distributions plus multivariate normal and Student-t, natural gradients, right-, left- and interval-censored targets; parameters, CDF, quantiles, intervals, variances, covariances, log-likelihood, CRPS |
| Causal forest | `CausalForest` | Heterogeneous treatment effects of a binary or continuous treatment (generalized random forests): orthogonalized honest trees, confidence intervals from little bags, doubly robust average effects for all, treated, control or overlap-weighted rows. As accurate as EconML's `CausalForestDML` in a quarter to a sixth of its fit time |
| Survival forest | `SurvivalForest` | Survival curves and cumulative hazards from right-censored durations: log-rank splits, honest trees, Kaplan–Meier or Nelson–Aalen curves through forest weights, restricted mean survival times, Harrell's concordance index. Concordance level with scikit-survival's `RandomSurvivalForest`, 9 to 49 times faster |
| Isolation forest | `IsolationForest` | Axis-parallel, extended, SCiForest and generalized cuts; scikit-learn-scale scores, `contamination` threshold |
| Density estimation | `DensityForest` | Densities and log-likelihoods, constant or linear leaves, cross-validated pruning, a broad tail for new points; `n_estimators=1` for a single tree |
| Adversarial random forest | `AdversarialRandomForest` | **Embeddings without labels**: trained against synthetic rows drawn from its own leaves until it can no longer tell them from the data, its leaves follow the shape of the data. Use it as the kernel of `ForestSpectralEmbedding` (digits, 5-nearest neighbours on 10 components: 0.936, against 0.916 with random trees and 0.962 with a supervised forest). Takes mixed tables (categorical columns, missing values); also a density and a synthetic-data generator (`sample`) |
| Random tree embedding | `RandomTreesEmbedding` | One-hot code of the leaves, as a dense array or a sparse CSR matrix |
| Forest spectral embedding | `ForestSpectralEmbedding` | Diffusion map of the kernel of any forest, booster, probabilistic regressor, adversarial random forest or random trees embedding (the encoder of random forest autoencoders); new samples embedded by one prediction |
| Categorical encoders | `OrderedTargetEncoder`, `FrequencyEncoder` | Ordered target statistics without target leakage in `fit_transform`; category frequencies |

Forests, boosters, rankers and probabilistic regressors also give permutation importance,
partial dependence and ICE curves, exact SHAP values and interaction values, leaf indices
(`apply`) and leaf embeddings, and accept interaction constraints, plus monotone
constraints except in the forest classifier. Causal and survival forests give split-gain
importances, partial dependence and ICE curves and leaf indices. Forests, boosters and
isolation forests export to ONNX.

## Benchmarks

Twelve public datasets, every library with its **default parameters** (no tuning; Bamboo
Forest's booster chooses its number of trees on held-out training rows by default, the
others grow a fixed number), mean of three random 75/25 splits on an Apple M2 with 8 cores
([`benchmarks/real_data.py`](https://github.com/quangtiencs/bamboo-forest/blob/main/benchmarks/real_data.py); raw numbers in
[`benchmarks/results/`](https://github.com/quangtiencs/bamboo-forest/blob/main/benchmarks/results/real_data.json)). Higher is better; the
line spans the three splits.

<p align="center"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/benchmark_classification.png" alt="Classification benchmark on six binary datasets and covertype"></p>
<p align="center"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/benchmark_regression.png" alt="Regression benchmark on five datasets"></p>

The booster has the best mean rank in classification (1.9; CatBoost 3.3) and the second
in regression (1.6; CatBoost 1.4): it beats CatBoost on 6 of the 12 datasets, in less
fit time on 8. Choosing its number of trees costs time where a dataset wants thousands:
on covertype it grows 4570 trees in 131 s (CatBoost: 11 s) and reaches 0.913 accuracy
(CatBoost: 0.861). The random forest matches or beats scikit-learn's on 7 of the 12
datasets. In probabilistic regression, Bamboo Forest's normal distribution beats
NGBoost's held-out likelihood on all five regression datasets at 1/16 to 1/51 of its fit
time:

<p align="center"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/benchmark_probabilistic.png" alt="Probabilistic regression: Bamboo Forest against NGBoost"></p>

On [TabArena](https://tabarena.ai)-Lite (51 datasets, TabArena's protocol: 8-fold bagging,
Elo calibrated so that scikit-learn's random forest scores 1000), the default booster and
random forest, fitted with a plain `fit(X, y)`, take their place on the full leaderboard
of default, tuned and ensembled methods. The other methods' results are TabArena's own;
ours are rerun on request by `make tabarena`
([`benchmarks/tabarena/`](https://github.com/quangtiencs/bamboo-forest/tree/main/benchmarks/tabarena),
raw numbers in [`tabarena.json`](https://github.com/quangtiencs/bamboo-forest/blob/main/benchmarks/results/tabarena.json)):

<p align="center"><img src="https://raw.githubusercontent.com/quangtiencs/bamboo-forest/main/docs/_static/gallery/benchmark_tabarena.png" alt="Bamboo Forest's defaults on the TabArena-Lite leaderboard"></p>
<p align="center"><sub>TabArena-Lite run on 2026-12-30 with Bamboo Forest 0.8.0, 21 minutes on Apple M2 (8 cores)</sub></p>

In learning to rank (MSLR-WEB10K, 723k rows,
[`benchmarks/ranking.py`](https://github.com/quangtiencs/bamboo-forest/blob/main/benchmarks/ranking.py)),
the default ranker reaches NDCG@10 0.504, level with XGBoost (0.504), LightGBM (0.503)
and CatBoost (0.502), in a sixth of CatBoost's fit time.

Density forests beat cross-validated KDE on non-Gaussian shapes at about 200 times
the speed. The algorithm pages of the documentation hold the details.

## Design

1. **One core.** Every algorithm lives in Rust, with no dependencies. The Python and
   JavaScript packages only convert data and forward parameters.
2. **One learner.** Forests, boosting and probabilistic regression grow their trees
   from the same gradient and hessian statistics.
3. **Deterministic.** The same seed gives bit-identical models whatever the number of
   threads.
4. **Zero copy in.** The core reads strided column views; the binned matrix is the
   first copy.
5. **Exact or nothing.** ONNX export is offered only where the ONNX graph reproduces
   Bamboo Forest's predictions exactly.

## Validation

- Forests and isolation forests are checked against scikit-learn, distributions against
  `scipy.stats`, ONNX exports against onnxruntime.
- Every estimator runs scikit-learn's estimator checks; the few expected failures are
  listed in `python/tests/test_sklearn_compat.py`.
- A Python-to-JavaScript interop check reloads Python models in Node.js and compares
  predictions.

## Development

```bash
make check   # format, lint, type check, tests (Rust, Python, JS, interop), docs
```

Read [AGENTS.md](https://github.com/quangtiencs/bamboo-forest/blob/main/AGENTS.md) before contributing. The documentation sources are in
`docs/` (`make docs`).

## License

Apache License 2.0, see [LICENSE](https://github.com/quangtiencs/bamboo-forest/blob/main/LICENSE).
