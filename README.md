# Bamboo

Fast, accurate tree ensembles with a dependency-free Rust core, for **Python**,
**Node.js** and **browsers** (WebAssembly).

| Product | Python | Reference |
|---|---|---|
| Bamboo Random Forest | `RandomForestClassifier`, `RandomForestRegressor` | scikit-learn |
| Bamboo Boost | `BoostClassifier`, `BoostRegressor` | CatBoost |
| Bamboo Density Estimation | `DensityForest` | density estimation trees (Ram & Gray 2011) |
| Bamboo Probabilistic Regression | `ProbabilisticRegressor` | NGBoost |
| Bamboo Isolation Forest | `IsolationForest` | scikit-learn |
| Bamboo Random Embeddings | `RandomTreesEmbedding` | scikit-learn |
| Categorical encoding | `OrderedTargetEncoder` | CatBoost target statistics |

```python
import bamboo

clf = bamboo.BoostClassifier().fit(df, "label")          # pandas / polars / numpy
proba = clf.predict_proba(df_test)

reg = bamboo.ProbabilisticRegressor("gamma").fit(X, claim_amounts)
params = reg.predict_params(X_new)                        # {'shape': ..., 'rate': ...}
p99 = reg.predict_quantiles(X_new, 0.99)                  # also predict_cdf, predict_interval

prem = bamboo.BoostRegressor(loss="tweedie", monotone_constraints={"claims": 1}).fit(df, y)
phi = prem.shap_values(df)                                # exact TreeSHAP, rows add up
```

- Zero-copy input from numpy, pandas and polars; numerical, categorical, text and vector features; missing values.
- Configurable trees: depth-wise / leaf-wise / oblivious growth, best / random splits, shared or honest leaves,
  monotone constraints.
- Quantile (scikit-learn HGB) or greedy log-sum (CatBoost) binning; ordered target statistics for
  high-cardinality categoricals.
- 20 predictive distributions (NGBoost-style natural gradients) with CDF, quantiles, intervals and CRPS;
  quantile regression forests.
- Right-, left- and interval-censored targets (survival analysis) for probabilistic regression; interaction constraints (GAM-style
  models); leaf indices (`apply`) for supervised embeddings.
- Minimal variance sampling and multi-output regression (MultiRMSE) for boosting; density trees with cross-validated pruning; extended isolation forests and SCiForest.
- Exact SHAP values and SHAP interaction values; scikit-learn compatible estimators (checked by `check_estimator`) without depending on it.
- Deterministic: the same seed gives bit-identical models whatever the number of threads.
- One portable binary model format shared by Python and JavaScript; exact ONNX export of forests, boosters and isolation forests.

`benchmarks/compare.py` (100 000 rows, 25% held out, Apple M2 with 8 cores; more in the algorithm pages of the docs):

| Model | Classification (accuracy, fit) | Regression (R², fit) |
|---|---|---|
| Bamboo RandomForest | 0.9589, 2.6 s | 0.9271, 3.7 s |
| scikit-learn RandomForest | 0.9603, 5.3 s | 0.9269, 5.3 s |
| Bamboo Boost | 0.9733, 2.4 s (0.9776 with CatBoost's learning rate) | **0.9594**, 1.6 s |
| scikit-learn HGB | 0.9754, 3.3 s | 0.9548, 0.7 s |
| CatBoost | **0.9777**, 3.4 s | 0.9587, 1.4 s |

Probabilistic regression matches or beats NGBoost's held-out likelihood at 1/20 to 1/100 of its fit time,
and density forests beat cross-validated KDE on non-Gaussian shapes at ~200x the speed.

## Development

```console
make setup   # once
make dev     # build the Python extension
make check   # format, lint, type check, test (Rust, Python, JS, interop), docs
```

Read [AGENTS.md](AGENTS.md) before contributing. Documentation sources are in `docs/` (`make docs`).

## License

Apache License 2.0, see [LICENSE](LICENSE).
