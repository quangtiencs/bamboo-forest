# Bamboo

Fast, accurate tree ensembles with a dependency-free Rust core, for **Python**,
**Node.js** and **browsers** (WebAssembly).

| Product | Python | Reference |
|---|---|---|
| Bamboo Random Forest | `RandomForestClassifier`, `RandomForestRegressor` | scikit-learn |
| Bamboo Boost | `BoostClassifier`, `BoostRegressor` | CatBoost |
| Bamboo Density Estimation | `DensityTree`, `DensityForest` | mlpack DET |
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
- 13 predictive distributions (NGBoost-style natural gradients) with CDF, quantiles and intervals.
- Exact SHAP values; scikit-learn compatible estimators (checked by `check_estimator`) without depending on it.
- One portable binary model format shared by Python and JavaScript; exact ONNX export of forests and boosters.

On our benchmarks (see `benchmarks/compare.py` and the algorithm pages of the docs) the forests match
scikit-learn's accuracy and are faster, boosting matches CatBoost / HGB accuracy, and probabilistic regression
matches or beats NGBoost's held-out likelihood at a fraction of its time.

## Development

```console
make setup   # once
make dev     # build the Python extension
make check   # format, lint, type check, test (Rust, Python, JS, interop), docs
```

Read [AGENTS.md](AGENTS.md) before contributing. Documentation sources are in `docs/` (`make docs`).
