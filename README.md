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

```python
import bamboo

clf = bamboo.BoostClassifier().fit(df, "label")          # pandas / polars / numpy
proba = clf.predict_proba(df_test)

reg = bamboo.ProbabilisticRegressor("gamma").fit(X, claim_amounts)
params = reg.predict_params(X_new)                        # {'shape': ..., 'rate': ...}
```

- Zero-copy input from numpy, pandas and polars; numerical, categorical and vector features; missing values.
- Configurable trees: depth-wise / leaf-wise / oblivious growth, best / random splits, shared or honest leaves.
- Quantile (scikit-learn HGB) or greedy log-sum (CatBoost) binning.
- One portable binary model format shared by Python and JavaScript.

## Development

```console
make setup   # once
make dev     # build the Python extension
make check   # format, lint, type check, test (Rust, Python, JS, interop), docs
```

Read [AGENTS.md](AGENTS.md) before contributing. Documentation sources are in `docs/` (`make docs`).
