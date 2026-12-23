# bamboo_forest

Tree ensembles with a dependency-free Rust core: random forests, gradient boosting,
probabilistic regression (20 distributions, censored targets), isolation forests,
density forests, random tree embeddings and categorical encoders. Deterministic,
exact SHAP values, geographic and text features computed inside the model, and one
model file shared with the JavaScript package `bamboo_forest` (Node.js, browsers).

```bash
pip install bamboo_forest
```

```python
import bamboo_forest

model = bamboo_forest.BoostClassifier().fit(X, y)  # numpy, pandas, polars, Arrow
proba = model.predict_proba(X_test)
model.save("model.bamboo_forest")  # loads in Python and JavaScript
```

Estimators follow the scikit-learn API without depending on it. Source, gallery and
benchmarks: https://github.com/quangtiencs/bamboo-forest (Apache License 2.0).
