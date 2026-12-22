Models
======

scikit-learn compatibility
--------------------------

Every estimator follows the scikit-learn API and passes scikit-learn's estimator
checks, without importing scikit-learn: they work in pipelines, ``clone``,
``GridSearchCV`` and ``cross_val_score``.

.. doctest::

   >>> from sklearn.datasets import make_classification
   >>> from sklearn.model_selection import cross_val_score
   >>> X, y = make_classification(n_samples=300, random_state=0)
   >>> scores = cross_val_score(bamboo.BoostClassifier(n_estimators=50), X, y, cv=3)
   >>> bool(scores.mean() > 0.8)
   True

``ProbabilisticRegressor.score`` is the mean log-likelihood (a proper scoring rule
for distributions), not R².

Random forests
--------------

:class:`~bamboo.RandomForestClassifier` and :class:`~bamboo.RandomForestRegressor`
reproduce scikit-learn's estimators (bootstrap, ``max_features``, out-of-bag
score, MDI importances) on histogram trees. The same classes cover
Extremely Randomized Trees (``splitter="random", bootstrap=False``),
honest forests (``honest=True``) and other growth policies.

.. doctest::

   >>> et = bamboo.RandomForestClassifier(n_estimators=30, splitter="random",
   ...                                    bootstrap=False).fit(X, y)
   >>> et.feature_importances_.shape
   (20,)

Boosting
--------

:class:`~bamboo.BoostRegressor` / :class:`~bamboo.BoostClassifier` default to
CatBoost's recipe (symmetric trees, depth 6, L2 = 3). Early stopping uses
``eval_set`` or ``validation_fraction``:

.. doctest::

   >>> from sklearn.datasets import make_friedman1
   >>> X, y = make_friedman1(n_samples=800, random_state=0)
   >>> reg = bamboo.BoostRegressor(n_estimators=2000, learning_rate=0.3,
   ...                             early_stopping_rounds=20,
   ...                             validation_fraction=0.2).fit(X, y)
   >>> reg.n_trees_ == reg.best_iteration_ + 1
   True

Probabilistic regression
------------------------

:class:`~bamboo.ProbabilisticRegressor` predicts a whole distribution:

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> x = rng.uniform(size=(2000, 1))
   >>> counts = rng.poisson(1 + 4 * x[:, 0])
   >>> m = bamboo.ProbabilisticRegressor("poisson", n_estimators=100).fit(x, counts)
   >>> sorted(m.predict_params(x[:3]))
   ['rate']

Density estimation, anomalies, embeddings
-----------------------------------------

.. doctest::

   >>> Z = rng.normal(size=(1000, 2))
   >>> dens = bamboo.DensityForest(n_estimators=20).fit(Z)
   >>> bool(dens.density(np.zeros((1, 2)))[0] > dens.density(np.full((1, 2), 2.5))[0])
   True
   >>> iso = bamboo.IsolationForest().fit(Z)
   >>> iso.predict(np.array([[0.0, 0.0], [8.0, 8.0]])).tolist()
   [1, -1]
   >>> emb = bamboo.RandomTreesEmbedding(n_estimators=5, max_depth=3).fit(Z)
   >>> emb.transform(Z[:2]).sum(axis=1).tolist()
   [5.0, 5.0]
