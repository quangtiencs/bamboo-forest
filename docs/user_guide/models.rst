Models
======

scikit-learn compatibility
--------------------------

Every estimator follows the scikit-learn API and passes scikit-learn's estimator
checks, without importing scikit-learn: they work in pipelines, ``clone``,
``GridSearchCV`` and ``cross_val_score``. The causal and survival forests, whose
``fit`` takes a treatment or censoring flags (and rejects negative durations),
are outside the checks but clone and cross-validate the same way (fit
parameters such as ``censored`` routed with ``params=``).

.. doctest::

   >>> from sklearn.datasets import make_classification
   >>> from sklearn.model_selection import cross_val_score
   >>> X, y = make_classification(n_samples=300, random_state=0)
   >>> scores = cross_val_score(bamboo_forest.BoostClassifier(n_estimators=50), X, y, cv=3)
   >>> bool(scores.mean() > 0.8)
   True

``ProbabilisticRegressor.score`` is the mean log-likelihood (a proper scoring rule
for distributions), not R².

Random forests
--------------

:class:`~bamboo_forest.RandomForestClassifier` and :class:`~bamboo_forest.RandomForestRegressor`
reproduce scikit-learn's estimators (bootstrap, ``max_features``, out-of-bag
score, MDI importances) on histogram trees, except that the classifier's
leaves are honest by default: 20% of each tree's rows estimate the class
frequencies (``honest=False`` gives scikit-learn's leaves; see
:doc:`/algorithms/defaults`). The same classes cover
Extremely Randomized Trees (``splitter="random", bootstrap=False``),
honest regression forests (``honest=True``) and other growth policies.

.. doctest::

   >>> et = bamboo_forest.RandomForestClassifier(n_estimators=30, splitter="random",
   ...                                    bootstrap=False).fit(X, y)
   >>> et.feature_importances_.shape
   (20,)

With ``store_leaf_targets=True`` a regression forest becomes a *quantile
regression forest*: ``predict_quantiles`` and ``predict_interval`` give
conditional quantiles without any distributional assumption (see
:doc:`../algorithms/trees`):

.. doctest::

   >>> xq = np.random.default_rng(4).uniform(size=(2000, 1))
   >>> yq = xq[:, 0] + xq[:, 0] * np.random.default_rng(5).exponential(size=2000)
   >>> qrf = bamboo_forest.RandomForestRegressor(n_estimators=50, min_samples_leaf=10,
   ...                                    store_leaf_targets=True).fit(xq, yq)
   >>> lo, hi = qrf.predict_interval(np.array([[0.1], [0.9]]), coverage=0.8).T
   >>> bool(hi[1] - lo[1] > hi[0] - lo[0])  # wider where the noise is larger
   True

Oblique splits
--------------

With ``oblique=True``, forests, boosters, rankers and probabilistic regressors
also split on random sparse combinations ``±x_i ± x_j ...`` of the numerical
features (Tomita et al. 2020; :doc:`../algorithms/trees`). They help most when
the signal lies in combinations of features that are weak on their own:

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> Xp = rng.uniform(-1, 1, size=(4000, 10))
   >>> yp = (Xp[:, :3] > 0).sum(axis=1) % 2  # parity of three signs
   >>> axis = bamboo_forest.RandomForestClassifier(n_estimators=50).fit(Xp[:3000], yp[:3000])
   >>> oblique = bamboo_forest.RandomForestClassifier(n_estimators=50, oblique=True,
   ...                                         oblique_projections=10).fit(Xp[:3000], yp[:3000])
   >>> bool(oblique.score(Xp[3000:], yp[3000:]) > axis.score(Xp[3000:], yp[3000:]))
   True

Boosting
--------

:class:`~bamboo_forest.BoostRegressor` / :class:`~bamboo_forest.BoostClassifier` default to
CatBoost's recipe (symmetric trees, depth 6, L2 = 3). Early stopping uses
``eval_set`` or ``validation_fraction``:

.. doctest::

   >>> from sklearn.datasets import make_friedman1
   >>> X, y = make_friedman1(n_samples=800, random_state=0)
   >>> reg = bamboo_forest.BoostRegressor(n_estimators=2000, learning_rate=0.3,
   ...                             early_stopping_rounds=20,
   ...                             validation_fraction=0.2).fit(X, y)
   >>> reg.n_trees_ == reg.best_iteration_ + 1
   True

``training_history_`` records, after each iteration, the loss on the training
rows and on the validation rows, and the eval metric that early stopping
watches (``eval_metric``, by default the loss's metric);
:func:`~bamboo_forest.plotting.plot_training_history` draws them, with the
best iteration and the rounds grown after it:

.. doctest::

   >>> h = reg.training_history_
   >>> h.loss, h.metric, h.n_iterations == h.best_iteration + 21
   ('rmse', 'rmse', True)
   >>> bool(h.train_loss[-1] < h.validation_loss[-1])
   True

``eval_metric`` may list several metrics (``["pinball:0.9", "mae"]``):
``early_stopping_rule`` chooses whether the first one, any or all of them stop
training, and ``early_stopping`` takes a function of your own
(:doc:`../algorithms/boosting`, *Early stopping*).

Learning to rank
----------------

:class:`~bamboo_forest.BoostRanker` scores rows so that, within each query
group, the more relevant rows come first. ``fit`` takes the relevance labels
and the group of every row (any ids, rows in any order); the losses are
YetiRank (default), LambdaMART (NDCG or MAP), RankNet, XE-NDCG, query RMSE and
query softmax (:doc:`../algorithms/ranking`). ``score`` is NDCG@10, and
:func:`~bamboo_forest.ranking_score` computes NDCG, MAP, MRR, ERR,
precision@k, recall@k and query AUC:

.. doctest::

   >>> Xr = np.random.default_rng(0).normal(size=(2000, 4))
   >>> group = np.repeat(np.arange(100), 20)
   >>> relevance = np.clip(np.round(Xr[:, 0] + Xr[:, 1] + 1), 0, 4)
   >>> ranker = bamboo_forest.BoostRanker("lambdarank", n_estimators=100, rank_top_k=10)
   >>> ranker = ranker.fit(Xr[:1600], relevance[:1600], group[:1600],
   ...                     eval_set=(Xr[1600:], relevance[1600:], group[1600:]))
   >>> scores = ranker.predict(Xr[1600:])
   >>> bamboo_forest.ranking_score(relevance[1600:], scores, group[1600:], "ndcg@5") > 0.9
   True

Every tree ensemble also gives ``apply(X)``: the leaf each sample reaches in
each tree. ``leaf_embedding(X)`` one-hot encodes them, one block of columns per
tree: a supervised embedding, e.g. as the input of a linear model (dense
float32, or ``sparse_output=True`` for a SciPy CSR matrix). ``proximity(X, Y)``
gives Breiman's proximities: the fraction of trees in which two samples share a
leaf. They are a model-based similarity for clustering, outlier detection or
imputation. The core buckets the rows of ``Y`` by leaf per tree, so the cost is
the number of co-occurring pairs, not ``len(X) x len(Y) x n_trees``.

.. doctest::

   >>> emb = reg.leaf_embedding(X[:5])
   >>> emb.shape[0], int(emb[0].sum()) == reg.n_trees_
   (5, True)
   >>> prox = reg.proximity(X[:5])
   >>> prox.shape, float(prox[0, 0])
   ((5, 5), 1.0)

Proximities between *training* rows are biased: every tree grew its leaves
around its own bootstrap sample, so two training rows share leaves more often
than two new rows would, and a nearest-neighbour vote on them overstates
accuracy. For random forests trained on a subsample (``bootstrap=True``, the
default, or ``max_samples < 1``), ``proximity(X_train, oob=True)`` counts each
pair only over the trees where both rows were out of bag (Breiman's out-of-bag
proximities), and ``proximity(X_train, Y, oob=True)`` the trees where the
training row was. On 1 000 rows of a noisy classification problem, a
10-nearest-neighbour vote on in-bag proximities reached 0.938 "accuracy" on the
training rows, against 0.891 out of bag, in line with the forest's OOB score of
0.896. Forests store their row sampling (one seed per tree) to recompute the bags.
Each pair needs trees where both rows were out of bag (about 13.5 % of the trees
with the bootstrap): with few trees some pairs have none and get NaN.

.. doctest::

   >>> rf = bamboo_forest.RandomForestRegressor(n_estimators=200).fit(X, y)
   >>> oob = rf.proximity(X, oob=True)
   >>> oob.shape == (len(X), len(X)), bool(np.allclose(oob, oob.T))
   (True, True)

Monotone constraints
~~~~~~~~~~~~~~~~~~~~

Domain knowledge such as "the premium never decreases with the number of
claims" can be enforced with ``monotone_constraints`` (one value per feature, or
a mapping from feature names / indices); see :doc:`../algorithms/trees`:

.. doctest::

   >>> x = np.random.default_rng(1).uniform(size=(1000, 2))
   >>> y = x[:, 0] + 0.3 * np.sin(12 * x[:, 0]) + x[:, 1]
   >>> mono = bamboo_forest.BoostRegressor(n_estimators=100, monotone_constraints=[1, 0]).fit(x, y)
   >>> grid = np.column_stack([np.linspace(0, 1, 50), np.full(50, 0.5)])
   >>> bool(np.all(np.diff(mono.predict(grid)) >= 0))
   True

Interaction constraints
~~~~~~~~~~~~~~~~~~~~~~~

``interaction_constraints`` restricts which features may be combined on a
tree path; with one group per feature the model is additive (a GAM):

.. doctest::

   >>> gam = bamboo_forest.BoostRegressor(n_estimators=100, interaction_constraints=[[0], [1]])
   >>> gam = gam.fit(x, y)
   >>> lo, hi = np.array([[0.2, 0.1], [0.2, 0.9]]), np.array([[0.8, 0.1], [0.8, 0.9]])
   >>> d = gam.predict(hi) - gam.predict(lo)  # effect of x0, at two values of x1
   >>> bool(abs(d[0] - d[1]) < 1e-9)
   True

Probabilistic regression
------------------------

:class:`~bamboo_forest.ProbabilisticRegressor` predicts a whole distribution:

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> x = rng.uniform(size=(2000, 1))
   >>> counts = rng.poisson(1 + 4 * x[:, 0])
   >>> m = bamboo_forest.ProbabilisticRegressor("poisson", n_estimators=100).fit(x, counts)
   >>> sorted(m.predict_params(x[:3]))
   ['rate']

Each prediction is a full distribution: quantiles, prediction intervals and
probabilities of exceeding a threshold come for free:

.. doctest::

   >>> m.predict_interval(x[:2], coverage=0.9).shape
   (2, 2)
   >>> q = m.predict_quantiles(x[:2], [0.1, 0.5, 0.9])
   >>> bool(np.all(np.diff(q, axis=1) >= 0))
   True
   >>> p_more_than_5 = 1 - m.predict_cdf(x[:2], 5)

Durations observed only up to the end of follow-up (survival analysis) are
fitted with ``censored``. It is ``True`` where the event had not happened yet,
so the outcome is only known to exceed ``y``:

.. doctest::

   >>> rng = np.random.default_rng(5)
   >>> xs = rng.uniform(size=(3000, 1))
   >>> event = np.exp(1 + xs[:, 0]) * rng.weibull(1.5, size=3000)
   >>> end_of_study = rng.exponential(4.0, size=3000)
   >>> t, still_alive = np.minimum(event, end_of_study), event > end_of_study
   >>> surv = bamboo_forest.ProbabilisticRegressor("weibull").fit(xs, t, censored=still_alive)
   >>> surv.predict_quantiles(xs[:2], 0.5).shape
   (2,)

Survival curves
---------------

:class:`~bamboo_forest.SurvivalForest` estimates the survival curve
:math:`P(T > t \mid x)` of the same kind of data without assuming a distribution
(:doc:`../algorithms/survival`). ``predict`` gives the restricted mean survival
time (higher means longer) and ``score`` Harrell's concordance index:

.. doctest::

   >>> sf = bamboo_forest.SurvivalForest(n_estimators=200).fit(xs, t, censored=still_alive)
   >>> curves = sf.predict_survival(xs[:2], times=[1.0, 2.0, 4.0])
   >>> curves.shape, bool(np.all(np.diff(curves, axis=1) <= 0))
   ((2, 3), True)
   >>> bool(sf.score(xs, t, censored=still_alive) > 0.6)
   True

Treatment effects
-----------------

:class:`~bamboo_forest.CausalForest` estimates how the effect of a treatment
varies with the features, from observational data where the treatment may
depend on them (:doc:`../algorithms/causal`). ``fit`` takes the outcome and the
treatment; ``predict`` gives the effect for each row, with standard errors, and
``average_treatment_effect`` a doubly robust average:

.. doctest::

   >>> rng = np.random.default_rng(1)
   >>> xc = rng.uniform(size=(3000, 3))
   >>> treated = (rng.uniform(size=3000) < 0.3 + 0.4 * xc[:, 1]).astype(float)
   >>> outcome = xc[:, 1] + treated * (1 + 2 * xc[:, 0]) + rng.normal(size=3000)
   >>> cf = bamboo_forest.CausalForest(n_estimators=500).fit(xc, outcome, treated)
   >>> effect, std = cf.predict(np.array([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]]), return_std=True)
   >>> bool(effect[1] - effect[0] > 1)
   True
   >>> ate, std_error = cf.average_treatment_effect()
   >>> bool(abs(ate - 2.0) < 4 * std_error)
   True

Explaining predictions
----------------------

Random forests, boosters and probabilistic regressors give exact SHAP values
(path-dependent TreeSHAP, see :doc:`../algorithms/trees`) with
``shap_values``: one column per feature, then the expected value. Each row adds
up to the raw output (the prediction of a forest, the raw score of a booster,
the raw distribution parameters of a probabilistic regressor):

.. doctest::

   >>> x = rng.normal(size=(500, 3))
   >>> y = 2 * x[:, 0] + x[:, 1] ** 2
   >>> booster = bamboo_forest.BoostRegressor(n_estimators=50).fit(x, y)
   >>> phi = booster.shap_values(x)
   >>> phi.shape
   (500, 4)
   >>> bool(np.allclose(phi.sum(axis=1), booster.predict(x)))
   True
   >>> np.abs(phi[:, :3]).mean(axis=0).argmax()  # x0 matters most
   np.int64(0)

For classifiers the values explain the log-odds (boosting) or the class
probabilities (forests); several outputs add a last axis. Categorical features
encoded with target statistics are credited as the original feature. The same
values are available from JavaScript as ``model.predict(x, "shap")``.

Pass ``background`` for interventional SHAP values: absent features take the
values of the background rows instead of following the training covers, and
the expected value becomes the mean raw output over the background:

.. doctest::

   >>> phi_int = booster.shap_values(x[:10], background=x[:100])
   >>> bool(np.allclose(phi_int.sum(axis=1), booster.predict(x[:10])))
   True
   >>> bool(np.isclose(phi_int[0, -1], booster.predict(x[:100]).mean()))
   True

From JavaScript, ``model.predictPair(x, background, "shap_interventional")``
gives the same values, and ``model.predictPair(x, z, "proximity")`` the
proximities below.

Categorical encoders
--------------------

Trees split categorical features natively, and boosters switch to ordered
target statistics for high-cardinality features on their own
(``cat_encoding``). The same encoder is available as a transformer, e.g. in
front of a linear model. ``fit_transform`` returns the leakage-free ordered
statistics for the training rows, and ``transform`` returns the full statistics
for new data:

.. doctest::

   >>> codes = np.random.default_rng(2).integers(0, 50, size=(1000, 1))
   >>> target = codes[:, 0] % 7 + np.random.default_rng(3).normal(size=1000)
   >>> enc = bamboo_forest.OrderedTargetEncoder()
   >>> train_features = enc.fit_transform(codes, target)
   >>> enc.transform(codes[:3]).shape
   (3, 1)

:class:`~bamboo_forest.FrequencyEncoder` needs no target: each category becomes its
share of the training rows.

.. doctest::

   >>> bamboo_forest.FrequencyEncoder().fit(codes).transform(codes[:2]).shape
   (2, 1)

Density estimation, anomalies, embeddings
-----------------------------------------

.. doctest::

   >>> Z = rng.normal(size=(1000, 2))
   >>> dens = bamboo_forest.DensityForest(n_estimators=20).fit(Z)
   >>> bool(dens.density(np.zeros((1, 2)))[0] > dens.density(np.full((1, 2), 2.5))[0])
   True
   >>> iso = bamboo_forest.IsolationForest().fit(Z)
   >>> iso.predict(np.array([[0.0, 0.0], [8.0, 8.0]])).tolist()
   [1, -1]
   >>> emb = bamboo_forest.RandomTreesEmbedding(n_estimators=5, max_depth=3).fit(Z)
   >>> emb.transform(Z[:2]).sum(axis=1).tolist()
   [5.0, 5.0]

:class:`~bamboo_forest.ForestSpectralEmbedding` turns the leaves of a tree model
into a few dense coordinates (the encoder of random forest autoencoders): samples
that share leaves land close together, and new samples are embedded by one
prediction. Without ``estimator`` it uses totally random trees; an
:class:`~bamboo_forest.AdversarialRandomForest`, also fitted without labels,
has leaves that follow the data more closely; a supervised forest makes an
embedding shaped by the target.

.. doctest::

   >>> spectral = bamboo_forest.ForestSpectralEmbedding(n_components=2).fit(Z)
   >>> spectral.transform(Z[:3]).shape
   (3, 2)
   >>> forest = bamboo_forest.RandomForestRegressor(n_estimators=50)
   >>> supervised = bamboo_forest.ForestSpectralEmbedding(forest, n_components=3)
   >>> supervised.fit_transform(Z, Z[:, 0] ** 2).shape
   (1000, 3)
   >>> bool(np.all(np.diff(supervised.eigenvalues_) <= 0))
   True

:class:`~bamboo_forest.AdversarialRandomForest` models mixed tables, numerical
and categorical columns with missing values, as a density that it can also
sample: ``sample`` returns synthetic rows in the format of the training data.

.. doctest::

   >>> import pandas as pd
   >>> table = pd.DataFrame(
   ...     {"size": Z[:, 0], "colour": pd.Categorical(np.where(Z[:, 1] > 0, "red", "blue"))}
   ... )
   >>> arf = bamboo_forest.AdversarialRandomForest(n_estimators=20, min_samples_leaf=5)
   >>> arf = arf.fit(table)
   >>> synthetic = arf.sample(500, random_state=1)
   >>> synthetic.dtypes.astype(str).tolist()
   ['float64', 'category']
   >>> bool(np.isfinite(arf.score_samples(table)).all())
   True

``DensityForest(rotation=True)`` grows each tree on randomly rotated,
standardized features, which suits correlated continuous features;
``RandomTreesEmbedding(oblique=True)`` cuts along random sparse combinations of
features (:doc:`../algorithms/unsupervised`).

.. doctest::

   >>> W = Z @ np.array([[1.0, 0.9], [0.0, 0.3]])  # correlated
   >>> rot = bamboo_forest.DensityForest(n_estimators=20, rotation=True).fit(W)
   >>> bool(rot.score(W) > bamboo_forest.DensityForest(n_estimators=20).fit(W).score(W))
   True
