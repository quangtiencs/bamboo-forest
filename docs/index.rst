:html_theme.sidebar_secondary.remove:

Bamboo Forest
=============

.. rst-class:: bf-hero

   Tree ensembles for **Python**, **Node.js** and **browsers**, on one
   dependency-free Rust core: random forests, gradient boosting, learning to
   rank, probabilistic regression, density estimation and anomaly detection.
   Every model is deterministic, explains its predictions with exact SHAP values
   and loads unchanged in Python and JavaScript.

.. code-block:: console

   $ pip install bamboo_forest

.. grid:: 1 2 4 4
   :gutter: 3

   .. grid-item-card:: Random forests
      :link: api/index
      :link-type: doc

      :class:`~bamboo_forest.RandomForestClassifier`,
      :class:`~bamboo_forest.RandomForestRegressor`: bagging, extra trees,
      sparse oblique splits, honest trees, quantile regression forests,
      proximities.

   .. grid-item-card:: Gradient boosting
      :link: algorithms/boosting
      :link-type: doc

      :class:`~bamboo_forest.BoostClassifier`,
      :class:`~bamboo_forest.BoostRegressor`: ten losses, oblivious or
      depth-wise trees, ordered target statistics, early stopping.

   .. grid-item-card:: Learning to rank
      :link: algorithms/ranking
      :link-type: doc

      :class:`~bamboo_forest.BoostRanker`: YetiRank, LambdaMART, RankNet,
      XE-NDCG and query losses; NDCG, MAP, MRR and ERR.

   .. grid-item-card:: Probabilistic regression
      :link: algorithms/probabilistic
      :link-type: doc

      :class:`~bamboo_forest.ProbabilisticRegressor`: 20 distributions,
      quantiles, intervals, CRPS, censored targets.

   .. grid-item-card:: Causal forests
      :link: algorithms/causal
      :link-type: doc

      :class:`~bamboo_forest.CausalForest`: heterogeneous treatment effects,
      confidence intervals, doubly robust average effects.

   .. grid-item-card:: Survival forests
      :link: algorithms/survival
      :link-type: doc

      :class:`~bamboo_forest.SurvivalForest`: survival curves and restricted
      mean survival times from right-censored durations.

   .. grid-item-card:: Unsupervised models
      :link: algorithms/unsupervised
      :link-type: doc

      :class:`~bamboo_forest.IsolationForest`,
      :class:`~bamboo_forest.DensityForest`,
      :class:`~bamboo_forest.AdversarialRandomForest`,
      :class:`~bamboo_forest.RandomTreesEmbedding`,
      :class:`~bamboo_forest.ForestSpectralEmbedding`: anomalies, densities,
      synthetic data, embeddings.

   .. grid-item-card:: Distributed training
      :link: user_guide/distributed
      :link-type: doc

      Spark, Dask and Ray: workers sum exact histograms, so nothing is
      approximated.

.. grid:: 1 2 4 4
   :gutter: 2

   .. grid-item::

      .. button-ref:: getting_started
         :color: primary
         :expand:

         Get started

   .. grid-item::

      .. button-ref:: user_guide/index
         :color: secondary
         :outline:
         :expand:

         User guide

   .. grid-item::

      .. button-ref:: auto_examples/index
         :color: secondary
         :outline:
         :expand:

         Examples

   .. grid-item::

      .. button-ref:: api/index
         :color: secondary
         :outline:
         :expand:

         API reference

.. toctree::
   :hidden:
   :maxdepth: 2

   getting_started
   user_guide/index
   algorithms/index
   auto_examples/index
   api/index
   design/index
