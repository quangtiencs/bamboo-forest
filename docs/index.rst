Bamboo Forest
=============

Bamboo Forest is a family of tree-based learners with a dependency-free Rust core and
thin bindings for **Python** (primary), **Node.js** and **browsers**
(WebAssembly).

========================================  =============================================================================================
Product                                   Estimators
========================================  =============================================================================================
Random forest                             :class:`~bamboo_forest.RandomForestClassifier`, :class:`~bamboo_forest.RandomForestRegressor`
Gradient boosting                         :class:`~bamboo_forest.BoostClassifier`, :class:`~bamboo_forest.BoostRegressor`
Learning to rank                          :class:`~bamboo_forest.BoostRanker`
Density estimation                        :class:`~bamboo_forest.DensityForest`
Probabilistic regression                  :class:`~bamboo_forest.ProbabilisticRegressor`
Isolation forest                          :class:`~bamboo_forest.IsolationForest`
Random tree embedding                     :class:`~bamboo_forest.RandomTreesEmbedding`
Categorical encoding                      :class:`~bamboo_forest.OrderedTargetEncoder`
========================================  =============================================================================================

.. toctree::
   :maxdepth: 2
   :caption: User guide

   getting_started
   user_guide/data
   user_guide/models
   user_guide/persistence
   user_guide/distributed
   user_guide/javascript

.. toctree::
   :maxdepth: 2
   :caption: Algorithms

   algorithms/binning
   algorithms/geo
   algorithms/trees
   algorithms/boosting
   algorithms/ranking
   algorithms/probabilistic
   algorithms/unsupervised
   algorithms/distributed

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   api/parameters

.. toctree::
   :maxdepth: 1
   :caption: Design

   design/architecture
   design/decisions
   design/roadmap
