Bamboo
======

Bamboo is a family of tree-based learners with a dependency-free Rust core and
thin bindings for **Python** (primary), **Node.js** and **browsers**
(WebAssembly).

========================================  ===========================================
Product                                    Estimators
========================================  ===========================================
Bamboo Random Forest                       :class:`~bamboo.RandomForestClassifier`, :class:`~bamboo.RandomForestRegressor`
Bamboo Boost                               :class:`~bamboo.BoostClassifier`, :class:`~bamboo.BoostRegressor`
Bamboo Density Estimation                  :class:`~bamboo.DensityTree`, :class:`~bamboo.DensityForest`
Bamboo Probabilistic Regression            :class:`~bamboo.ProbabilisticRegressor`
Bamboo Isolation Forest                    :class:`~bamboo.IsolationForest`
Bamboo Random Embeddings                   :class:`~bamboo.RandomTreesEmbedding`
Categorical encoding                       :class:`~bamboo.OrderedTargetEncoder`
========================================  ===========================================

.. toctree::
   :maxdepth: 2
   :caption: User guide

   getting_started
   user_guide/data
   user_guide/models
   user_guide/persistence
   user_guide/javascript

.. toctree::
   :maxdepth: 2
   :caption: Algorithms

   algorithms/binning
   algorithms/geo
   algorithms/trees
   algorithms/boosting
   algorithms/probabilistic
   algorithms/unsupervised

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
