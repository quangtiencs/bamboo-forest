API reference
=============

The estimators follow scikit-learn's conventions; the core's parameter names
(used by JavaScript and by saved models) are listed in :doc:`parameters`.

.. toctree::
   :hidden:

   parameters

.. currentmodule:: bamboo_forest

Supervised
----------

.. autoclass:: RandomForestClassifier

.. minigallery:: bamboo_forest.RandomForestClassifier
   :add-heading: Examples using RandomForestClassifier
   :heading-level: ^

.. autoclass:: RandomForestRegressor

.. minigallery:: bamboo_forest.RandomForestRegressor
   :add-heading: Examples using RandomForestRegressor
   :heading-level: ^

.. autoclass:: BoostClassifier

.. minigallery:: bamboo_forest.BoostClassifier
   :add-heading: Examples using BoostClassifier
   :heading-level: ^

.. autoclass:: BoostRegressor

.. minigallery:: bamboo_forest.BoostRegressor
   :add-heading: Examples using BoostRegressor
   :heading-level: ^

.. autoclass:: BoostRanker

.. minigallery:: bamboo_forest.BoostRanker
   :add-heading: Examples using BoostRanker
   :heading-level: ^

.. autoclass:: ProbabilisticRegressor

.. minigallery:: bamboo_forest.ProbabilisticRegressor
   :add-heading: Examples using ProbabilisticRegressor
   :heading-level: ^

.. autoclass:: CausalForest

.. minigallery:: bamboo_forest.CausalForest
   :add-heading: Examples using CausalForest
   :heading-level: ^

.. autoclass:: SurvivalForest

.. minigallery:: bamboo_forest.SurvivalForest
   :add-heading: Examples using SurvivalForest
   :heading-level: ^

.. autofunction:: concordance_index

.. autoclass:: TrainingHistory

.. autoclass:: StopInfo


Unsupervised
------------

.. autoclass:: IsolationForest

.. minigallery:: bamboo_forest.IsolationForest
   :add-heading: Examples using IsolationForest
   :heading-level: ^

.. autoclass:: RandomTreesEmbedding

.. minigallery:: bamboo_forest.RandomTreesEmbedding
   :add-heading: Examples using RandomTreesEmbedding
   :heading-level: ^

.. autoclass:: ForestSpectralEmbedding

.. autoclass:: DensityForest

.. minigallery:: bamboo_forest.DensityForest
   :add-heading: Examples using DensityForest
   :heading-level: ^

.. autoclass:: AdversarialRandomForest


Feature importance
------------------

.. automodule:: bamboo_forest.importance
   :exclude-members: n_outputs

.. minigallery:: bamboo_forest.importance.permutation
   :add-heading: Examples using bamboo_forest.importance
   :heading-level: ^

Feature effects
---------------

.. automodule:: bamboo_forest.inspection

.. minigallery:: bamboo_forest.inspection.partial_dependence
   :add-heading: Examples using bamboo_forest.inspection
   :heading-level: ^

Plotting
--------

.. automodule:: bamboo_forest.plotting
   :exclude-members: METHOD_COLORS, METHOD_NAMES, POSITIVE, NEGATIVE, NEUTRAL, CATEGORICAL,
      EFFECT_COLORS, OUTPUT_COLORS, MIN_GROUP, HISTORY_COLORS, TrainingHistory

.. currentmodule:: bamboo_forest

Encoders
--------

.. autoclass:: OrderedTargetEncoder
.. autoclass:: FrequencyEncoder

Distributed training
--------------------

.. autofunction:: bamboo_forest.spark.fit
.. autofunction:: bamboo_forest.spark.transform
.. autofunction:: bamboo_forest.dask.fit

.. minigallery:: bamboo_forest.dask.fit
   :add-heading: Examples using bamboo_forest.dask.fit
   :heading-level: ^

.. autofunction:: bamboo_forest.dask.predict
.. autofunction:: bamboo_forest.ray.fit
.. autofunction:: bamboo_forest.ray.transform

Any framework (:mod:`bamboo_forest.distributed`, see :doc:`../user_guide/distributed`):

.. autofunction:: bamboo_forest.distributed.prepare
.. autofunction:: bamboo_forest.distributed.fit_worker
.. autofunction:: bamboo_forest.distributed.fit_in_threads
.. autoclass:: bamboo_forest.distributed.Job
.. autoclass:: bamboo_forest.distributed.Rendezvous
.. autofunction:: bamboo_forest.distributed.exchange_with
.. autofunction:: bamboo_forest.distributed.local_host
.. autofunction:: bamboo_forest.distributed.parse_bytes
.. autofunction:: bamboo_forest.distributed.group_keys
.. autofunction:: bamboo_forest.distributed.group_components
.. autofunction:: bamboo_forest.distributed.worker_error

Utilities
---------

.. autofunction:: load
.. autofunction:: param_names
.. autofunction:: ranking_score
.. autoexception:: NotFittedError
