Python API
==========

.. currentmodule:: bamboo_forest

Supervised
----------

.. autoclass:: RandomForestClassifier
.. autoclass:: RandomForestRegressor
.. autoclass:: BoostClassifier
.. autoclass:: BoostRegressor
.. autoclass:: BoostRanker
.. autoclass:: ProbabilisticRegressor

Unsupervised
------------

.. autoclass:: IsolationForest
.. autoclass:: RandomTreesEmbedding
.. autoclass:: DensityForest

Encoders
--------

.. autoclass:: OrderedTargetEncoder
.. autoclass:: FrequencyEncoder

Distributed training
--------------------

.. autofunction:: bamboo_forest.spark.fit
.. autofunction:: bamboo_forest.spark.transform
.. autofunction:: bamboo_forest.dask.fit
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
