Distributed training (Spark, Dask, Ray)
=======================================

Random forests, boosting and rankers can be trained on rows spread over a cluster. The
workers grow one model together, summing the statistics behind every split, so
the result is the model a single machine would grow from all the rows (see
:doc:`../algorithms/distributed` for what is exact and what is rejected). The
fitted model is an ordinary estimator: save it, predict locally, or predict on
the cluster.

The three front ends share their behaviour:

* **Determinism**: rows are numbered by their position in the input and row
  sampling (bootstrap, ``subsample``) keys on these numbers, so the same input
  and ``random_state`` give the same model whatever the number of workers and
  whichever worker holds which rows.
* **Memory**: every worker bins its rows chunk by chunk and keeps one byte per
  feature value (two above 256 bins), its targets and weights, never the raw
  rows; ``memory_limit="8g"`` bounds what a worker uses for training (fewer
  forest trees at once, or an error before training when one tree does not
  fit).
* **CPU**: defaults use what the framework offers (every Spark task slot, every
  Dask worker holding data, every Ray node); the estimator's ``n_jobs`` (other
  than ``-1``) sets the threads of every worker.
* **Input** is read several times (counts, sample, fit): cache or persist it when
  it is expensive to compute, and keep its rows in a stable order (sampled
  models depend on the position of each row).
* Row numbers are checked: repeated numbers (rows numbered per chunk instead of
  over the data set) stop the fit with an error.
* **Errors** (bad labels, unsupported parameters, too little memory) reach the
  caller with their type and message, the same from every worker.
* **Categorical features** are integer codes listed in
  ``categorical_features`` (string categories are refused: a vocabulary learned
  from a sample could miss some); their cardinality is measured over every row.
  Labels of a classifier may be of any type.
* ``eval_set`` / ``eval_df`` / ``eval_ds`` (boosting) is collected on the driver
  and given to every worker; ``validation_fraction`` is not supported.
* **Rankers** (:class:`~bamboo_forest.BoostRanker`) need every row of a query
  group on one worker: pass the groups (``group_col`` for Spark and Ray,
  ``group`` for Dask). Spark partitions the rows by group; Dask and Ray give
  partitions (blocks) that share a group to the same worker, so keep the rows
  of a group together, or sorted by group, to keep the work spread. The model
  is the one a single machine grows (:doc:`../algorithms/ranking`).

Spark
-----

:func:`bamboo_forest.spark.fit` takes an unfitted estimator and a Spark
DataFrame (PySpark 3.5 or newer; executors need ``bamboo_forest`` and
``pyarrow``):

.. code-block:: python

   from bamboo_forest import BoostClassifier
   from bamboo_forest import spark as bf_spark

   model = bf_spark.fit(
       BoostClassifier(n_estimators=500, learning_rate=0.05),
       train_df,
       label_col="label",
       features_col=["age", "income", "city_code", "embedding"],
       weight_col="weight",  # optional
   )
   model.save("model.bamboo_forest")                     # a local estimator
   scored = bf_spark.transform(model, test_df)            # adds "prediction"
   proba = bf_spark.transform(model, test_df, output_col="p", method="predict_proba")

The training stage is a Spark *barrier* stage: all its tasks run at once and
talk to each other over TCP (ports chosen on the executors' addresses).

* **Features** are numbers, booleans, fixed-length arrays of numbers or
  ``pyspark.ml`` vectors; an array or vector column ``v`` of length 3 becomes
  the features ``v[0]``, ``v[1]``, ``v[2]``. Categorical features are integer
  codes listed in ``categorical_features`` (encode strings first, e.g. with
  ``StringIndexer``); their cardinality is computed over every row.
* **Labels** of a classifier may be of any type; the classes are collected over
  every row.
* **Validation**: ``eval_df`` (boosting) is collected on the driver and given to
  every task, for early stopping and ``training_history_``; keep it small. An
  ``early_stopping`` function travels with the job (it must be picklable) and
  runs on the first task only, in that task's process (what it prints or
  records stays there); every task follows its decision.
  ``validation_fraction`` is not supported in distributed fits.
* **Bins** are learned on the driver from ``sample_rows`` (200 000) sampled rows,
  as a standalone fit learns them from a subsample.

Resources
~~~~~~~~~

Defaults use the whole cluster: ``num_workers`` is the number of task slots
(``defaultParallelism``) and every task uses ``spark.task.cpus`` threads. To use
less:

* ``num_workers=k`` runs ``k`` tasks (all must be able to run at once);
* the estimator's ``n_jobs`` (other than ``-1``) sets the threads of every task;
* ``memory_limit="8g"`` bounds the memory a task uses for training, its binned
  rows included: fewer forest trees grow at once, and when even one tree does
  not fit the fit stops before training with an error on the driver.

Rows are read as Arrow batches, numerical columns without copies. Errors reach
the driver with their message instead of failing the stage, so Spark does not
retry a fit that would fail again.

Dask
----

:func:`bamboo_forest.dask.fit` takes Dask collections, like an estimator's
``fit``; every Dask worker holding partitions becomes a worker of the fit and
bins the partitions it already holds (no data moves between machines):

.. code-block:: python

   from distributed import Client
   import dask.dataframe as dd
   from bamboo_forest import RandomForestRegressor
   from bamboo_forest import dask as bf_dask

   client = Client("scheduler:8786")
   df = dd.read_parquet("s3://bucket/train/")
   model = bf_dask.fit(RandomForestRegressor(n_estimators=300), df[features], df["y"])
   pred = bf_dask.predict(model, df[features])  # a dask array

``X`` is a Dask DataFrame or Array (arrays are rechunked to hold every column in
one chunk), ``y`` and ``sample_weight`` collections with the same partitions or
names of columns of ``X``. Only Dask workers that hold partitions take part:
spread the data (``repartition``, ``client.rebalance``) to use every worker.
With ``n_jobs=-1`` every worker uses its Dask threads (the fewest of any
worker).

Ray
---

:func:`bamboo_forest.ray.fit` takes a ``ray.data.Dataset``; its blocks are
split between tasks reserved at once by a placement group:

.. code-block:: python

   import ray
   from bamboo_forest import BoostRanker, BoostRegressor
   from bamboo_forest import ray as bf_ray

   ds = ray.data.read_parquet("s3://bucket/train/")
   model = bf_ray.fit(BoostRegressor(), ds, label_col="y", eval_ds=valid_ds)
   scored = bf_ray.transform(model, test_ds)  # adds "prediction"

   # A ranker: rows sorted by query id keep every query in one or two blocks.
   ranker = bf_ray.fit(BoostRanker(), ds.sort("qid"), label_col="relevance", group_col="qid")

Defaults: one task per node, reserving the CPUs of the smallest node
(``num_workers``, ``cpus_per_worker``); a Dataset with fewer blocks than tasks is
split first. Rows are numbered by their position in
the Dataset: for a model that does not change between runs with row sampling,
the Dataset's order must not either (``DataContext.execution_options.preserve_order``).

Other frameworks
----------------

:mod:`bamboo_forest.distributed` holds what every front end shares: a framework
only has to run one function per worker and give it a barrier that exchanges
one string per worker (Spark's ``BarrierTaskContext.allGather``, or the TCP
:class:`~bamboo_forest.distributed.Rendezvous` the driver of the Dask and Ray
front ends runs). :func:`~bamboo_forest.distributed.fit_in_threads`
runs the workers as threads of one process, which shows the steps:

.. doctest::

   >>> from bamboo_forest.distributed import fit_in_threads, prepare
   >>> rng = np.random.default_rng(0)
   >>> X = rng.normal(size=(1000, 4)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
   >>> est = bamboo_forest.RandomForestClassifier(n_estimators=10)
   >>> job = prepare(est, X[:500], y[:500], n_rows=1000)  # on the driver, from a sample
   >>> parts = [(X[:400], y[:400], None), (X[400:], y[400:], None)]
   >>> model = fit_in_threads(job, parts)  # each worker: fit_worker(job, its chunks, ...)
   >>> model.n_trees_
   10
