Getting started
===============

Installation (from source)
--------------------------

Requirements: Rust (stable), `uv <https://docs.astral.sh/uv/>`_, Node.js for
the JavaScript package, and `Bazelisk <https://github.com/bazelbuild/bazelisk>`_
(installed as ``bazel``) for the tests, which downloads the Bazel version of
``.bazelversion`` and pinned toolchains.

.. code-block:: console

   $ make setup     # .venv, dev tools, wasm target, npm packages
   $ make dev       # build the Python extension in place
   $ make check     # formatting, lints, type checks, all tests, docs

Tests and lints run through Bazel with a local cache: a second ``make test``
reruns only the targets a change can affect (one per Rust test file, per
``python/tests`` file and per JavaScript test file). Single targets run with
``bazel test //python:test_forest`` or ``bazel test //crates/...``.

The Python package depends only on ``numpy``. pandas and polars are supported
when installed but never required.

Quick start
-----------

.. doctest::

   >>> from sklearn.datasets import load_breast_cancer
   >>> X, y = load_breast_cancer(return_X_y=True)
   >>> clf = bamboo_forest.RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
   >>> clf.predict_proba(X[:2]).shape
   (2, 2)
   >>> booster = bamboo_forest.BoostClassifier(n_estimators=100).fit(X, y)
   >>> float(booster.score(X, y)) > 0.95
   True

DataFrames can be passed directly, with the label given by column name:

.. doctest::

   >>> import pandas as pd
   >>> df = pd.DataFrame({"color": ["red", "blue", "red", "blue"] * 25,
   ...                    "size": np.arange(100.0),
   ...                    "label": [1, 0, 1, 0] * 25})
   >>> model = bamboo_forest.RandomForestClassifier(n_estimators=10).fit(df, "label")
   >>> model.feature_names_in_.tolist()
   ['color', 'size']
