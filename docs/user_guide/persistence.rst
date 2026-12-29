Persistence
===========

Models are stored in Bamboo Forest's native binary format: little-endian, versioned,
checksummed (FNV-1a), with a metadata string in which each binding keeps what it
needs (class labels, category vocabularies, parameters). The same file is
readable from Python, Node.js and browsers.

.. doctest::

   >>> import os, tempfile
   >>> X = np.arange(20.0).reshape(10, 2); y = np.arange(10.0)
   >>> reg = bamboo_forest.RandomForestRegressor(n_estimators=5).fit(X, y)
   >>> path = os.path.join(tempfile.mkdtemp(), "model.bamboo_forest")
   >>> reg.save(path)
   >>> bool(np.all(bamboo_forest.load(path).predict(X) == reg.predict(X)))
   True

``pickle`` works too (it embeds the same bytes). Corrupted or truncated files
are rejected instead of producing a wrong model.

A release reads the files of every earlier release. The reverse holds only for
models an older release knows: a file whose model needs a newer release is
rejected (for example, rankers need 0.3.0, and 0.2 reads their files as an
``invalid loss``), never read as a different model.

ONNX
----

Random forests, boosters and (standard) isolation forests export to ONNX (``ai.onnx.ml.TreeEnsemble``, ML opset
5), for use with onnxruntime and other ONNX runtimes:

.. doctest::

   >>> import onnxruntime as ort
   >>> from sklearn.datasets import make_friedman1
   >>> X, y = make_friedman1(n_samples=300, random_state=0)
   >>> booster = bamboo_forest.BoostRegressor(n_estimators=50).fit(X, y)
   >>> session = ort.InferenceSession(booster.to_onnx(), providers=["CPUExecutionProvider"])
   >>> onnx_pred = session.run(["prediction"], {"X": X})[0][:, 0]
   >>> bool(np.allclose(onnx_pred, booster.predict(X), rtol=1e-12))
   True

The graph is exact, not an approximation: thresholds, leaf values and outputs are
``double``, missing values (NaN) follow the learned direction, categorical splits
use set membership, and the link (sigmoid, softmax, exp) is applied with standard
operators. The input is the matrix of the model's features (integer codes for
categorical features, NaN for missing values; codes outside the training range
should also be NaN). Classifiers output class probabilities in the order of
``classes_``; boosters also output ``raw`` scores. Isolation forests output
``score_samples`` as ``prediction`` (the summed path lengths go through ``Mul``,
``Pow`` and ``Neg``) and ``decision_function``. Boosters with categorical target
statistics get a preprocessing graph: each statistic is a ``Gather`` from a
lookup table indexed by the category code (missing and unseen codes take the
prior entry), as in the native model.

Models ONNX cannot represent exactly raise ``NotImplementedError``: extended,
generalized and SCiForest isolation forests, density models, embeddings,
probabilistic regression, encoders, boosters with categorical combinations
(by default, boosters with two or more features of over 16 categories combine
them: fit with ``cat_combinations=1`` to export), models with geographic or
text features, and models whose features are encoded in Python (string
categories). In JavaScript, use ``model.toOnnx()``.
