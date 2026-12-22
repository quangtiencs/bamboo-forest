Persistence
===========

Models are stored in Bamboo's native binary format: little-endian, versioned,
checksummed (FNV-1a), with a metadata string in which each binding keeps what it
needs (class labels, category vocabularies, parameters). The same file is
readable from Python, Node.js and browsers.

.. doctest::

   >>> import os, tempfile
   >>> X = np.arange(20.0).reshape(10, 2); y = np.arange(10.0)
   >>> reg = bamboo.RandomForestRegressor(n_estimators=5).fit(X, y)
   >>> path = os.path.join(tempfile.mkdtemp(), "model.bamboo")
   >>> reg.save(path)
   >>> bool(np.all(bamboo.load(path).predict(X) == reg.predict(X)))
   True

``pickle`` works too (it embeds the same bytes). Corrupted or truncated files
are rejected instead of producing a wrong model.

ONNX export is planned for models that map exactly onto
``ai.onnx.ml.TreeEnsemble`` (see :doc:`../design/decisions`).
