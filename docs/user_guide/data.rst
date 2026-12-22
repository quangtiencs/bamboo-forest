Data
====

Inputs
------

Every estimator accepts:

* a 2-D numpy array (C or Fortran order, ``float32``, ``float64``, ``int32``,
  ``int64``, ``uint8`` or ``bool``);
* a pandas DataFrame;
* a polars DataFrame;
* a mapping ``{name: array}``.

``fit(X, y)`` takes the target as an array, or as the **name of a column** of
``X`` (which is then excluded from the features). At prediction time, columns of
named inputs are matched by name, so their order may change.

Zero copy
---------

The core reads features through *strided views* of the caller's memory: column
``j`` of a C-ordered matrix is read with stride ``n_columns``, a DataFrame column
with stride 1. Supported numeric columns are therefore never copied before
training; the first copy is the compact binned matrix (``uint8``/``uint16`` per
value). Other dtypes (``int16``, nullable pandas dtypes, ...) are converted once.

.. doctest::

   >>> from bamboo._data import infer_schema, to_core_columns
   >>> X = np.random.default_rng(0).normal(size=(5, 3))
   >>> cols = to_core_columns(X, infer_schema(X))
   >>> all(np.shares_memory(c[2], X) for c in cols)
   True

Feature types
-------------

Numerical
   Ordered values. ``NaN`` is *missing*: it gets its own bin and every split
   learns which side missing values go to.

Categorical
   Detected automatically for strings, pandas ``category`` and polars
   ``Categorical``/``Enum`` columns, or forced with ``categorical_features``
   (integer columns are then used as category codes, negative = missing;
   numeric values that cannot be codes, i.e. fractions, infinities or ids from
   2\ :sup:`24` up, are treated as labels).
   Categories unseen during training are treated as missing.

Vector
   A 2-D array in a mapping (``{"embedding": E}``), a polars ``Array`` column or a
   pandas column of arrays is expanded into one numerical feature per dimension
   (``embedding[0]``, ``embedding[1]``, ...). From a mapping, each dimension is a
   zero-copy view.

Text
   Columns listed in ``text_features`` are tokenised (lower case, ``\w+`` words).
   The up to 1000 tokens found in at least two training rows become 0/1 features
   ``column:token`` ("the text contains *token*"), which is the single-token form of
   YDF's categorical-set splits. The vocabulary is saved with the model; unseen
   tokens are ignored at prediction time.

   .. doctest::

      >>> data = {"title": np.array(["cheap pills", "team meeting", "cheap watches",
      ...                            "meeting notes"] * 10, dtype=object)}
      >>> spam = np.array([1, 0, 1, 0] * 10)
      >>> clf = bamboo.RandomForestClassifier(n_estimators=10, text_features=["title"])
      >>> clf.fit(data, spam).predict({"title": np.array(["CHEAP stuff"], dtype=object)})
      array([1])
