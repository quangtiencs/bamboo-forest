Data
====

Inputs
------

Every estimator accepts:

* a 2-D numpy array (C or Fortran order, ``float32``, ``float64``, ``int32``,
  ``int64``, ``uint8`` or ``bool``);
* a pandas DataFrame;
* a polars DataFrame;
* a mapping ``{name: array}``;
* any table implementing the `Arrow PyCapsule interface
  <https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html>`_
  (``__arrow_c_stream__`` or ``__arrow_c_array__``): a pyarrow ``Table`` or
  ``RecordBatch``, ... No Arrow library is
  needed: the extension reads the C data interface itself.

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

Arrow columns of type ``double``, ``float``, ``int64``, ``int32`` or ``uint8``
without nulls, and fixed-size lists of ``double`` / ``float`` (vector features),
are read in place when the table has a single chunk; other numbers, booleans,
nulls (NaN) and chunked columns are converted once. Strings (``utf8``,
``large_utf8``, ``utf8_view``) and dictionary-encoded strings are categorical, or
text with ``text_features``; other types (dates, nested lists, ...) raise an error
naming the column, to be cast first. A one-shot stream (such as a
``RecordBatchReader``) can only be read once: pass a table.

.. doctest::

   >>> from bamboo_forest._data import infer_schema, to_core_columns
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
   Columns listed in ``text_features`` are passed to the core as text and
   tokenised there (a token is a run of Unicode letters, digits or ``_``,
   lower-cased). Per column, the ``text_processing["max_tokens"]`` (1000) tokens
   found in at least ``text_processing["min_count"]`` (2) training rows become 0/1
   features ``column:token`` ("the text contains *token*"). They come after the other features. The
   vocabulary is saved with the model; unseen tokens are ignored and missing
   texts contain no token. Because the core tokenises, a model fitted in Python
   predicts in JavaScript from the raw texts. With ``text_processing["ngrams"] = n``
   the terms are the word n-grams of up to *n* consecutive tokens (feature
   ``review:not good``), which lets a tree split on phrases whose words alone say
   little.

   .. doctest::

      >>> data = {"title": np.array(["cheap pills", "team meeting", "cheap watches",
      ...                            "meeting notes"] * 10, dtype=object)}
      >>> spam = np.array([1, 0, 1, 0] * 10)
      >>> clf = bamboo_forest.RandomForestClassifier(n_estimators=10, text_features=["title"])
      >>> clf.fit(data, spam).predict({"title": np.array(["CHEAP stuff"], dtype=object)})
      array([1])

Feature names
   ``feature_names_in_`` holds the input columns (named inputs only), and
   ``feature_names_`` the model's features, the order of
   ``feature_importances_`` and of the columns of ``shap_values``: numerical and
   categorical columns, vector dimensions, then text and geographic features.

   .. doctest::

      >>> clf.feature_names_in_.tolist(), clf.feature_names_.tolist()
      (['title'], ['title:cheap', 'title:meeting', 'title:notes', 'title:pills', 'title:team', 'title:watches'])

.. _geographic-features:

Geographic features
-------------------

Points, given as a latitude and a longitude column or as a point-geometry column,
can be matched against *layers* of reference geometries. The configuration
follows CatBoost's ``text_features`` / ``text_processing``: ``geo_features``
names the points, ``geo_processing`` holds the layers.

.. doctest::

   >>> rng = np.random.default_rng(0)
   >>> X = {"lat": 10 + rng.random(500), "lng": 106 + rng.random(500)}
   >>> y = (X["lat"] - 10 > X["lng"] - 106).astype(int)
   >>> layers = {"layers": [
   ...     {"name": "district", "calcer": "region", "ids": ["upper", "lower"],
   ...      "geometries": ["POLYGON ((106 10, 107 11, 106 11, 106 10))",
   ...                     "POLYGON ((106 10, 107 10, 107 11, 106 10))"]},
   ...     {"name": "river", "calcer": "distance",
   ...      "geometries": [{"type": "LineString", "coordinates": [[106, 10], [107, 11]]}]},
   ... ]}
   >>> clf = bamboo_forest.BoostClassifier(n_estimators=20, geo_features={"home": ("lat", "lng")},
   ...                              geo_processing=layers).fit(X, y)
   >>> clf.score(X, y) > 0.99
   True
   >>> clf.shap_values(X).shape  # lat, lng, home:district, home:river, expected value
   (500, 5)

Points
   ``geo_features`` lists ``(lat, lng)`` pairs of numerical columns or
   point-geometry columns (shapely points or any object with
   ``__geo_interface__``, WKB bytes, WKT / hex WKB / GeoJSON strings, GeoJSON
   mappings), by name or index; a dict gives the points names. A geometry column
   ``geom`` becomes the numerical features ``geom:lat`` and ``geom:lng``; a pair is
   named ``lat_lng``. The coordinates stay features themselves.

Layers
   Each layer of ``geo_processing["layers"]`` has a ``name``, a ``calcer`` and
   ``geometries``: a list (shapely objects, WKB, WKT / GeoJSON strings, GeoJSON
   mappings), a GeoSeries / GeoDataFrame or a GeoJSON ``FeatureCollection``.
   ``ids`` labels the geometries: a list, or the column / property holding them.
   Every point gets the derived features of every layer, appended after the
   input columns:

   * ``calcer="region"`` with ``mode="first"`` (default): ``point:layer``, a
     categorical feature holding the region of the first polygon (in layer order)
     that contains the point; outside every polygon it is missing. Several
     geometries may share an id: the regions are the distinct ids.
   * ``calcer="region"`` with ``mode="all"``: one 0/1 feature
     ``point:layer=region`` per region, for overlapping polygons.
   * ``calcer="nearest"``: ``point:layer``, a categorical feature holding the
     region of the nearest geometry of the layer (points, lines or polygons; the
     first one in layer order on ties, the first containing polygon inside
     polygons). Beyond ``max_distance`` (optional, same unit as distances) it is
     missing, so that a point far from every road is not given the id of a road
     it has nothing to do with.
   * ``calcer="distance"``: ``point:layer``, the distance to the nearest geometry
     of the layer (points, lines or polygons; zero inside a polygon).

   ``nearest`` tells *which* geometry is close (this motorway, that metro line),
   ``distance`` *how* close (it generalises across geometries: "within 200 m of
   any road"). ``calcer`` may list several distinct calcers to get both from one
   layer: the first names its feature ``point:layer``, the others
   ``point:layer:calcer``. The geometries are then stored once in the model, and
   one nearest-geometry search per point serves ``nearest`` and ``distance``;
   prefer it to two layers holding the same geometries, which store them twice.

   .. doctest::

      >>> roads = ["LINESTRING (106 10.2, 107 10.2)", "LINESTRING (106 10.8, 107 10.8)"]
      >>> road_layers = {"layers": [
      ...     {"name": "road", "calcer": ["nearest", "distance"], "max_distance": 15_000,
      ...      "ids": ["south", "north"], "geometries": roads},
      ... ]}
      >>> reg = bamboo_forest.RandomForestRegressor(n_estimators=5, geo_features=[("lat", "lng")],
      ...                                    geo_processing=road_layers).fit(X, X["lat"])
      >>> reg.feature_names_.tolist()
      ['lat', 'lng', 'lat_lng:road', 'lat_lng:road:distance']

Coordinates
   ``geo_processing["crs"]`` is ``"wgs84"`` (default: degrees, distances in metres
   on the sphere) or ``"planar"`` (projected coordinates, Euclidean distances in
   their unit). With ``"wgs84"``, a latitude outside [-90, 90] is an error
   (usually swapped columns). Missing coordinates give missing derived features.

The derived features are computed by the core, which stores the layers in the
model file: a loaded model, in Python or JavaScript, predicts from the raw
coordinates alone. The parameters saved with the model omit the geometries, so
refitting a loaded model needs ``geo_processing`` again. See
:doc:`../algorithms/geo` for the algorithms.

Evaluate a geographic model by regions. A random split puts every test row
next to training rows, where even raw coordinates interpolate well; a model
used in places without training data does worse, and features that only
re-encode the coordinates (fine cells, many small regions) can make it worse
still. Group the rows by region (e.g. squares of one degree) and use a
grouped cross-validation such as scikit-learn's ``GroupKFold``: layers that
bring outside information, such as the distance to a coastline, should help
on held-out regions too. The example
:ref:`sphx_glr_auto_examples_applications_plot_california_housing.py` does
both.
