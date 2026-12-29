JavaScript / TypeScript
=======================

The ``js/`` package wraps the WebAssembly build of the core. It has no runtime
dependencies and runs in Node.js (>= 22.6) and browsers.

.. code-block:: ts

   import { loadBambooForest, RandomForestClassifier } from "bamboo_forest";

   const bb = await loadBambooForest();                 // bundled bamboo_forest.wasm
   const clf = new RandomForestClassifier<string>(bb, { n_trees: 100 })
     .fit(rows, labels);                          // rows: number[][]
   const proba = clf.predictProba(rows);

   const bytes = clf.core.toBytes();              // same format as Python
   const again = bb.load(bytes);

Parameters use the core names (``n_trees``, ``n_iter``, ``max_depth``...); see
:doc:`../api/parameters`. Integer-coded categorical columns are declared with a
``{columnIndex: cardinality}`` map.

Every model exposes the core's prediction views through
``model.predict(x, view, y?)``. For example ``"shap"`` gives SHAP values, and the
probabilistic-regression views ``"quantile"`` and ``"cdf"`` take one level or
outcome per row:

.. code-block:: ts

   const m = bb.fit("probreg", rows, { y, params: { distribution: "gamma" } });
   const p90 = m.predict(rows, "quantile", new Float64Array(rows.length).fill(0.9));
   const shap = bb.load(bytesFromPython).predict(rows, "shap");

``fit`` options mirror Python: ``y``, ``sampleWeight``, ``categorical``,
``censored`` (right-censoring flags, for ``"probreg"`` and ``"survival"``),
``yUpper`` (interval-censoring upper bounds, ``"probreg"`` only) and
``treatment`` (``"causal"`` only, which requires it). A causal forest gives its
effects through ``"predict"`` and their variance through ``"variance"``; a
survival forest gives ``"survival"`` and ``"cumulative_hazard"`` curves at the
times passed as ``y`` (average treatment effects are offered in Python only).
The ``"target_encoder"`` kind gives ordered target statistics through the
``"transform"`` and ``"ordered"`` views.

There is no eval set in JavaScript. Defaults are the core's, so a ``"boost"``
fit chooses its number of trees as in Python (``n_iter: "auto"``: early
stopping on 10% of the rows held out, then a refit on every row; see
:doc:`/algorithms/defaults`) and combines its high-cardinality categorical
features (``cat_combinations: "auto"``), and a ``"forest"`` classifier has
honest leaves.
For ``"probreg"`` they differ: the Python estimator holds out 10% of the rows
(from 500 rows on) and stops early within up to 1000 iterations, while a
JavaScript fit runs the core's 500 iterations on every row. Set ``n_iter`` to
choose.

Text columns go next to the numeric matrix as ``{ x, texts }`` (one array of
strings or ``null`` per column) and are turned into features by a ``text``
pipeline section, as ``text_features`` does in Python:

.. code-block:: ts

   const clf = new RandomForestClassifier(bb, { n_trees: 100 }, undefined, {
     text: { columns: [{ name: "title", column: 0 }], max_tokens: 500 },
   }).fit({ x: rows, texts: [titles] }, labels);
   clf.predict({ x: newRows, texts: [newTitles] });

Geographic features (see :ref:`geographic-features`) use the same specification
as the core, with column indices for the points:

.. code-block:: ts

   const clf = new BoostClassifier(bb, { n_iter: 100 }, undefined, {
     geo: {
       points: [{ name: "home", lat: 0, lng: 1 }],
       layers: [
         { name: "district", calcer: "region", geometries: featureCollection,
           ids: { property: "code" } },
         { name: "road", calcer: "distance", geometries: ["LINESTRING (106.7 10.8, 106.8 10.9)"] },
         { name: "line", calcer: ["nearest", "distance"], max_distance: 2000,
           geometries: metroLines, ids: { property: "line" } },
       ],
     },
   }).fit(rows, labels);

A model trained with geographic features in Python predicts in JavaScript from
the raw columns: the layers are stored in the model.

``make test-interop`` saves a model from Python and checks that JavaScript
reproduces its predictions exactly.
