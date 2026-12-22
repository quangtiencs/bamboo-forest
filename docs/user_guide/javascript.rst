JavaScript / TypeScript
=======================

The ``js/`` package wraps the WebAssembly build of the core. It has no runtime
dependencies and runs in Node.js (>= 22.6) and browsers.

.. code-block:: ts

   import { loadBamboo, RandomForestClassifier } from "@bamboo-ml/bamboo";

   const bb = await loadBamboo();                 // bundled bamboo.wasm
   const clf = new RandomForestClassifier<string>(bb, { n_trees: 100 })
     .fit(rows, labels);                          // rows: number[][]
   const proba = clf.predictProba(rows);

   const bytes = clf.core.toBytes();              // same format as Python
   const again = bb.load(bytes);

Parameters use the core names (``n_trees``, ``n_iter``, ``max_depth``...); see
:doc:`../api/parameters`. Integer-coded categorical columns are declared with a
``{columnIndex: cardinality}`` map.

``make test-interop`` saves a model from Python and checks that JavaScript
reproduces its predictions exactly.
