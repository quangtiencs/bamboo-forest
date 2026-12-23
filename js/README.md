# bamboo_forest

Tree ensembles for Node.js (>= 22.6) and browsers: the Rust core of Bamboo Forest
compiled to WebAssembly, with zero runtime dependencies. Train here, or load models
saved by the Python package `bamboo_forest`: predictions are identical.

```bash
npm install bamboo_forest
```

```ts
import { readFileSync } from "node:fs";
import { loadBambooForest, RandomForestClassifier } from "bamboo_forest";

const bb = await loadBambooForest();
const clf = new RandomForestClassifier(bb, { n_trees: 100 }).fit(X, labels);
const proba = clf.predictProba(X);

const model = bb.load(readFileSync("model.bamboo_forest")); // saved from Python
const pred = model.predict(rows).values;
```

Source and documentation: https://github.com/quangtiencs/bamboo-forest
(Apache License 2.0).
