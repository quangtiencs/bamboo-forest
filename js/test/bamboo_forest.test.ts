import assert from "node:assert/strict";
import { before, test } from "node:test";

import {
  type BambooForest,
  BambooForestError,
  BoostClassifier,
  BoostRanker,
  BoostRegressor,
  type FeaturePipeline,
  IsolationForest,
  loadBambooForest,
  RandomForestClassifier,
} from "../src/index.ts";

let bb: BambooForest;

before(async () => {
  bb = await loadBambooForest();
});

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function xor(n: number, seed: number): [number[][], string[]] {
  const r = lcg(seed);
  const x: number[][] = [];
  const y: string[] = [];
  for (let i = 0; i < n; i++) {
    const a = r();
    const b = r();
    x.push([a, b, r()]);
    y.push(a > 0.5 !== b > 0.5 ? "pos" : "neg");
  }
  return [x, y];
}

test("random forest classifies xor", () => {
  const [x, y] = xor(1000, 1);
  const clf = new RandomForestClassifier<string>(bb, { n_trees: 30 }).fit(x, y);
  assert.deepEqual(clf.classes, ["neg", "pos"]);
  const [xt, yt] = xor(300, 2);
  const pred = clf.predict(xt);
  const acc = pred.filter((p, i) => p === yt[i]).length / yt.length;
  assert.ok(acc > 0.9, `accuracy ${acc}`);
  const proba = clf.predictProba(xt);
  assert.ok(Math.abs((proba[0]?.[0] ?? 0) + (proba[0]?.[1] ?? 0) - 1) < 1e-12);
});

test("boosting regression and binary round trip", () => {
  const r = lcg(3);
  const x: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < 500; i++) {
    const a = r();
    x.push([a, r()]);
    y.push(3 * a + 0.01 * r());
  }
  const reg = new BoostRegressor(bb, { n_iter: 100 }).fit(x, y);
  const p = reg.predict(x);
  const mse = p.reduce((s, v, i) => s + (v - (y[i] ?? 0)) ** 2, 0) / y.length;
  assert.ok(mse < 0.01, `mse ${mse}`);
  const bytes = reg.core.toBytes('{"origin":"js"}');
  const loaded = bb.load(bytes);
  assert.equal(loaded.metadata(), '{"origin":"js"}');
  assert.deepEqual(loaded.predict(x).values, reg.core.predict(x).values);
  assert.equal(loaded.summary().kind, "boost");
  // SHAP values: n x (features + 1), each row adding up to the raw score.
  const shap = loaded.predict(x, "shap");
  assert.equal(shap.nCols, 3);
  const raw = loaded.predict(x, "raw").values;
  for (let i = 0; i < x.length; i++) {
    const row = shap.values.subarray(3 * i, 3 * i + 3);
    const total = row.reduce((s, v) => s + v, 0);
    assert.ok(Math.abs(total - (raw[i] ?? 0)) < 1e-9);
  }
  // The values of the model's features, as the SHAP values explain them.
  const features = loaded.predict(x.slice(0, 3), "features");
  assert.equal(features.nCols, 2);
  assert.deepEqual(Array.from(features.values), x.slice(0, 3).flat());
  // Interventional SHAP against a background, and proximities.
  const bg = x.slice(0, 20);
  const inter = loaded.predictPair(x.slice(0, 10), bg, "shap_interventional");
  assert.equal(inter.nCols, 3);
  const rawBg = loaded.predict(bg, "raw").values;
  const meanBg = rawBg.reduce((s, v) => s + v, 0) / rawBg.length;
  for (let i = 0; i < 10; i++) {
    const row = inter.values.subarray(3 * i, 3 * i + 3);
    assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - (raw[i] ?? 0)) < 1e-9);
    assert.ok(Math.abs((row[2] ?? 0) - meanBg) < 1e-9);
  }
  const prox = loaded.predictPair(x.slice(0, 5), x.slice(0, 5), "proximity");
  assert.equal(prox.nCols, 5);
  for (let i = 0; i < 5; i++) assert.equal(prox.values[6 * i], 1);
  const cols = loaded.predict(x.slice(0, 5), "leaf_columns");
  assert.equal(cols.nCols, loaded.summary().n_trees);
  assert.ok(Math.max(...cols.values) < Number(loaded.summary().n_leaves));
  assert.throws(() => loaded.predictPair(x, [[1]], "proximity"), BambooForestError);
  // Out-of-bag proximities need a bagged random forest.
  assert.throws(() => loaded.predictPair(x, x.slice(0, 5), "proximity_oob"), BambooForestError);
  const onnx = loaded.toOnnx();
  assert.ok(onnx.length > 100);
  loaded.free();
  assert.throws(() => loaded.predict(x), BambooForestError);
});

test("ranker orders rows within query groups", () => {
  const r = lcg(11);
  const x: number[][] = [];
  const y: number[] = [];
  const group: string[] = [];
  for (let i = 0; i < 1200; i++) {
    const a = r();
    x.push([a, r()]);
    y.push(Math.min(3, Math.floor(4 * a)));
    group.push(`q${i % 60}`); // rows of a group need not be contiguous
  }
  const ranker = new BoostRanker(bb, { loss: "lambdarank", n_iter: 30 }).fit(x, y, group);
  const s = ranker.predict(x);
  // Within each group, scores follow the relevance on almost every pair.
  let agree = 0;
  let pairs = 0;
  for (let i = 0; i < 300; i++)
    for (let j = i + 60; j < 300; j += 60)
      if ((y[i] ?? 0) !== (y[j] ?? 0)) {
        pairs++;
        if ((s[i] ?? 0) - (s[j] ?? 0) > 0 === (y[i] ?? 0) > (y[j] ?? 0)) agree++;
      }
  assert.ok(agree / pairs > 0.95, `${agree} / ${pairs}`);
  assert.equal(ranker.core.summary().kind, "rank");
  assert.throws(() => bb.fit("rank", x, { y }), /group/);
  for (const missing of [Number.NaN, null, undefined]) {
    const bad: unknown[] = [...group];
    bad[7] = missing;
    assert.throws(
      () => new BoostRanker(bb, { n_iter: 2 }).fit(x, y, bad as string[]),
      /missing values \(row 7\)/,
    );
  }
});

test("probabilistic regression quantiles and cdf", () => {
  const r = lcg(5);
  const x: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < 400; i++) {
    const a = r();
    x.push([a]);
    y.push(1 + 2 * a + (r() - 0.5));
  }
  const m = bb.fit("probreg", x, { y, params: { distribution: "normal", n_iter: 50 } });
  const probe = x.slice(0, 5);
  const median = m.predict(probe, "quantile", [0.5, 0.5, 0.5, 0.5, 0.5]).values;
  const mean = m.predict(probe, "predict").values;
  for (let i = 0; i < 5; i++) assert.ok(Math.abs((median[i] ?? 0) - (mean[i] ?? 0)) < 1e-9);
  const q9 = m.predict(probe, "quantile", new Float64Array(5).fill(0.9)).values;
  const cdf = m.predict(probe, "cdf", q9).values;
  for (const c of cdf) assert.ok(Math.abs(c - 0.9) < 1e-9);
  assert.throws(() => m.predict(probe, "cdf"), BambooForestError);
  m.free();
});

test("censored survival times and the target encoder", () => {
  const r = lcg(7);
  const x: number[][] = [];
  const y: number[] = [];
  const censored: boolean[] = [];
  for (let i = 0; i < 2000; i++) {
    const event = -2 * Math.log(1 - r()); // exponential, mean 2
    const end = -2 * Math.log(1 - r());
    x.push([r()]);
    y.push(Math.min(event, end));
    censored.push(event > end);
  }
  const params = { distribution: "exponential", n_iter: 30 };
  const fit = bb.fit("probreg", x, { y, censored, params });
  const naive = bb.fit("probreg", x, { y, params });
  const mean = (m: typeof fit) => m.predict([[0.5]], "predict").values[0] ?? 0;
  assert.ok(Math.abs(mean(fit) - 2) < 0.3, `censored mean ${mean(fit)}`);
  assert.ok(mean(naive) < 1.3, `naive mean ${mean(naive)}`);
  assert.throws(() => bb.fit("forest", x, { y, censored }), BambooForestError);
  const yUpper = y.map((v, i) => (censored[i] ? Number.POSITIVE_INFINITY : v));
  const viaUpper = bb.fit("probreg", x, { y, yUpper, params });
  assert.equal(mean(viaUpper), mean(fit));
  assert.throws(() => bb.fit("probreg", x, { y, censored, yUpper, params }), BambooForestError);
  viaUpper.free();
  fit.free();
  naive.free();

  const codes = Array.from({ length: 300 }, (_, i) => [i % 3]);
  const target = codes.map(([c]) => (c ?? 0) * 10);
  const enc = bb.fit("target_encoder", codes, { y: target, categorical: { 0: 3 } });
  const full = enc.predict([[0], [1], [2]], "transform").values;
  assert.ok(Math.abs((full[2] ?? 0) - 20) < 0.2 && (full[0] ?? 1) < 0.2);
  enc.free();
});

test("isolation forest flags an outlier", () => {
  const r = lcg(5);
  const x: number[][] = Array.from({ length: 300 }, () => [r(), r()]);
  x.push([10, 10]);
  const iso = new IsolationForest(bb, { contamination: 0.01 }).fit(x);
  const s = iso.scoreSamples(x);
  assert.equal(s.indexOf(Math.min(...s)), 300);
  assert.ok(iso.core.toOnnx().length > 0);
  const extended = bb.fit("isolation", x, { params: { method: "extended", n_trees: 5 } });
  assert.throws(() => extended.toOnnx(), /ONNX export is not available/);
  extended.free();
  assert.equal(iso.predict([[10, 10]])[0], -1);
});

test("adversarial random forest densities", () => {
  const r = lcg(11);
  const x: number[][] = Array.from({ length: 400 }, () => {
    const a = r();
    return [a, a + 0.1 * r()];
  });
  const arf = bb.fit("arf", x, { params: { n_trees: 10 } });
  const near = arf.predict([[0.5, 0.55]], "log_density").values[0] ?? Number.NaN;
  const far = arf.predict([[0.5, -0.5]], "log_density").values[0] ?? Number.NaN;
  assert.ok(near > far, `${near} > ${far}`);
  assert.throws(() => arf.toOnnx(), /ONNX export is not available/);
  arf.free();
});

test("causal and survival forests", () => {
  const r = lcg(13);
  const x: number[][] = [];
  const y: number[] = [];
  const treatment: number[] = [];
  for (let i = 0; i < 800; i++) {
    const a = r();
    const w = r() < 0.5 ? 1 : 0;
    x.push([a, r()]);
    treatment.push(w);
    y.push(w * (a > 0.5 ? 2 : 0) + 0.1 * r());
  }
  const cf = bb.fit("causal", x, { y, treatment, params: { n_trees: 50 } });
  const effect = cf.predict(
    [
      [0.2, 0.5],
      [0.8, 0.5],
    ],
    "variance",
  );
  assert.equal(effect.nCols, 2);
  assert.ok((effect.values[2] ?? 0) - (effect.values[0] ?? 0) > 1);
  assert.ok((effect.values[1] ?? -1) > 0);
  assert.throws(() => bb.fit("causal", x, { y, treatment: [1, 0] }), /treatment/);
  assert.throws(() => bb.fit("causal", x, { y }), /needs treatment/);
  assert.throws(() => bb.fit("forest", x, { y, treatment }), /for causal forests/);
  cf.free();

  const durations = x.map(([a]) => 1 + 3 * (a ?? 0));
  const censored = durations.map((_, i) => i % 4 === 0);
  const sf = bb.fit("survival", x, { y: durations, censored, params: { n_trees: 20 } });
  const curves = sf.predict(
    [
      [0.1, 0.5],
      [0.9, 0.5],
    ],
    "survival",
    [0, 2, 5],
  );
  assert.equal(curves.nCols, 3);
  assert.equal(curves.values[0], 1);
  assert.ok((curves.values[1] ?? 1) < (curves.values[4] ?? 0));
  assert.throws(() => sf.toOnnx(), /ONNX export is not available/);
  sf.free();
});

test("categorical columns and errors", () => {
  const r = lcg(7);
  const x: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < 600; i++) {
    const c = Math.floor(r() * 6);
    x.push([c, r()]);
    y.push(c % 2);
  }
  const clf = new RandomForestClassifier(bb, { n_trees: 20 }, { 0: 6 }).fit(x, y);
  assert.deepEqual(
    clf.predict([
      [1, 0.5],
      [2, 0.5],
    ]),
    [1, 0],
  );
  assert.throws(() => bb.fit("forest", x, { y, params: { bogus: 1 } }), /bogus/);
  assert.ok(bb.paramNames("boost").includes("learning_rate"));
});

test("geographic features from lat / lng columns", () => {
  const r = lcg(11);
  const x: number[][] = [];
  const y: string[] = [];
  for (let i = 0; i < 800; i++) {
    const lat = 10 + r();
    const lng = 106 + r();
    x.push([lat, lng]);
    y.push(lat - 10 > lng - 106 ? "upper" : "lower");
  }
  const pipeline: FeaturePipeline = {
    geo: {
      points: [{ name: "home", lat: 0, lng: 1 }],
      layers: [
        {
          name: "district",
          calcer: "region",
          ids: { property: "code" },
          geometries: {
            type: "FeatureCollection",
            features: [
              {
                type: "Feature",
                properties: { code: "upper" },
                geometry: {
                  type: "Polygon",
                  coordinates: [
                    [
                      [106, 10],
                      [107, 11],
                      [106, 11],
                      [106, 10],
                    ],
                  ],
                },
              },
              {
                type: "Feature",
                properties: { code: "lower" },
                geometry: {
                  type: "Polygon",
                  coordinates: [
                    [
                      [106, 10],
                      [107, 10],
                      [107, 11],
                      [106, 10],
                    ],
                  ],
                },
              },
            ],
          },
        },
        { name: "river", calcer: "distance", geometries: ["LINESTRING (106 10, 107 11)"] },
        {
          name: "bank",
          calcer: ["nearest", "distance"],
          max_distance: 30000,
          ids: ["west", "east"],
          geometries: ["LINESTRING (106 10, 106 11)", "LINESTRING (107 10, 107 11)"],
        },
      ],
    },
  };
  const clf = new BoostClassifier<string>(bb, { n_iter: 30 }, undefined, pipeline).fit(x, y);
  const pred = clf.predict(x);
  const acc = pred.filter((p, i) => p === y[i]).length / y.length;
  assert.ok(acc > 0.99, `accuracy ${acc}`);
  const summary = clf.core.summary();
  assert.deepEqual(summary.feature_names, [
    "f0",
    "f1",
    "home:district",
    "home:river",
    "home:bank",
    "home:bank:distance",
  ]);
  assert.equal(summary.n_input_features, 2);
  const back = bb.load(clf.core.toBytes());
  assert.deepEqual(back.predict(x).values, clf.core.predict(x).values);
  assert.throws(() => back.toOnnx(), /feature pipeline/);
  assert.throws(() => back.predict([[106.5, 10.5]]), /swapped/);
  assert.throws(
    () => bb.fit("forest", x, { y: x.map(() => 0), pipeline: { geo: { points: [], layers: [] } } }),
    /no point/,
  );
});

test("text columns through the core pipeline", () => {
  const words = ["cheap pills", "team meeting", "cheap watches", "meeting notes", null];
  const n = 200;
  const msg = Array.from({ length: n }, (_, i) => words[i % 5] ?? null);
  const x = Array.from({ length: n }, (_, i) => [i % 7]);
  const y = msg.map((m) => (m?.includes("cheap") ? "spam" : "ham"));
  const pipeline: FeaturePipeline = { text: { columns: [{ name: "msg", column: 0 }] } };
  const clf = new RandomForestClassifier<string>(bb, { n_trees: 10 }, undefined, pipeline).fit(
    { x, texts: [msg] },
    y,
  );
  assert.deepEqual(clf.core.summary().feature_names, [
    "f0",
    "msg:cheap",
    "msg:meeting",
    "msg:notes",
    "msg:pills",
    "msg:team",
    "msg:watches",
  ]);
  assert.deepEqual(clf.predict({ x: [[3], [3]], texts: [["CHEAP stuff", "unknown"]] }), [
    "spam",
    "ham",
  ]);
  const back = bb.load(clf.core.toBytes());
  assert.deepEqual(
    back.predict({ x, texts: [msg] }).values,
    clf.core.predict({ x, texts: [msg] }).values,
  );
  const prox = back.predictPair(
    { x, texts: [msg] },
    { x: [[0]], texts: [["cheap pills"]] },
    "proximity",
  );
  assert.equal(prox.nCols, 1);
  assert.throws(() => back.predict(x), /text columns/);
});
