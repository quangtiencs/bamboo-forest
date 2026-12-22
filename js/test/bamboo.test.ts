import assert from "node:assert/strict";
import { before, test } from "node:test";

import {
  type Bamboo,
  BambooError,
  BoostRegressor,
  IsolationForest,
  loadBamboo,
  RandomForestClassifier,
} from "../src/index.ts";

let bb: Bamboo;

before(async () => {
  bb = await loadBamboo();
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
  const onnx = loaded.toOnnx();
  assert.ok(onnx.length > 100);
  loaded.free();
  assert.throws(() => loaded.predict(x), BambooError);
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
  assert.throws(() => m.predict(probe, "cdf"), BambooError);
  m.free();
});

test("isolation forest flags an outlier", () => {
  const r = lcg(5);
  const x: number[][] = Array.from({ length: 300 }, () => [r(), r()]);
  x.push([10, 10]);
  const iso = new IsolationForest(bb, { contamination: 0.01 }).fit(x);
  const s = iso.scoreSamples(x);
  assert.equal(s.indexOf(Math.min(...s)), 300);
  assert.throws(() => iso.core.toOnnx(), /ONNX export is not available/);
  assert.equal(iso.predict([[10, 10]])[0], -1);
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
