/**
 * Bamboo Forest for JavaScript / TypeScript: tree ensembles running on the Rust core
 * compiled to WebAssembly. Works in Node.js (>= 22.6) and browsers, with zero
 * runtime dependencies.
 *
 * Parameter names are the core's (see `BambooForest.paramNames(kind)`), identical to
 * the Python package where the Python name is not a scikit-learn alias.
 *
 * @example
 * ```ts
 * import { loadBambooForest, RandomForestClassifier } from "bamboo_forest";
 * const bb = await loadBambooForest();
 * const clf = new RandomForestClassifier(bb, { n_trees: 100 }).fit(X, labels);
 * const proba = clf.predictProba(X);
 * ```
 */

import {
  Arena,
  type BambooForestExports,
  BambooForestError,
  instantiate,
  raiseLastError,
  takeBytes,
  takeString,
  type WasmSource,
} from "./wasm.ts";

export { BambooForestError, type WasmSource } from "./wasm.ts";

/**
 * Model families. A `spectral` embedding is built from a fitted tree model in
 * Python (`ForestSpectralEmbedding`): JavaScript loads it and computes its
 * `transform` view, but cannot fit one. An `arf` (adversarial random forest)
 * gives its `density`, `log_density` and `leaves` views; sampling from it is
 * offered in Python only. A `causal` forest is fitted on `y` and `treatment` and
 * gives the `predict` (effects), `variance` (effects and their variance) and
 * `leaves` views; average effects are offered in Python only. A `survival` forest
 * is fitted on durations `y` with `censored` flags and gives `predict` (restricted
 * mean survival time), `survival` and `cumulative_hazard` (at the times passed as
 * `y` to `predict`) and `leaves`.
 */
export type ModelKind =
  | "forest"
  | "boost"
  | "rank"
  | "isolation"
  | "embedding"
  | "density"
  | "arf"
  | "causal"
  | "survival"
  | "probreg"
  | "target_encoder"
  | "frequency_encoder"
  | "spectral";

/** Scalar parameter values (serialised to JSON for the core). */
export type ParamValue = number | string | boolean | null;
export type Params = Record<string, ParamValue>;

/** Row-major dense matrix, or an array of rows. Missing values are `NaN`. */
export type FeatureMatrix =
  ReadonlyArray<ReadonlyArray<number>> | { data: Float64Array; nRows: number; nCols: number };

/** Text columns, each with one string (or `null` for missing) per row. */
export type TextColumns = ReadonlyArray<ReadonlyArray<string | null>>;

/**
 * Numeric columns `x` plus text columns, which feature pipelines turn into
 * features (see {@link TextFeatures}).
 */
export interface Inputs {
  x: FeatureMatrix;
  texts?: TextColumns;
}

/** Anything accepted as model input. */
export type Input = FeatureMatrix | Inputs;

function isInputs(x: Input): x is Inputs {
  return !Array.isArray(x) && "x" in x;
}

/** Numeric part and text columns (as the JSON the core reads) of an input. */
function unpack(input: Input): [FeatureMatrix, string | undefined] {
  if (!isInputs(input)) return [input, undefined];
  const texts = input.texts;
  return [input.x, texts && texts.length > 0 ? JSON.stringify(texts) : undefined];
}

/** Column index -> number of categories, for integer-coded categorical columns. */
export type Categorical = Readonly<Record<number, number>>;

/** A geometry: a GeoJSON object, or WKT / hex WKB / GeoJSON text. */
export type Geometry = string | Readonly<Record<string, unknown>>;

/** Reference geometries matched against every point of a {@link GeoFeatures}. */
export interface GeoLayer {
  name: string;
  /**
   * `region`: the region of the polygon containing the point (`mode: "first"`, the
   * default: one categorical feature, the first polygon in layer order; `"all"`: one
   * 0/1 feature per region). `nearest`: the region of the nearest geometry (a
   * categorical feature; the first geometry on ties), missing beyond `max_distance`.
   * `distance`: distance to the nearest geometry (metres on the sphere for `wgs84`,
   * zero inside polygons). An array of distinct calcers shares the layer's
   * geometries (stored once): the first names its feature `point:layer`, the others
   * `point:layer:calcer`.
   */
  calcer: GeoCalcer | ReadonlyArray<GeoCalcer>;
  mode?: "first" | "all";
  /** `nearest` only: farthest distance that still names a region (default: none). */
  max_distance?: number | null;
  /** Geometries, or a GeoJSON `FeatureCollection`. */
  geometries: ReadonlyArray<Geometry> | Readonly<Record<string, unknown>>;
  /** Region labels (one per geometry), or the feature property holding them. */
  ids?: ReadonlyArray<string | number> | { property: string } | null;
}

/** How a point is matched against a layer. */
export type GeoCalcer = "region" | "nearest" | "distance";

/** A point: the columns holding its latitude and longitude. */
export interface GeoPoint {
  name: string;
  lat: number;
  lng: number;
}

/**
 * Geographic features computed by the core and stored with the model: one
 * feature `point:layer` per point and layer (`point:layer=region` for `mode: "all"`),
 * appended after the input columns.
 */
export interface GeoFeatures {
  /** `wgs84` (default: longitude / latitude in degrees) or `planar`. */
  crs?: "wgs84" | "planar";
  points: ReadonlyArray<GeoPoint>;
  layers: ReadonlyArray<GeoLayer>;
}

/**
 * Text columns turned into 0/1 token features `name:token` (a token is a run of
 * letters, digits or `_`, lower-cased), appended after the input columns.
 */
export interface TextFeatures {
  /** `column` is the position among the input's text columns. */
  columns: ReadonlyArray<{ name: string; column: number }>;
  /** Vocabulary size per column (default 1000). */
  max_tokens?: number;
  /** Minimum number of training rows containing a term (default 2). */
  min_count?: number;
  /** Longest word n-gram used as a term, 1 to 8 (default 1). */
  ngrams?: number;
}

/** Features derived inside the core (same specification as the Python package). */
export interface FeaturePipeline {
  text?: TextFeatures;
  geo?: GeoFeatures;
}

export interface FitOptions {
  y?: ArrayLike<number>;
  sampleWeight?: ArrayLike<number>;
  /** Treatment of every row (`causal` only): 0/1, or any real values. */
  treatment?: ArrayLike<number>;
  /** Right-censoring flags (`probreg`, `survival`): the outcome only exceeds `y`. */
  censored?: ArrayLike<boolean | number>;
  /**
   * Interval-censoring upper bounds (`probreg` only, not with `censored`): where
   * `yUpper[i] > y[i]` the outcome lies in `(y[i], yUpper[i]]`; `Infinity` is
   * right censoring, `y[i] = -Infinity` (or 0 for durations) left censoring.
   */
  yUpper?: ArrayLike<number>;
  /** Query group of every row (`rank` only): any ids, rows in any order. */
  group?: ArrayLike<number | string>;
  params?: Params;
  categorical?: Categorical;
  /** Derived features, fitted and saved with the model. */
  pipeline?: FeaturePipeline;
}

/** The core's target: `y`, or `y` and `treatment` interleaved (causal forests). */
function target(options: FitOptions): ArrayLike<number> {
  const { y, treatment } = options;
  if (!y || !treatment) return y ?? [];
  if (treatment.length !== y.length) {
    throw new BambooForestError("treatment must have one value per row of y");
  }
  return Float64Array.from({ length: 2 * y.length }, (_, i) =>
    Number(i % 2 === 0 ? y[i / 2] : treatment[(i - 1) / 2]),
  );
}

/** Censoring upper bounds for the core (`Infinity` = right-censored). */
function upperBounds(options: FitOptions, arena: Arena): [number, number] {
  const { y, censored, yUpper } = options;
  if (censored && yUpper) throw new BambooForestError("pass either censored or yUpper, not both");
  if (yUpper) return arena.f64(yUpper);
  if (!censored) return [0, 0];
  if (!y) throw new BambooForestError("censored needs y");
  return arena.f64(
    Array.from(censored, (c, i) => (c ? Number.POSITIVE_INFINITY : (y[i] ?? Number.NaN))),
  );
}

/**
 * Query groups as non-negative integer codes (ids are coded in order of
 * appearance). A missing id (`null`, `undefined`, `NaN`) is an error: it names
 * no group.
 */
function groupCodes(group: ArrayLike<number | string>): Float64Array {
  const codes = new Map<number | string, number>();
  return Float64Array.from(Array.from(group), (g, i) => {
    if (g === null || g === undefined || (typeof g === "number" && Number.isNaN(g))) {
      throw new Error(`group ids have missing values (row ${i}): every row needs a query group`);
    }
    let c = codes.get(g);
    if (c === undefined) {
      c = codes.size;
      codes.set(g, c);
    }
    return c;
  });
}

/** A row-major prediction result. */
export interface Prediction {
  values: Float64Array;
  nRows: number;
  nCols: number;
}

interface Dense {
  data: Float64Array;
  nRows: number;
  nCols: number;
}

function toDense(x: FeatureMatrix): Dense {
  if ("data" in x) {
    if (x.data.length !== x.nRows * x.nCols)
      throw new BambooForestError("data length != nRows * nCols");
    return x;
  }
  const nRows = x.length;
  const nCols = nRows > 0 ? (x[0]?.length ?? 0) : 0;
  const data = new Float64Array(nRows * nCols);
  x.forEach((row, i) => {
    if (row.length !== nCols)
      throw new BambooForestError(`row ${i} has ${row.length} values, expected ${nCols}`);
    data.set(row, i * nCols);
  });
  return { data, nRows, nCols };
}

function columnMeta(
  nCols: number,
  categorical: Categorical | undefined,
): [Uint8Array, Uint32Array] {
  const kinds = new Uint8Array(nCols);
  const cards = new Uint32Array(nCols);
  for (const [k, card] of Object.entries(categorical ?? {})) {
    const j = Number(k);
    if (!Number.isInteger(j) || j < 0 || j >= nCols)
      throw new BambooForestError(`invalid categorical column ${k}`);
    kinds[j] = 1;
    cards[j] = card;
  }
  return [kinds, cards];
}

const registry =
  typeof FinalizationRegistry !== "undefined"
    ? new FinalizationRegistry<{ wasm: BambooForestExports; handle: number }>(({ wasm, handle }) =>
        wasm.bb_free_model(handle),
      )
    : undefined;

/** A fitted model living in WebAssembly memory. */
export class Model {
  private handle: number;
  private readonly wasm: BambooForestExports;
  readonly categorical: Categorical | undefined;

  constructor(wasm: BambooForestExports, handle: number, categorical?: Categorical) {
    this.wasm = wasm;
    this.handle = handle;
    this.categorical = categorical;
    registry?.register(this, { wasm, handle }, this);
  }

  private live(): number {
    if (this.handle === 0) throw new BambooForestError("model was freed");
    return this.handle;
  }

  /**
   * Compute a prediction view (`predict`, `raw`, `leaves`, `score_samples`, ...).
   * `shap` gives exact SHAP values of the raw output: `nCols = (features + 1) * outputs`,
   * the last feature slot holding the expected value. `y` (one value per row) feeds
   * the probabilistic-regression views `nll`, `crps` and `cdf` (outcomes) and `quantile`
   * (levels in [0, 1]). `leaf_columns` gives the global one-hot column of the leaf
   * reached in every tree (`summary().n_leaves` columns in all).
   */
  predict(input: Input, view = "predict", y?: ArrayLike<number>): Prediction {
    const [x, texts] = unpack(input);
    const d = toDense(x);
    const [kinds, cards] = columnMeta(d.nCols, this.categorical);
    const arena = new Arena(this.wasm);
    try {
      const [xp] = arena.f64(d.data);
      const [vp, vl] = arena.str(view);
      const [yp, yl] = y ? arena.f64(y) : [0, 0];
      const [tp, tl] = texts ? arena.str(texts) : [0, 0];
      const out = arena.slot();
      const ptr = this.wasm.bb_predict(
        this.live(),
        vp,
        vl,
        xp,
        d.nRows,
        d.nCols,
        arena.u8(kinds),
        arena.u32(cards),
        yp,
        yl,
        tp,
        tl,
        out,
      );
      if (ptr === 0) raiseLastError(this.wasm);
      const nCols = arena.readSlot(out);
      const len = d.nRows * nCols;
      const values = new Float64Array(this.wasm.memory.buffer, ptr, len).slice();
      this.wasm.bb_free(ptr, len * 8);
      return { values, nRows: d.nRows, nCols };
    } finally {
      arena.release();
    }
  }

  /**
   * Compute a view of two matrices with the same columns: `proximity` (the fraction
   * of trees in which a row of `x` and a row of `z` share a leaf; `nCols = z` rows)
   * or `shap_interventional` (SHAP values of `x` with `z` as the background, laid
   * out like `shap`). `proximity_oob` (random forests trained on a subsample of rows)
   * takes the training rows as `x`, in order, and counts only the trees where the
   * row of `x` was out of bag.
   */
  predictPair(
    xInput: Input,
    zInput: Input,
    view: "proximity" | "proximity_oob" | "shap_interventional",
  ): Prediction {
    const [x, xTexts] = unpack(xInput);
    const [z, zTexts] = unpack(zInput);
    const d = toDense(x);
    const dz = toDense(z);
    if (dz.nCols !== d.nCols) {
      throw new BambooForestError(`z has ${dz.nCols} columns, x has ${d.nCols}`);
    }
    const [kinds, cards] = columnMeta(d.nCols, this.categorical);
    const arena = new Arena(this.wasm);
    try {
      const [xp] = arena.f64(d.data);
      const [zp] = arena.f64(dz.data);
      const [vp, vl] = arena.str(view);
      const [xtp, xtl] = xTexts ? arena.str(xTexts) : [0, 0];
      const [ztp, ztl] = zTexts ? arena.str(zTexts) : [0, 0];
      const out = arena.slot();
      const ptr = this.wasm.bb_predict_pair(
        this.live(),
        vp,
        vl,
        xp,
        d.nRows,
        d.nCols,
        arena.u8(kinds),
        arena.u32(cards),
        zp,
        dz.nRows,
        xtp,
        xtl,
        ztp,
        ztl,
        out,
      );
      if (ptr === 0) raiseLastError(this.wasm);
      const nCols = arena.readSlot(out);
      const len = d.nRows * nCols;
      const values = new Float64Array(this.wasm.memory.buffer, ptr, len).slice();
      this.wasm.bb_free(ptr, len * 8);
      return { values, nRows: d.nRows, nCols };
    } finally {
      arena.release();
    }
  }

  /** Fitted attributes (feature importances, scores, ...). */
  summary(): Record<string, unknown> {
    const arena = new Arena(this.wasm);
    try {
      const out = arena.slot();
      const ptr = this.wasm.bb_summary(this.live(), out);
      if (ptr === 0) raiseLastError(this.wasm);
      return JSON.parse(takeString(this.wasm, ptr, arena.readSlot(out))) as Record<string, unknown>;
    } finally {
      arena.release();
    }
  }

  /** Serialise to the native Bamboo Forest binary format (readable from Python too). */
  /**
   * Export as ONNX (`ai.onnx.ml.TreeEnsemble`): input `X` is a float64 matrix,
   * output `prediction` matches `predict` exactly. Throws for models ONNX cannot
   * represent exactly.
   */
  toOnnx(): Uint8Array {
    const arena = new Arena(this.wasm);
    try {
      const out = arena.slot();
      const ptr = this.wasm.bb_to_onnx(this.live(), out);
      if (ptr === 0) raiseLastError(this.wasm);
      return takeBytes(this.wasm, ptr, arena.readSlot(out));
    } finally {
      arena.release();
    }
  }

  toBytes(metadata = ""): Uint8Array {
    const arena = new Arena(this.wasm);
    try {
      const [mp, ml] = arena.str(metadata);
      const out = arena.slot();
      const ptr = this.wasm.bb_to_bytes(this.live(), mp, ml, out);
      if (ptr === 0) raiseLastError(this.wasm);
      return takeBytes(this.wasm, ptr, arena.readSlot(out));
    } finally {
      arena.release();
    }
  }

  /** Metadata stored with the model (JSON written by the binding that saved it). */
  metadata(): string {
    const arena = new Arena(this.wasm);
    try {
      const out = arena.slot();
      const ptr = this.wasm.bb_metadata(this.live(), out);
      if (ptr === 0) raiseLastError(this.wasm);
      return takeString(this.wasm, ptr, arena.readSlot(out));
    } finally {
      arena.release();
    }
  }

  /** Release the native model now (otherwise done by garbage collection). */
  free(): void {
    if (this.handle !== 0) {
      registry?.unregister(this);
      this.wasm.bb_free_model(this.handle);
      this.handle = 0;
    }
  }
}

/** Entry point bound to one WebAssembly instance. */
export class BambooForest {
  readonly wasm: BambooForestExports;

  constructor(wasm: BambooForestExports) {
    this.wasm = wasm;
  }

  /** Fit a model of `kind` on `x`. */
  fit(kind: ModelKind, input: Input, options: FitOptions = {}): Model {
    if ((kind === "causal") !== (options.treatment !== undefined)) {
      throw new BambooForestError(
        kind === "causal"
          ? "a causal forest needs treatment"
          : `treatment is for causal forests, not '${kind}'`,
      );
    }
    const [x, texts] = unpack(input);
    const d = toDense(x);
    const [kinds, cards] = columnMeta(d.nCols, options.categorical);
    const arena = new Arena(this.wasm);
    try {
      const [kp, kl] = arena.str(kind);
      const [xp] = arena.f64(d.data);
      const [yp, yl] = options.y ? arena.f64(target(options)) : [0, 0];
      const [wp, wl] = options.sampleWeight ? arena.f64(options.sampleWeight) : [0, 0];
      const [cp, cl] = upperBounds(options, arena);
      const [pp, pl] = arena.str(JSON.stringify(options.params ?? {}));
      const [tp, tl] = texts ? arena.str(texts) : [0, 0];
      const [fp, fl] = options.pipeline ? arena.str(JSON.stringify(options.pipeline)) : [0, 0];
      const [gp, gl] = options.group ? arena.f64(groupCodes(options.group)) : [0, 0];
      const handle = this.wasm.bb_fit(
        kp,
        kl,
        xp,
        d.nRows,
        d.nCols,
        arena.u8(kinds),
        arena.u32(cards),
        yp,
        yl,
        wp,
        wl,
        cp,
        cl,
        pp,
        pl,
        tp,
        tl,
        fp,
        fl,
        gp,
        gl,
      );
      if (handle === 0) raiseLastError(this.wasm);
      return new Model(this.wasm, handle, options.categorical);
    } finally {
      arena.release();
    }
  }

  /** Load a model saved by `Model.toBytes` or by the Python package. */
  load(bytes: Uint8Array, categorical?: Categorical): Model {
    const arena = new Arena(this.wasm);
    try {
      const [p, l] = arena.bytes(bytes);
      const handle = this.wasm.bb_from_bytes(p, l);
      if (handle === 0) raiseLastError(this.wasm);
      return new Model(this.wasm, handle, categorical);
    } finally {
      arena.release();
    }
  }

  /** Parameter names accepted by a model kind (the core's single source of truth). */
  paramNames(kind: ModelKind): string[] {
    const arena = new Arena(this.wasm);
    try {
      const [kp, kl] = arena.str(kind);
      const out = arena.slot();
      const ptr = this.wasm.bb_param_names(kp, kl, out);
      if (ptr === 0) raiseLastError(this.wasm);
      return JSON.parse(takeString(this.wasm, ptr, arena.readSlot(out))) as string[];
    } finally {
      arena.release();
    }
  }
}

/** Load and instantiate the WebAssembly module (defaults to the bundled file). */
export async function loadBambooForest(source?: WasmSource): Promise<BambooForest> {
  return new BambooForest(await instantiate(source));
}

function rows(p: Prediction): number[][] {
  const out: number[][] = [];
  for (let i = 0; i < p.nRows; i++)
    out.push(Array.from(p.values.subarray(i * p.nCols, (i + 1) * p.nCols)));
  return out;
}

function encodeLabels<T extends string | number>(labels: ReadonlyArray<T>): [T[], Float64Array] {
  const classes = Array.from(new Set(labels)).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const index = new Map(classes.map((c, i) => [c, i] as const));
  return [classes, Float64Array.from(labels, (l) => index.get(l) ?? 0)];
}

abstract class Estimator {
  protected model: Model | undefined;
  protected readonly bb: BambooForest;
  readonly params: Params;
  readonly categorical: Categorical | undefined;
  readonly pipeline: FeaturePipeline | undefined;

  /**
   * @param bb - loaded module (`await loadBambooForest()`).
   * @param params - core parameters, e.g. `{ n_trees: 200, max_depth: 8 }`.
   * @param categorical - integer-coded categorical columns: index -> cardinality.
   * @param pipeline - derived features (geographic), fitted and saved with the model.
   */
  constructor(
    bb: BambooForest,
    params: Params = {},
    categorical?: Categorical,
    pipeline?: FeaturePipeline,
  ) {
    this.bb = bb;
    this.params = params;
    this.categorical = categorical;
    this.pipeline = pipeline;
  }

  protected fitted(): Model {
    if (!this.model) throw new BambooForestError(`${this.constructor.name} is not fitted`);
    return this.model;
  }

  /** Underlying model (for `toBytes`, `summary`, ...). */
  get core(): Model {
    return this.fitted();
  }

  protected opts(extra: FitOptions): FitOptions {
    const o: FitOptions = { ...extra, params: { ...this.params, ...extra.params } };
    if (this.categorical) o.categorical = this.categorical;
    if (this.pipeline) o.pipeline = this.pipeline;
    return o;
  }
}

abstract class Classifier<T extends string | number> extends Estimator {
  classes: T[] = [];
  protected abstract readonly kind: "forest" | "boost";

  fit(x: Input, labels: ReadonlyArray<T>, sampleWeight?: ArrayLike<number>): this {
    const [classes, y] = encodeLabels(labels);
    if (classes.length < 2)
      throw new BambooForestError("classification needs at least two classes");
    this.classes = classes;
    const params: Params =
      this.kind === "forest"
        ? { task: "classification", n_outputs: classes.length }
        : { loss: "log_loss", n_classes: classes.length };
    const o: FitOptions = { y, params };
    if (sampleWeight) o.sampleWeight = sampleWeight;
    this.model?.free();
    this.model = this.bb.fit(this.kind, x, this.opts(o));
    return this;
  }

  /** Class probabilities, columns ordered as `classes`. */
  predictProba(x: Input): number[][] {
    const p = this.fitted().predict(x, "predict");
    if (p.nCols === 1) return Array.from(p.values, (v) => [1 - v, v]);
    return rows(p);
  }

  predict(x: Input): T[] {
    return this.predictProba(x).map((r) => {
      let best = 0;
      r.forEach((v, j) => {
        if (v > (r[best] ?? -Infinity)) best = j;
      });
      return this.classes[best] as T;
    });
  }
}

abstract class Regressor extends Estimator {
  protected abstract readonly kind: "forest" | "boost";

  fit(x: Input, y: ArrayLike<number>, sampleWeight?: ArrayLike<number>): this {
    const params: Params = this.kind === "forest" ? { task: "regression", n_outputs: 1 } : {};
    const o: FitOptions = { y, params };
    if (sampleWeight) o.sampleWeight = sampleWeight;
    this.model?.free();
    this.model = this.bb.fit(this.kind, x, this.opts(o));
    return this;
  }

  predict(x: Input): Float64Array {
    return this.fitted().predict(x, "predict").values;
  }
}

/** Random forest classifier. */
export class RandomForestClassifier<T extends string | number = number> extends Classifier<T> {
  protected readonly kind = "forest";
}

/** Random forest regressor. */
export class RandomForestRegressor extends Regressor {
  protected readonly kind = "forest";
}

/** Gradient boosting classifier. */
export class BoostClassifier<T extends string | number = number> extends Classifier<T> {
  protected readonly kind = "boost";
}

/** Gradient boosting regressor. */
export class BoostRegressor extends Regressor {
  protected readonly kind = "boost";
}

/**
 * Gradient boosting for learning to rank: within each query group, rows with
 * higher scores rank first. Parameters are the core's `rank` parameters
 * (`loss`: `"yetirank"`, `"lambdarank"`, `"pairwise"`, `"xendcg"`,
 * `"query_rmse"`, `"query_softmax"`; `rank_top_k`, ...).
 */
export class BoostRanker extends Estimator {
  fit(
    x: Input,
    relevance: ArrayLike<number>,
    group: ArrayLike<number | string>,
    sampleWeight?: ArrayLike<number>,
  ): this {
    const o: FitOptions = { y: relevance, group };
    if (sampleWeight) o.sampleWeight = sampleWeight;
    this.model?.free();
    this.model = this.bb.fit("rank", x, this.opts(o));
    return this;
  }

  /** Ranking scores (raw). */
  predict(x: Input): Float64Array {
    return this.fitted().predict(x, "raw").values;
  }
}

/** Isolation forest anomaly detector (scikit-learn compatible scores). */
export class IsolationForest extends Estimator {
  fit(x: Input): this {
    this.model?.free();
    this.model = this.bb.fit("isolation", x, this.opts({}));
    return this;
  }

  /** Lower is more abnormal, in [-1, 0). */
  scoreSamples(x: Input): Float64Array {
    return this.fitted().predict(x, "score_samples").values;
  }

  /** -1 for outliers, 1 for inliers. */
  predict(x: Input): Int8Array {
    const d = this.fitted().predict(x, "decision_function").values;
    return Int8Array.from(d, (v) => (v < 0 ? -1 : 1));
  }
}
