/**
 * Low-level access to the Bamboo Forest WebAssembly module (raw C ABI, see
 * crates/bamboo_forest_wasm/src/lib.rs). Users normally go through `index.ts`.
 */

/** Exports of `bamboo_forest.wasm`. Pointers are byte offsets into `memory`. */
export interface BambooForestExports {
  memory: WebAssembly.Memory;
  bb_alloc(size: number): number;
  bb_free(ptr: number, size: number): void;
  bb_fit(
    kindPtr: number,
    kindLen: number,
    xPtr: number,
    nRows: number,
    nCols: number,
    kindsPtr: number,
    cardsPtr: number,
    yPtr: number,
    yLen: number,
    wPtr: number,
    wLen: number,
    cPtr: number,
    cLen: number,
    paramsPtr: number,
    paramsLen: number,
    textsPtr: number,
    textsLen: number,
    pipelinePtr: number,
    pipelineLen: number,
    groupPtr: number,
    groupLen: number,
  ): number;
  bb_predict(
    handle: number,
    viewPtr: number,
    viewLen: number,
    xPtr: number,
    nRows: number,
    nCols: number,
    kindsPtr: number,
    cardsPtr: number,
    yPtr: number,
    yLen: number,
    textsPtr: number,
    textsLen: number,
    outCols: number,
  ): number;
  bb_predict_pair(
    handle: number,
    viewPtr: number,
    viewLen: number,
    xPtr: number,
    nRows: number,
    nCols: number,
    kindsPtr: number,
    cardsPtr: number,
    zPtr: number,
    zRows: number,
    xTextsPtr: number,
    xTextsLen: number,
    zTextsPtr: number,
    zTextsLen: number,
    outCols: number,
  ): number;
  bb_summary(handle: number, outLen: number): number;
  bb_to_bytes(handle: number, metaPtr: number, metaLen: number, outLen: number): number;
  bb_to_onnx(handle: number, outLen: number): number;
  bb_from_bytes(ptr: number, len: number): number;
  bb_metadata(handle: number, outLen: number): number;
  bb_param_names(kindPtr: number, kindLen: number, outLen: number): number;
  bb_free_model(handle: number): void;
  bb_last_error(outLen: number): number;
}

/** Anything that can provide the module bytes. */
export type WasmSource = BufferSource | WebAssembly.Module | URL | string | Response;

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** Error raised by the native core (invalid data, parameters, corrupted model...). */
export class BambooForestError extends Error {
  override name = "BambooForestError";
}

function isNode(): boolean {
  const p = (globalThis as { process?: { versions?: { node?: string } } }).process;
  return typeof p?.versions?.node === "string";
}

function isResponse(x: unknown): x is Response {
  return typeof Response !== "undefined" && x instanceof Response;
}

async function bytesOf(source: WasmSource | undefined): Promise<BufferSource | WebAssembly.Module> {
  if (source instanceof WebAssembly.Module) return source;
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return source;
  if (isResponse(source)) return await source.arrayBuffer();
  const url: string | URL = source ?? new URL("../wasm/bamboo_forest.wasm", import.meta.url);
  if (isNode()) {
    const fs = await import("node:fs/promises");
    const path = typeof url === "string" && !url.startsWith("file:") ? url : new URL(url);
    return await fs.readFile(path);
  }
  const res = await fetch(url);
  if (!res.ok) throw new BambooForestError(`cannot fetch bamboo_forest.wasm: HTTP ${res.status}`);
  return await res.arrayBuffer();
}

/** Instantiate the module (no imports are required). */
export async function instantiate(source?: WasmSource): Promise<BambooForestExports> {
  const bytes = await bytesOf(source);
  const instance =
    bytes instanceof WebAssembly.Module
      ? await WebAssembly.instantiate(bytes, {})
      : (await WebAssembly.instantiate(bytes, {})).instance;
  return instance.exports as unknown as BambooForestExports;
}

/**
 * Scoped allocator: every buffer allocated through it is freed by `release()`.
 * Views are re-created on demand because memory growth detaches old buffers.
 */
export class Arena {
  private readonly allocations: Array<[number, number]> = [];
  readonly wasm: BambooForestExports;

  constructor(wasm: BambooForestExports) {
    this.wasm = wasm;
  }

  alloc(bytes: number): number {
    const ptr = this.wasm.bb_alloc(bytes);
    if (ptr === 0) throw new BambooForestError("out of WebAssembly memory");
    this.allocations.push([ptr, bytes]);
    return ptr;
  }

  bytes(data: Uint8Array): [number, number] {
    const ptr = this.alloc(data.length);
    new Uint8Array(this.wasm.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  }

  str(s: string): [number, number] {
    return this.bytes(encoder.encode(s));
  }

  f64(data: ArrayLike<number>): [number, number] {
    const ptr = this.alloc(data.length * 8);
    new Float64Array(this.wasm.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  }

  u32(data: ArrayLike<number>): number {
    const ptr = this.alloc(data.length * 4);
    new Uint32Array(this.wasm.memory.buffer, ptr, data.length).set(data);
    return ptr;
  }

  u8(data: ArrayLike<number>): number {
    const ptr = this.alloc(Math.max(1, data.length));
    new Uint8Array(this.wasm.memory.buffer, ptr, data.length).set(data);
    return ptr;
  }

  /** A writable `usize` slot (wasm32: 4 bytes). */
  slot(): number {
    const ptr = this.alloc(8);
    new Uint32Array(this.wasm.memory.buffer, ptr, 2).fill(0);
    return ptr;
  }

  readSlot(ptr: number): number {
    return new Uint32Array(this.wasm.memory.buffer, ptr, 1)[0] ?? 0;
  }

  release(): void {
    for (const [ptr, size] of this.allocations) this.wasm.bb_free(ptr, size);
    this.allocations.length = 0;
  }
}

/** Throw the core's last error message. */
export function raiseLastError(wasm: BambooForestExports): never {
  const arena = new Arena(wasm);
  try {
    const lenPtr = arena.slot();
    const ptr = wasm.bb_last_error(lenPtr);
    const len = arena.readSlot(lenPtr);
    const msg = decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len).slice());
    throw new BambooForestError(msg || "unknown error");
  } finally {
    arena.release();
  }
}

/** Copy (and free) a byte buffer returned by an export. */
export function takeBytes(wasm: BambooForestExports, ptr: number, len: number): Uint8Array {
  const out = new Uint8Array(wasm.memory.buffer, ptr, len).slice();
  wasm.bb_free(ptr, len);
  return out;
}

export function takeString(wasm: BambooForestExports, ptr: number, len: number): string {
  return decoder.decode(takeBytes(wasm, ptr, len));
}
