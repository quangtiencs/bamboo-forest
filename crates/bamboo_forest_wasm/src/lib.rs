//! WebAssembly C-ABI exports of Bamboo Forest (no JS glue generator).
//!
//! Protocol (all pointers are offsets into the module's linear memory):
//!
//! * Buffers are allocated with [`bb_alloc`] (8-byte aligned) and released with
//!   [`bb_free`]; every buffer returned by an export must be freed by the caller
//!   with its byte length.
//! * Models live in a handle table; handle `0` means failure and
//!   [`bb_last_error`] describes why.
//! * Feature matrices are row-major `f64`; categorical columns hold integer codes
//!   (NaN or negative = missing). `col_kinds[j]` is 0 (numerical) or 1
//!   (categorical) and `cardinalities[j]` the number of categories.
//!
//! The TypeScript package (`js/`) wraps this protocol.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;

use bamboo_forest_core::api;
use bamboo_forest_core::data::{
    CategoricalView, ColumnData, Dataset, NumericBuffer, NumericView, TextBuffer,
};
use bamboo_forest_core::io::Model;
use bamboo_forest_core::json::Json;
use bamboo_forest_core::{BambooForestError, Result};

thread_local! {
    static MODELS: RefCell<Vec<Option<(Model, String)>>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_error(e: &BambooForestError) {
    LAST_ERROR.with(|l| *l.borrow_mut() = e.to_string().into_bytes());
}

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size.max(1), 8).expect("valid layout")
}

/// Allocate `size` bytes (8-byte aligned).
#[unsafe(no_mangle)]
pub extern "C" fn bb_alloc(size: usize) -> *mut u8 {
    // SAFETY: the layout has a non-zero size.
    unsafe { alloc(layout(size)) }
}

/// Free a buffer obtained from [`bb_alloc`] or returned by an export.
///
/// # Safety
/// `ptr` must come from this module's allocator with the same `size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        // SAFETY: guaranteed by the caller contract above.
        unsafe { dealloc(ptr, layout(size)) }
    }
}

fn export_bytes(bytes: &[u8], out_len: *mut usize) -> *mut u8 {
    let p = bb_alloc(bytes.len());
    // SAFETY: `p` has room for `bytes.len()` bytes; `out_len` is a caller-provided
    // writable location.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        *out_len = bytes.len();
    }
    p
}

/// # Safety
/// `ptr` must point to `len` readable bytes (or be null with `len == 0`).
unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: guaranteed by the caller contract above.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// # Safety
/// `ptr` must point to `len` bytes of UTF-8.
unsafe fn string<'a>(ptr: *const u8, len: usize) -> Result<&'a str> {
    // SAFETY: forwarded caller contract.
    let bytes = unsafe { slice(ptr, len) };
    std::str::from_utf8(bytes)
        .map_err(|_| BambooForestError::InvalidParameter("invalid UTF-8".into()))
}

struct Matrix<'a> {
    data: &'a [f64],
    n_rows: usize,
    n_cols: usize,
    kinds: &'a [u8],
    cards: &'a [u32],
}

/// Text columns from JSON: an array of columns, each an array of strings or nulls.
fn text_columns(json: Option<&str>) -> Result<Vec<TextBuffer>> {
    let Some(json) = json else {
        return Ok(Vec::new());
    };
    let bad =
        || BambooForestError::InvalidData("texts must be an array of string / null arrays".into());
    let v = Json::parse(json)?;
    v.as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|col| {
            let values = col
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|x| match x {
                    Json::Null => Ok(None),
                    Json::Str(s) => Ok(Some(s.as_str())),
                    _ => Err(bad()),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(TextBuffer::from_values(values))
        })
        .collect()
}

/// [`dataset`] followed by the text columns `t0`, `t1`, ...
fn dataset_with_texts<'a>(m: &Matrix<'a>, texts: &'a [TextBuffer]) -> Result<Dataset<'a>> {
    let mut ds = dataset(m)?;
    for (j, t) in texts.iter().enumerate() {
        ds.push_text(format!("t{j}"), t.view())?;
    }
    Ok(ds)
}

fn dataset<'a>(m: &Matrix<'a>) -> Result<Dataset<'a>> {
    if m.data.len() != m.n_rows * m.n_cols || m.kinds.len() != m.n_cols || m.cards.len() != m.n_cols
    {
        return Err(BambooForestError::InvalidData(
            "matrix / column metadata size mismatch".into(),
        ));
    }
    let mut ds = Dataset::new();
    for j in 0..m.n_cols {
        let buf = NumericBuffer::F64(m.data);
        let col = if m.kinds[j] == 1 {
            ColumnData::Categorical(CategoricalView::new(
                buf, j, m.n_cols, m.n_rows, m.cards[j],
            )?)
        } else {
            ColumnData::Numerical(NumericView::new(buf, j, m.n_cols, m.n_rows)?)
        };
        ds.push(format!("f{j}"), col)?;
    }
    Ok(ds)
}

fn with_model<T>(handle: u32, f: impl FnOnce(&(Model, String)) -> Result<T>) -> Result<T> {
    MODELS.with(|m| {
        let models = m.borrow();
        let entry = handle
            .checked_sub(1)
            .and_then(|i| models.get(i as usize))
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                BambooForestError::NotFitted(format!("invalid model handle {handle}"))
            })?;
        f(entry)
    })
}

fn store(model: Model, metadata: String) -> u32 {
    MODELS.with(|m| {
        let mut models = m.borrow_mut();
        if let Some(i) = models.iter().position(Option::is_none) {
            models[i] = Some((model, metadata));
            i as u32 + 1
        } else {
            models.push(Some((model, metadata)));
            models.len() as u32
        }
    })
}

/// Fit a model; returns a handle (0 on error).
///
/// # Safety
/// Every pointer must reference a readable buffer of the stated length
/// (`x`: `n_rows * n_cols` f64, `kinds`/`cards`: `n_cols`, `y`/`w`/`c`:
/// `y_len`/`w_len`/`c_len`; `c` holds censoring upper bounds as in `api::fit`;
/// `texts`: `texts_len` bytes of UTF-8 JSON, an array of text columns (arrays of
/// strings or nulls), or none when `texts_len == 0`; `pipeline`: `pipeline_len`
/// bytes of UTF-8 JSON, a feature-pipeline specification, or none; `g`: `g_len`
/// f64 query group ids (kind `rank`; non-negative integers), or none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_fit(
    kind_ptr: *const u8,
    kind_len: usize,
    x_ptr: *const f64,
    n_rows: usize,
    n_cols: usize,
    kinds_ptr: *const u8,
    cards_ptr: *const u32,
    y_ptr: *const f64,
    y_len: usize,
    w_ptr: *const f64,
    w_len: usize,
    c_ptr: *const f64,
    c_len: usize,
    params_ptr: *const u8,
    params_len: usize,
    texts_ptr: *const u8,
    texts_len: usize,
    pipeline_ptr: *const u8,
    pipeline_len: usize,
    g_ptr: *const f64,
    g_len: usize,
) -> u32 {
    // The unsafe blocks below rely on the buffer contract in `# Safety`.
    let run = || -> Result<u32> {
        // SAFETY: `kind` and `params` are UTF-8 buffers of the stated lengths.
        let (kind, params) =
            unsafe { (string(kind_ptr, kind_len)?, string(params_ptr, params_len)?) };
        // SAFETY: `x` holds `n_rows * n_cols` f64, `kinds` / `cards` `n_cols` values.
        let m = unsafe {
            Matrix {
                data: slice(x_ptr, n_rows * n_cols),
                n_rows,
                n_cols,
                kinds: slice(kinds_ptr, n_cols),
                cards: slice(cards_ptr, n_cols),
            }
        };
        let texts = text_columns(
            (texts_len > 0)
                // SAFETY: `texts` is `texts_len` bytes of UTF-8 (caller contract).
                .then(|| unsafe { string(texts_ptr, texts_len) })
                .transpose()?,
        )?;
        let ds = dataset_with_texts(&m, &texts)?;
        // SAFETY: `y` holds `y_len` f64 (caller contract).
        let y = (y_len > 0).then(|| unsafe { slice(y_ptr, y_len) });
        // SAFETY: `w` holds `w_len` f64 (caller contract).
        let w = (w_len > 0).then(|| unsafe { slice(w_ptr, w_len) });
        // SAFETY: `c` holds `c_len` f64 (caller contract).
        let c = (c_len > 0).then(|| unsafe { slice(c_ptr, c_len) });
        let pipeline = (pipeline_len > 0)
            // SAFETY: `pipeline` is `pipeline_len` bytes of UTF-8 (caller contract).
            .then(|| unsafe { string(pipeline_ptr, pipeline_len) })
            .transpose()?;
        let pipeline = pipeline
            .map(|spec| api::fit_pipeline(spec, &ds))
            .transpose()?;
        // SAFETY: `g` holds `g_len` f64 (caller contract).
        let g = (g_len > 0).then(|| unsafe { slice(g_ptr, g_len) });
        let group: Option<Vec<u64>> = g
            .map(|g| {
                g.iter()
                    .map(|&v| {
                        if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < 2f64.powi(64) {
                            Ok(v as u64)
                        } else {
                            Err(bamboo_forest_core::error::BambooForestError::InvalidData(
                                format!("group ids must be non-negative integers, got {v}"),
                            ))
                        }
                    })
                    .collect::<Result<Vec<u64>>>()
            })
            .transpose()?;
        let model = api::fit(
            kind,
            &ds,
            y,
            group.as_deref(),
            w,
            c,
            None,
            params,
            pipeline.as_ref(),
        )?;
        Ok(store(model, String::new()))
    };
    run().unwrap_or_else(|e| {
        set_error(&e);
        0
    })
}

/// Compute a prediction view. Returns an f64 buffer of `n_rows * out_cols` values
/// (free it with `bb_free(ptr, 8 * n_rows * out_cols)`), or null on error. `y`
/// (`y_len = n_rows`, or 0 for none) feeds the probreg `nll` / `cdf` (outcomes)
/// and `quantile` (levels) views. `texts` are the text columns, as in [`bb_fit`].
///
/// # Safety
/// Same buffer contract as [`bb_fit`]; `out_cols` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_predict(
    handle: u32,
    view_ptr: *const u8,
    view_len: usize,
    x_ptr: *const f64,
    n_rows: usize,
    n_cols: usize,
    kinds_ptr: *const u8,
    cards_ptr: *const u32,
    y_ptr: *const f64,
    y_len: usize,
    texts_ptr: *const u8,
    texts_len: usize,
    out_cols: *mut usize,
) -> *mut f64 {
    // The unsafe blocks below rely on the buffer contract in `# Safety`.
    let run = || -> Result<*mut f64> {
        // SAFETY: `view` is `view_len` bytes of UTF-8.
        let view = unsafe { string(view_ptr, view_len)? };
        let m = unsafe {
            Matrix {
                data: slice(x_ptr, n_rows * n_cols),
                n_rows,
                n_cols,
                kinds: slice(kinds_ptr, n_cols),
                cards: slice(cards_ptr, n_cols),
            }
        };
        let texts = text_columns(
            (texts_len > 0)
                // SAFETY: `texts` is `texts_len` bytes of UTF-8 (caller contract).
                .then(|| unsafe { string(texts_ptr, texts_len) })
                .transpose()?,
        )?;
        let ds = dataset_with_texts(&m, &texts)?;
        // SAFETY: `y` holds `y_len` f64 (caller contract).
        let y = (y_len > 0).then(|| unsafe { slice(y_ptr, y_len) });
        let (values, k) = with_model(handle, |(model, _)| api::predict(model, &ds, view, y, 1))?;
        let p = bb_alloc(values.len() * 8) as *mut f64;
        // SAFETY: `p` has room for `values.len()` f64; `out_cols` is writable (caller contract).
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), p, values.len());
            *out_cols = k;
        }
        Ok(p)
    };
    run().unwrap_or_else(|e| {
        set_error(&e);
        std::ptr::null_mut()
    })
}

/// Compute a view of two matrices with the same columns (`proximity`,
/// `shap_interventional`): `x` (`n_rows x n_cols`) and `z` (`z_rows x n_cols`).
/// Returns an f64 buffer of `n_rows * out_cols` values (free it with
/// `bb_free(ptr, 8 * n_rows * out_cols)`), or null on error. `x_texts` and
/// `z_texts` are the text columns of each, as in [`bb_fit`].
///
/// # Safety
/// Same buffer contract as [`bb_fit`] for both matrices; `out_cols` must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_predict_pair(
    handle: u32,
    view_ptr: *const u8,
    view_len: usize,
    x_ptr: *const f64,
    n_rows: usize,
    n_cols: usize,
    kinds_ptr: *const u8,
    cards_ptr: *const u32,
    z_ptr: *const f64,
    z_rows: usize,
    x_texts_ptr: *const u8,
    x_texts_len: usize,
    z_texts_ptr: *const u8,
    z_texts_len: usize,
    out_cols: *mut usize,
) -> *mut f64 {
    // The unsafe blocks below rely on the buffer contract in `# Safety`.
    let run = || -> Result<*mut f64> {
        // SAFETY: `view` is `view_len` bytes of UTF-8.
        let view = unsafe { string(view_ptr, view_len)? };
        // SAFETY: `kinds` and `cards` hold `n_cols` values each.
        let (kinds, cards) = unsafe { (slice(kinds_ptr, n_cols), slice(cards_ptr, n_cols)) };
        let mx = Matrix {
            // SAFETY: `x` holds `n_rows * n_cols` f64 (caller contract).
            data: unsafe { slice(x_ptr, n_rows * n_cols) },
            n_rows,
            n_cols,
            kinds,
            cards,
        };
        let mz = Matrix {
            // SAFETY: `z` holds `z_rows * n_cols` f64 (caller contract).
            data: unsafe { slice(z_ptr, z_rows * n_cols) },
            n_rows: z_rows,
            n_cols,
            kinds,
            cards,
        };
        let x_texts = text_columns(
            (x_texts_len > 0)
                // SAFETY: `x_texts` is `x_texts_len` bytes of UTF-8 (caller contract).
                .then(|| unsafe { string(x_texts_ptr, x_texts_len) })
                .transpose()?,
        )?;
        let z_texts = text_columns(
            (z_texts_len > 0)
                // SAFETY: `z_texts` is `z_texts_len` bytes of UTF-8 (caller contract).
                .then(|| unsafe { string(z_texts_ptr, z_texts_len) })
                .transpose()?,
        )?;
        let (a, b) = (
            dataset_with_texts(&mx, &x_texts)?,
            dataset_with_texts(&mz, &z_texts)?,
        );
        let (values, k) = with_model(handle, |(model, _)| {
            api::predict_pair(model, &a, &b, view, 1)
        })?;
        let p = bb_alloc(values.len() * 8) as *mut f64;
        // SAFETY: `p` has room for `values.len()` f64; `out_cols` is writable.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), p, values.len());
            *out_cols = k;
        }
        Ok(p)
    };
    run().unwrap_or_else(|e| {
        set_error(&e);
        std::ptr::null_mut()
    })
}

/// Fitted attributes as JSON (UTF-8 buffer of `*out_len` bytes), null on error.
///
/// # Safety
/// `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_summary(handle: u32, out_len: *mut usize) -> *mut u8 {
    match with_model(handle, |(m, _)| Ok(api::summary_json(m))) {
        Ok(s) => export_bytes(s.as_bytes(), out_len),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Serialise a model with a metadata string; null on error.
///
/// # Safety
/// `meta_ptr` must reference `meta_len` UTF-8 bytes; `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_to_bytes(
    handle: u32,
    meta_ptr: *const u8,
    meta_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // The unsafe blocks below rely on the buffer contract in `# Safety`.
    let run = || -> Result<Vec<u8>> {
        // SAFETY: `meta` is `meta_len` bytes of UTF-8.
        let meta = unsafe { string(meta_ptr, meta_len)? };
        with_model(handle, |(m, _)| Ok(m.to_bytes_with_metadata(meta)))
    };
    match run() {
        Ok(b) => export_bytes(&b, out_len),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Export a model as ONNX; returns a pointer to the bytes (null on error).
///
/// # Safety
/// `out_len` must be a valid, aligned pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_to_onnx(handle: u32, out_len: *mut usize) -> *mut u8 {
    match with_model(handle, |(m, _)| bamboo_forest_core::io::onnx::to_onnx(m)) {
        Ok(b) => export_bytes(&b, out_len),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Load a serialised model; returns a handle (0 on error).
///
/// # Safety
/// `ptr` must reference `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_from_bytes(ptr: *const u8, len: usize) -> u32 {
    // SAFETY: forwarded caller contract.
    let bytes = unsafe { slice(ptr, len) };
    match Model::from_bytes_with_metadata(bytes) {
        Ok((m, meta)) => store(m, meta),
        Err(e) => {
            set_error(&e);
            0
        }
    }
}

/// Metadata string stored with a loaded model.
///
/// # Safety
/// `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_metadata(handle: u32, out_len: *mut usize) -> *mut u8 {
    match with_model(handle, |(_, meta)| Ok(meta.clone())) {
        Ok(s) => export_bytes(s.as_bytes(), out_len),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Parameter names of a model kind as a JSON array; null on error.
///
/// # Safety
/// `kind_ptr` must reference `kind_len` UTF-8 bytes; `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_param_names(
    kind_ptr: *const u8,
    kind_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // The unsafe blocks below rely on the buffer contract in `# Safety`.
    let run = || -> Result<String> {
        // SAFETY: `kind` is `kind_len` bytes of UTF-8.
        let kind = unsafe { string(kind_ptr, kind_len)? };
        let names = bamboo_forest_core::params::param_names(kind)?;
        let quoted: Vec<String> = names.iter().map(|n| format!("\"{n}\"")).collect();
        Ok(format!("[{}]", quoted.join(",")))
    };
    match run() {
        Ok(s) => export_bytes(s.as_bytes(), out_len),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Release a model handle.
#[unsafe(no_mangle)]
pub extern "C" fn bb_free_model(handle: u32) {
    MODELS.with(|m| {
        if let Some(slot) = handle
            .checked_sub(1)
            .and_then(|i| m.borrow_mut().get_mut(i as usize).map(Option::take))
        {
            drop(slot);
        }
    });
}

/// Last error message (UTF-8, `*out_len` bytes; owned by the module, do not free).
///
/// # Safety
/// `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bb_last_error(out_len: *mut usize) -> *const u8 {
    LAST_ERROR.with(|l| {
        let l = l.borrow();
        // SAFETY: caller contract; the buffer lives until the next error.
        unsafe { *out_len = l.len() };
        l.as_ptr()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_predict_roundtrip_through_abi() {
        let x: Vec<f64> = (0..40).map(|i| (i % 20) as f64).collect(); // 20 rows x 2 cols
        let y: Vec<f64> = (0..20).map(|i| if i >= 10 { 1.0 } else { 0.0 }).collect();
        let kinds = [0u8, 0];
        let cards = [0u32, 0];
        let kind = b"forest";
        let params = br#"{"task":"classification","n_outputs":2,"n_trees":5}"#;
        // SAFETY: every pointer references a live local buffer of the stated length.
        let h = unsafe {
            bb_fit(
                kind.as_ptr(),
                kind.len(),
                x.as_ptr(),
                20,
                2,
                kinds.as_ptr(),
                cards.as_ptr(),
                y.as_ptr(),
                y.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                params.as_ptr(),
                params.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert!(h > 0);
        let view = b"predict";
        let mut k = 0usize;
        // SAFETY: every pointer references a live local buffer of the stated length; `k` is writable.
        let p = unsafe {
            bb_predict(
                h,
                view.as_ptr(),
                view.len(),
                x.as_ptr(),
                20,
                2,
                kinds.as_ptr(),
                cards.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &mut k,
            )
        };
        assert!(!p.is_null());
        assert_eq!(k, 2);
        // SAFETY: `p` came from `bb_predict` with 20 rows x 2 columns of f64.
        unsafe { bb_free(p as *mut u8, 20 * 2 * 8) };
        let mut n = 0usize;
        // SAFETY: the metadata literal has 2 bytes and `n` is writable.
        let bytes = unsafe { bb_to_bytes(h, b"{}".as_ptr(), 2, &mut n) };
        // SAFETY: `bytes` holds the `n` bytes `bb_to_bytes` returned.
        let h2 = unsafe { bb_from_bytes(bytes, n) };
        assert!(h2 > 0);
        // SAFETY: `bytes` came from `bb_to_bytes` with length `n`.
        unsafe { bb_free(bytes, n) };
        bb_free_model(h);
        bb_free_model(h2);
        let bad = b"{\"nope\":1}";
        // SAFETY: every pointer references a live local buffer of the stated length.
        let h3 = unsafe {
            bb_fit(
                kind.as_ptr(),
                kind.len(),
                x.as_ptr(),
                20,
                2,
                kinds.as_ptr(),
                cards.as_ptr(),
                y.as_ptr(),
                y.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                bad.as_ptr(),
                bad.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(h3, 0);
        let mut len = 0usize;
        // SAFETY: `bb_last_error` returns a buffer of `len` bytes owned by the module.
        let msg = unsafe {
            std::str::from_utf8(slice(bb_last_error(&mut len), len))
                .unwrap()
                .to_string()
        };
        assert!(msg.contains("nope"), "{msg}");
    }
}
