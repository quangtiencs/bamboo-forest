//! Arrow input through the Arrow PyCapsule interface (C data / C stream
//! interface): any object with `__arrow_c_stream__` or `__arrow_c_array__`
//! (pyarrow, polars, pandas >= 2.2, DuckDB, nanoarrow, ...).
//!
//! Columns become numpy arrays for the Python data adapter:
//!
//! * numerical columns of a zero-copy dtype (float64/32, int64/32, uint8) without
//!   nulls, in one chunk, are *views* of the Arrow buffers (read-only; they keep
//!   the imported arrays alive); other numbers, booleans and chunked columns are
//!   copied to float64 with NaN for nulls;
//! * strings (`utf8`, `large_utf8`, `utf8_view`) and dictionary-encoded strings
//!   become lists of `str` / `None`;
//! * fixed-size lists of numbers become 2-D arrays (vector columns), zero-copy
//!   under the same conditions.

use std::ffi::{CStr, c_char, c_int, c_void};

use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyList, PyTuple};

/// `struct ArrowSchema` of the C data interface.
#[repr(C)]
struct FfiSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut FfiSchema,
    dictionary: *mut FfiSchema,
    release: Option<unsafe extern "C" fn(*mut FfiSchema)>,
    private_data: *mut c_void,
}

/// `struct ArrowArray` of the C data interface.
#[repr(C)]
struct FfiArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut FfiArray,
    dictionary: *mut FfiArray,
    release: Option<unsafe extern "C" fn(*mut FfiArray)>,
    private_data: *mut c_void,
}

/// `struct ArrowArrayStream` of the C stream interface.
#[repr(C)]
struct FfiStream {
    get_schema: Option<unsafe extern "C" fn(*mut FfiStream, *mut FfiSchema) -> c_int>,
    get_next: Option<unsafe extern "C" fn(*mut FfiStream, *mut FfiArray) -> c_int>,
    get_last_error: Option<unsafe extern "C" fn(*mut FfiStream) -> *const c_char>,
    release: Option<unsafe extern "C" fn(*mut FfiStream)>,
    private_data: *mut c_void,
}

fn empty_schema() -> FfiSchema {
    FfiSchema {
        format: std::ptr::null(),
        name: std::ptr::null(),
        metadata: std::ptr::null(),
        flags: 0,
        n_children: 0,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: None,
        private_data: std::ptr::null_mut(),
    }
}

fn empty_array() -> FfiArray {
    FfiArray {
        length: 0,
        null_count: 0,
        offset: 0,
        n_buffers: 0,
        n_children: 0,
        buffers: std::ptr::null_mut(),
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: None,
        private_data: std::ptr::null_mut(),
    }
}

/// Imported schema and record batches, released on drop. Zero-copy numpy views
/// hold a reference to it.
#[pyclass(module = "bamboo._core", frozen)]
pub struct ArrowOwner {
    schema: Box<FfiSchema>,
    /// Moved freely: the C data interface allows moving the base structures.
    batches: Vec<FfiArray>,
}

// SAFETY: the structures are immutable after import, and the C data interface
// allows releasing them from any thread.
unsafe impl Send for ArrowOwner {}
// SAFETY: as above; only shared reads happen after import.
unsafe impl Sync for ArrowOwner {}

impl Drop for ArrowOwner {
    fn drop(&mut self) {
        for b in &mut self.batches {
            if let Some(release) = b.release {
                // SAFETY: we own the moved-out array and release it exactly once.
                unsafe { release(b) };
            }
        }
        if let Some(release) = self.schema.release {
            // SAFETY: we own the moved-out schema and release it exactly once.
            unsafe { release(&mut *self.schema) };
        }
    }
}

fn err(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

/// Move the structure out of a capsule (the producer's copy is marked released,
/// as the PyCapsule interface prescribes).
///
/// # Safety
/// The capsule must hold a `T` whose first-class `release` field is cleared by
/// `mark_released`.
unsafe fn take<T>(
    capsule: &Bound<'_, PyAny>,
    name: &CStr,
    mark_released: impl FnOnce(&mut T),
) -> PyResult<Box<T>> {
    let capsule = capsule
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("expected an Arrow PyCapsule"))?;
    let ptr = capsule.pointer_checked(Some(name))?.cast::<T>().as_ptr();
    // SAFETY: the capsule named `name` holds a valid `T` (PyCapsule interface).
    let value = unsafe { std::ptr::read(ptr) };
    // SAFETY: same pointer; marking it released stops the capsule destructor
    // from releasing what we now own.
    mark_released(unsafe { &mut *ptr });
    Ok(Box::new(value))
}

/// Import the record batches of an Arrow-compatible object.
fn import(obj: &Bound<'_, PyAny>) -> PyResult<ArrowOwner> {
    if obj.hasattr("__arrow_c_stream__")? {
        let capsule = obj.call_method0("__arrow_c_stream__")?;
        // SAFETY: an `arrow_array_stream` capsule holds an `ArrowArrayStream`.
        let mut stream =
            unsafe { take::<FfiStream>(&capsule, c"arrow_array_stream", |s| s.release = None)? };
        let result = read_stream(&mut stream);
        if let Some(release) = stream.release {
            // SAFETY: we own the moved-out stream; its batches stay valid after.
            unsafe { release(&mut *stream) };
        }
        return result;
    }
    if obj.hasattr("__arrow_c_array__")? {
        let pair = obj.call_method0("__arrow_c_array__")?;
        let pair = pair.cast::<PyTuple>()?;
        // SAFETY: the capsules hold an `ArrowSchema` and an `ArrowArray`.
        let schema = unsafe {
            take::<FfiSchema>(&pair.get_item(0)?, c"arrow_schema", |s| s.release = None)?
        };
        // SAFETY: as above.
        let array =
            unsafe { take::<FfiArray>(&pair.get_item(1)?, c"arrow_array", |a| a.release = None)? };
        return Ok(ArrowOwner {
            schema,
            batches: vec![*array],
        });
    }
    Err(PyTypeError::new_err(
        "expected an object implementing the Arrow PyCapsule interface",
    ))
}

fn read_stream(stream: &mut FfiStream) -> PyResult<ArrowOwner> {
    let error = |stream: &mut FfiStream, code: c_int| {
        let detail = stream
            .get_last_error
            // SAFETY: the producer returns null or a NUL-terminated message.
            .map(|f| unsafe { f(stream) })
            .filter(|p| !p.is_null())
            // SAFETY: non-null, NUL-terminated (checked above).
            .map(|p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
            .unwrap_or_default();
        err(format!("Arrow stream error {code}: {detail}"))
    };
    let mut schema = Box::new(empty_schema());
    let get_schema = stream
        .get_schema
        .ok_or_else(|| err("Arrow stream without get_schema"))?;
    // SAFETY: valid stream; `schema` is writable.
    let rc = unsafe { get_schema(stream, &mut *schema) };
    if rc != 0 {
        return Err(error(stream, rc));
    }
    let mut owner = ArrowOwner {
        schema,
        batches: Vec::new(),
    };
    let get_next = stream
        .get_next
        .ok_or_else(|| err("Arrow stream without get_next"))?;
    loop {
        let mut array = Box::new(empty_array());
        // SAFETY: valid stream; `array` is writable.
        let rc = unsafe { get_next(stream, &mut *array) };
        if rc != 0 {
            return Err(error(stream, rc));
        }
        if array.release.is_none() {
            return Ok(owner);
        }
        owner.batches.push(*array);
    }
}

/// A view of one column chunk: the array and the logical rows it covers.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    array: &'a FfiArray,
    /// Index of the first row in the array's buffers.
    start: usize,
    len: usize,
}

impl<'a> Chunk<'a> {
    fn buffer<T>(&self, i: usize, n: usize) -> PyResult<&'a [T]> {
        if i >= self.array.n_buffers as usize {
            return Err(err("Arrow array with too few buffers"));
        }
        // SAFETY: `buffers` has `n_buffers` entries (C data interface).
        let p = unsafe { *self.array.buffers.add(i) } as *const T;
        if n == 0 {
            return Ok(&[]);
        }
        if p.is_null() || !(p as usize).is_multiple_of(std::mem::align_of::<T>()) {
            return Err(err("Arrow buffer is null or misaligned"));
        }
        // SAFETY: buffer `i` holds at least `n` values of `T` for this array's
        // type and length (the caller derives `n` from the layout).
        Ok(unsafe { std::slice::from_raw_parts(p, n) })
    }

    /// Validity of row `j` (relative to the chunk).
    fn valid_fn(&self) -> PyResult<impl Fn(usize) -> bool + 'a> {
        let start = self.start;
        let bits: Option<&'a [u8]> = if self.array.null_count == 0 {
            None
        } else {
            // SAFETY: buffer 0 is the validity bitmap (may be null: all valid).
            let p = unsafe { *self.array.buffers } as *const u8;
            if p.is_null() {
                None
            } else {
                let n = (start + self.len).div_ceil(8);
                // SAFETY: the bitmap covers `offset + length` bits.
                Some(unsafe { std::slice::from_raw_parts(p, n) })
            }
        };
        Ok(move |j: usize| {
            bits.is_none_or(|b| {
                let i = start + j;
                b[i / 8] >> (i % 8) & 1 == 1
            })
        })
    }

    fn has_nulls(&self) -> bool {
        // SAFETY: buffer 0 is the validity bitmap pointer.
        self.array.null_count != 0 && !unsafe { *self.array.buffers }.is_null()
    }
}

fn format_of(schema: &FfiSchema) -> PyResult<&str> {
    if schema.format.is_null() {
        return Err(err("Arrow schema without format"));
    }
    // SAFETY: non-null NUL-terminated format string (C data interface).
    unsafe { CStr::from_ptr(schema.format) }
        .to_str()
        .map_err(|_| err("Arrow format is not UTF-8"))
}

/// Element `j` of a primitive chunk as f64, for the formats [`is_number`] accepts.
fn numbers(c: Chunk<'_>, fmt: &str, out: &mut Vec<f64>) -> PyResult<()> {
    let valid = c.valid_fn()?;
    let n = c.start + c.len;
    macro_rules! push {
        ($t:ty) => {{
            let data: &[$t] = c.buffer(1, n)?;
            out.extend((0..c.len).map(|j| {
                if valid(j) {
                    data[c.start + j] as f64
                } else {
                    f64::NAN
                }
            }));
        }};
    }
    match fmt {
        "g" => push!(f64),
        "f" => push!(f32),
        "l" => push!(i64),
        "i" => push!(i32),
        "s" => push!(i16),
        "c" => push!(i8),
        "L" => push!(u64),
        "I" => push!(u32),
        "S" => push!(u16),
        "C" => push!(u8),
        "b" => {
            let bits: &[u8] = c.buffer(1, n.div_ceil(8))?;
            out.extend((0..c.len).map(|j| {
                let i = c.start + j;
                if valid(j) {
                    f64::from(bits[i / 8] >> (i % 8) & 1)
                } else {
                    f64::NAN
                }
            }));
        }
        _ => return Err(err(format!("not a numeric Arrow format '{fmt}'"))),
    }
    Ok(())
}

fn is_number(fmt: &str) -> bool {
    matches!(
        fmt,
        "g" | "f" | "l" | "i" | "s" | "c" | "L" | "I" | "S" | "C" | "b"
    )
}

/// Strings of a `utf8` / `large_utf8` / `utf8_view` chunk.
fn strings<'a>(c: Chunk<'a>, fmt: &str) -> PyResult<Vec<Option<&'a str>>> {
    let valid = c.valid_fn()?;
    let n = c.start + c.len;
    let utf8 = |b: &'a [u8]| std::str::from_utf8(b).map_err(|_| err("Arrow string is not UTF-8"));
    let mut out = Vec::with_capacity(c.len);
    match fmt {
        "u" | "U" => {
            let offsets: Vec<usize> = if fmt == "u" {
                let o: &[i32] = c.buffer(1, n + 1)?;
                o[c.start..].iter().map(|&x| x as usize).collect()
            } else {
                let o: &[i64] = c.buffer(1, n + 1)?;
                o[c.start..].iter().map(|&x| x as usize).collect()
            };
            let end = offsets.last().copied().unwrap_or(0);
            let data: &[u8] = c.buffer(2, end)?;
            for j in 0..c.len {
                if valid(j) {
                    let (a, b) = (offsets[j], offsets[j + 1]);
                    if a > b || b > data.len() {
                        return Err(err("invalid Arrow string offsets"));
                    }
                    out.push(Some(utf8(&data[a..b])?));
                } else {
                    out.push(None);
                }
            }
        }
        "vu" => {
            let views: &[u128] = c.buffer(1, n)?;
            let n_data = (c.array.n_buffers as usize).saturating_sub(3);
            let sizes: &[i64] = c.buffer(2 + n_data, n_data)?;
            let data = (0..n_data)
                .map(|k| c.buffer::<u8>(2 + k, sizes[k] as usize))
                .collect::<PyResult<Vec<_>>>()?;
            for j in 0..c.len {
                if !valid(j) {
                    out.push(None);
                    continue;
                }
                let view = &views[c.start + j];
                // SAFETY: a view is 16 plain bytes.
                let bytes: &'a [u8; 16] = unsafe { &*(view as *const u128 as *const [u8; 16]) };
                let len = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
                let s = if len <= 12 {
                    &bytes[4..4 + len]
                } else {
                    let k = i32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                    let o = i32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                    data.get(k)
                        .and_then(|d| d.get(o..o + len))
                        .ok_or_else(|| err("invalid Arrow string view"))?
                };
                out.push(Some(utf8(s)?));
            }
        }
        _ => return Err(err(format!("not a string Arrow format '{fmt}'"))),
    }
    Ok(out)
}

fn is_string(fmt: &str) -> bool {
    matches!(fmt, "u" | "U" | "vu")
}

/// Dictionary indices of a chunk, `None` for nulls.
fn indices(c: Chunk<'_>, fmt: &str) -> PyResult<Vec<Option<usize>>> {
    let mut v = Vec::with_capacity(c.len);
    numbers(c, fmt, &mut v)?;
    Ok(v.into_iter()
        .map(|x| (!x.is_nan()).then_some(x as usize))
        .collect())
}

/// Child `k` of a struct / list array (the parent's row range is not applied).
fn child(a: &FfiArray, k: usize) -> PyResult<&FfiArray> {
    if k >= a.n_children as usize || a.children.is_null() {
        return Err(err("Arrow array with too few children"));
    }
    // SAFETY: `children` has `n_children` valid pointers (C data interface).
    Ok(unsafe { &**a.children.add(k) })
}

fn child_schema(s: &FfiSchema, k: usize) -> PyResult<&FfiSchema> {
    if k >= s.n_children as usize || s.children.is_null() {
        return Err(err("Arrow schema with too few children"));
    }
    // SAFETY: as in [`child`].
    Ok(unsafe { &**s.children.add(k) })
}

/// A read-only numpy view owned by `owner`.
fn readonly<'py>(a: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    a.getattr("flags")?.setattr("writeable", false)?;
    Ok(a)
}

/// Convert column `k` of every batch into a Python value.
fn column<'py>(
    py: Python<'py>,
    owner: &Bound<'py, ArrowOwner>,
    k: usize,
) -> PyResult<(String, Bound<'py, PyAny>)> {
    let o = owner.get();
    let schema = child_schema(&o.schema, k)?;
    let name = if schema.name.is_null() {
        format!("f{k}")
    } else {
        // SAFETY: non-null NUL-terminated name.
        unsafe { CStr::from_ptr(schema.name) }
            .to_string_lossy()
            .into_owned()
    };
    let chunks = o
        .batches
        .iter()
        .map(|b| {
            let a = child(b, k)?;
            Ok(Chunk {
                array: a,
                start: (b.offset + a.offset) as usize,
                len: b.length as usize,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let n: usize = chunks.iter().map(|c| c.len).sum();
    let fmt = format_of(schema)?;
    let unsupported = |fmt: &str| {
        err(format!(
            "column '{name}': unsupported Arrow type (format '{fmt}'); cast it to a \
             number, a string or a fixed-size list of numbers"
        ))
    };
    if !schema.dictionary.is_null() {
        // SAFETY: non-null dictionary schema.
        let dict_schema = unsafe { &*schema.dictionary };
        let value_fmt = format_of(dict_schema)?;
        if !is_string(value_fmt) {
            return Err(unsupported(value_fmt));
        }
        let mut values: Vec<Option<&str>> = Vec::with_capacity(n);
        for c in &chunks {
            if c.array.dictionary.is_null() {
                return Err(err(format!(
                    "column '{name}': dictionary array without values"
                )));
            }
            // SAFETY: non-null dictionary array.
            let d = unsafe { &*c.array.dictionary };
            let dict = strings(
                Chunk {
                    array: d,
                    start: d.offset as usize,
                    len: d.length as usize,
                },
                value_fmt,
            )?;
            for i in indices(*c, fmt)? {
                values.push(match i {
                    Some(i) => *dict
                        .get(i)
                        .ok_or_else(|| err(format!("column '{name}': bad dictionary index")))?,
                    None => None,
                });
            }
        }
        return Ok((name, PyList::new(py, values)?.into_any()));
    }
    if is_string(fmt) {
        let mut values = Vec::with_capacity(n);
        for c in &chunks {
            values.extend(strings(*c, fmt)?);
        }
        return Ok((name, PyList::new(py, values)?.into_any()));
    }
    if is_number(fmt) {
        if let [c] = chunks.as_slice()
            && !c.has_nulls()
            && c.len > 0
            && let Some(a) = zero_copy_1d(owner, *c, fmt)?
        {
            return Ok((name, a));
        }
        let mut out = Vec::with_capacity(n);
        for c in &chunks {
            numbers(*c, fmt, &mut out)?;
        }
        return Ok((name, out.into_pyarray(py).into_any()));
    }
    if let Some(width) = fmt.strip_prefix("+w:") {
        let width: usize = width
            .parse()
            .map_err(|_| err(format!("column '{name}': bad fixed-size list format")))?;
        let item = child_schema(schema, 0)?;
        let item_fmt = format_of(item)?;
        if !is_number(item_fmt) || !item.dictionary.is_null() {
            return Err(unsupported(fmt));
        }
        if let [c] = chunks.as_slice()
            && !c.has_nulls()
            && c.len > 0
            && width > 0
        {
            let inner = list_items(*c, width)?;
            if !inner.has_nulls()
                && let Some(a) = zero_copy_2d(owner, inner, item_fmt, c.len, width)?
            {
                return Ok((name, a));
            }
        }
        let mut out = Vec::with_capacity(n * width);
        for c in &chunks {
            let valid = c.valid_fn()?;
            let start = out.len();
            numbers(list_items(*c, width)?, item_fmt, &mut out)?;
            for j in (0..c.len).filter(|&j| !valid(j)) {
                out[start + j * width..start + (j + 1) * width].fill(f64::NAN);
            }
        }
        let arr = numpy::ndarray::Array2::from_shape_vec((n, width), out)
            .map_err(|e| err(e.to_string()))?;
        return Ok((name, arr.into_pyarray(py).into_any()));
    }
    Err(unsupported(fmt))
}

/// The items of the rows of a fixed-size list chunk.
fn list_items(c: Chunk<'_>, width: usize) -> PyResult<Chunk<'_>> {
    let a = child(c.array, 0)?;
    Ok(Chunk {
        array: a,
        start: a.offset as usize + c.start * width,
        len: c.len * width,
    })
}

/// Zero-copy 1-D view for the dtypes the core reads without conversion.
fn zero_copy_1d<'py>(
    owner: &Bound<'py, ArrowOwner>,
    c: Chunk<'_>,
    fmt: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    macro_rules! view {
        ($t:ty) => {{
            let data: &[$t] = c.buffer(1, c.start + c.len)?;
            let v = ArrayView1::from(&data[c.start..]);
            // SAFETY: the buffer lives as long as `owner`, which becomes the
            // array's base object; the view is made read-only.
            let a = unsafe { PyArray1::borrow_from_array(&v, owner.clone().into_any()) };
            Ok(Some(readonly(a.into_any())?))
        }};
    }
    match fmt {
        "g" => view!(f64),
        "f" => view!(f32),
        "l" => view!(i64),
        "i" => view!(i32),
        "C" => view!(u8),
        _ => Ok(None),
    }
}

/// Zero-copy `(rows, width)` view of the items of a fixed-size list column.
fn zero_copy_2d<'py>(
    owner: &Bound<'py, ArrowOwner>,
    items: Chunk<'_>,
    fmt: &str,
    rows: usize,
    width: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    macro_rules! view {
        ($t:ty) => {{
            let data: &[$t] = items.buffer(1, items.start + items.len)?;
            let v = ArrayView2::from_shape((rows, width), &data[items.start..])
                .map_err(|e| err(e.to_string()))?;
            // SAFETY: as in [`zero_copy_1d`].
            let a = unsafe { PyArray2::borrow_from_array(&v, owner.clone().into_any()) };
            Ok(Some(readonly(a.into_any())?))
        }};
    }
    match fmt {
        "g" => view!(f64),
        "f" => view!(f32),
        _ => Ok(None),
    }
}

/// Columns of an Arrow-compatible object (a table / record batch / stream of
/// record batches) as `(name, values)` pairs.
#[pyfunction]
pub fn arrow_columns<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let owner = Bound::new(py, import(obj)?)?;
    let o = owner.get();
    if format_of(&o.schema)? != "+s" {
        return Err(err(
            "expected a table or record batch (an Arrow struct), got another Arrow type",
        ));
    }
    if let Some(b) = o
        .batches
        .iter()
        .find(|b| b.n_children != o.schema.n_children)
    {
        return Err(err(format!(
            "Arrow batch with {} columns, schema with {}",
            b.n_children, o.schema.n_children
        )));
    }
    (0..o.schema.n_children as usize)
        .map(|k| column(py, &owner, k))
        .collect()
}
