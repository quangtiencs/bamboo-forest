//! Zero-copy, strided column views and the [`Dataset`] container.
//!
//! A view borrows the caller's buffer and addresses element `i` at
//! `offset + i * stride`. This lets a C-ordered matrix (stride = n_cols), an
//! F-ordered matrix (stride = 1), a pandas/polars column, or one dimension of a
//! 2-D vector column be consumed without copying.

use crate::error::{BambooForestError, Result, ensure_data};

/// A borrowed numeric buffer of one of the supported element types.
#[derive(Debug, Clone, Copy)]
pub enum NumericBuffer<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
}

impl NumericBuffer<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(b) => b.len(),
            Self::F64(b) => b.len(),
            Self::I32(b) => b.len(),
            Self::I64(b) => b.len(),
            Self::U8(b) => b.len(),
        }
    }
}

fn check_bounds(buf_len: usize, offset: usize, stride: usize, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let last = (len - 1)
        .checked_mul(stride)
        .and_then(|x| x.checked_add(offset))
        .ok_or_else(|| BambooForestError::InvalidData("view index overflow".into()))?;
    ensure_data!(
        last < buf_len,
        "strided view out of bounds ({last} >= {buf_len})"
    );
    Ok(())
}

/// A strided view of numeric values. Missing values are NaN.
#[derive(Debug, Clone, Copy)]
pub struct NumericView<'a> {
    data: NumericBuffer<'a>,
    offset: usize,
    stride: usize,
    len: usize,
}

impl<'a> NumericView<'a> {
    /// Create a checked strided view.
    pub fn new(data: NumericBuffer<'a>, offset: usize, stride: usize, len: usize) -> Result<Self> {
        check_bounds(data.len(), offset, stride, len)?;
        Ok(Self {
            data,
            offset,
            stride,
            len,
        })
    }

    /// Contiguous view of an `f64` slice.
    pub fn from_f64(data: &'a [f64]) -> Self {
        Self {
            data: NumericBuffer::F64(data),
            offset: 0,
            stride: 1,
            len: data.len(),
        }
    }

    /// Contiguous view of an `f32` slice.
    pub fn from_f32(data: &'a [f32]) -> Self {
        Self {
            data: NumericBuffer::F32(data),
            offset: 0,
            stride: 1,
            len: data.len(),
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the view has no rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Value of row `i` as `f64` (NaN = missing).
    #[inline]
    pub fn get(&self, i: usize) -> f64 {
        let j = self.offset + i * self.stride;
        match self.data {
            NumericBuffer::F32(b) => b[j] as f64,
            NumericBuffer::F64(b) => b[j],
            NumericBuffer::I32(b) => b[j] as f64,
            NumericBuffer::I64(b) => b[j] as f64,
            NumericBuffer::U8(b) => b[j] as f64,
        }
    }
}

/// A strided view of integer category codes. Negative codes are missing.
#[derive(Debug, Clone, Copy)]
pub struct CategoricalView<'a> {
    data: NumericBuffer<'a>,
    offset: usize,
    stride: usize,
    len: usize,
    /// Number of known categories: valid codes are `0..cardinality`.
    pub cardinality: u32,
}

impl<'a> CategoricalView<'a> {
    /// Create a checked view. Float buffers are accepted (NaN = missing).
    pub fn new(
        data: NumericBuffer<'a>,
        offset: usize,
        stride: usize,
        len: usize,
        cardinality: u32,
    ) -> Result<Self> {
        check_bounds(data.len(), offset, stride, len)?;
        Ok(Self {
            data,
            offset,
            stride,
            len,
            cardinality,
        })
    }

    /// Contiguous view of `i32` codes.
    pub fn from_i32(data: &'a [i32], cardinality: u32) -> Self {
        Self {
            data: NumericBuffer::I32(data),
            offset: 0,
            stride: 1,
            len: data.len(),
            cardinality,
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the view has no rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Category code of row `i`, or `None` when missing / out of range.
    #[inline]
    pub fn get(&self, i: usize) -> Option<u32> {
        let j = self.offset + i * self.stride;
        let v: i64 = match self.data {
            NumericBuffer::F32(b) => {
                let x = b[j];
                if x.is_nan() { -1 } else { x as i64 }
            }
            NumericBuffer::F64(b) => {
                let x = b[j];
                if x.is_nan() { -1 } else { x as i64 }
            }
            NumericBuffer::I32(b) => b[j] as i64,
            NumericBuffer::I64(b) => b[j],
            NumericBuffer::U8(b) => b[j] as i64,
        };
        if v < 0 || v >= self.cardinality as i64 {
            None
        } else {
            Some(v as u32)
        }
    }
}

/// Value offsets of a text column (Arrow `utf8` / `large_utf8` layout).
#[derive(Debug, Clone, Copy)]
pub enum Offsets<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl Offsets<'_> {
    fn len(&self) -> usize {
        match self {
            Self::I32(o) => o.len(),
            Self::I64(o) => o.len(),
        }
    }

    #[inline]
    fn get(&self, i: usize) -> i64 {
        match self {
            Self::I32(o) => o[i] as i64,
            Self::I64(o) => o[i],
        }
    }
}

/// A borrowed column of UTF-8 strings in the Arrow layout: value `i` is
/// `data[offsets[i]..offsets[i + 1]]`, missing where its validity bit is 0.
///
/// Text columns are not features: feature pipelines derive features from them.
#[derive(Debug, Clone, Copy)]
pub struct TextView<'a> {
    data: &'a [u8],
    offsets: Offsets<'a>,
    /// LSB-first validity bitmap (`None`: no missing value).
    validity: Option<&'a [u8]>,
    len: usize,
}

impl<'a> TextView<'a> {
    /// Create a checked view (offsets non-decreasing and in bounds, values UTF-8).
    pub fn new(
        data: &'a [u8],
        offsets: Offsets<'a>,
        validity: Option<&'a [u8]>,
        len: usize,
    ) -> Result<Self> {
        ensure_data!(
            offsets.len() == len + 1,
            "text offsets must have len + 1 entries"
        );
        if let Some(v) = validity {
            ensure_data!(v.len() * 8 >= len, "text validity bitmap too short");
        }
        let view = Self {
            data,
            offsets,
            validity,
            len,
        };
        let mut prev = offsets.get(0);
        ensure_data!(prev >= 0, "negative text offset");
        for i in 1..=len {
            let o = offsets.get(i);
            ensure_data!(
                o >= prev && o as usize <= data.len(),
                "text offsets out of order or out of bounds"
            );
            prev = o;
        }
        for i in 0..len {
            let (a, b) = (offsets.get(i) as usize, offsets.get(i + 1) as usize);
            ensure_data!(
                std::str::from_utf8(&data[a..b]).is_ok(),
                "text value {i} is not valid UTF-8"
            );
        }
        Ok(view)
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Text of row `i` (`None` when missing).
    #[inline]
    pub fn get(&self, i: usize) -> Option<&'a str> {
        if let Some(v) = self.validity
            && v[i / 8] >> (i % 8) & 1 == 0
        {
            return None;
        }
        let (a, b) = (
            self.offsets.get(i) as usize,
            self.offsets.get(i + 1) as usize,
        );
        // Checked as UTF-8 by `new`.
        std::str::from_utf8(&self.data[a..b]).ok()
    }
}

/// Owned text column, for bindings that cannot lend Arrow buffers.
#[derive(Debug, Clone, Default)]
pub struct TextBuffer {
    data: Vec<u8>,
    offsets: Vec<i64>,
    validity: Vec<u8>,
    len: usize,
}

impl TextBuffer {
    /// Build from optional strings (`None` = missing).
    pub fn from_values<'s>(values: impl IntoIterator<Item = Option<&'s str>>) -> Self {
        let mut b = Self {
            offsets: vec![0],
            ..Self::default()
        };
        for v in values {
            if b.len % 8 == 0 {
                b.validity.push(0);
            }
            if let Some(s) = v {
                b.data.extend_from_slice(s.as_bytes());
                b.validity[b.len / 8] |= 1 << (b.len % 8);
            }
            b.offsets.push(b.data.len() as i64);
            b.len += 1;
        }
        b
    }

    /// Borrow as a view.
    pub fn view(&self) -> TextView<'_> {
        TextView {
            data: &self.data,
            offsets: Offsets::I64(&self.offsets),
            validity: Some(&self.validity),
            len: self.len,
        }
    }
}

/// Semantic type of a feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureKind {
    /// Ordered real values.
    Numerical,
    /// Unordered codes `0..cardinality`.
    Categorical { cardinality: u32 },
}

/// The data of one column.
#[derive(Debug, Clone, Copy)]
pub enum ColumnData<'a> {
    Numerical(NumericView<'a>),
    Categorical(CategoricalView<'a>),
}

impl ColumnData<'_> {
    /// Number of rows.
    pub fn len(&self) -> usize {
        match self {
            Self::Numerical(v) => v.len(),
            Self::Categorical(v) => v.len(),
        }
    }

    /// True when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The feature kind of this column.
    pub fn kind(&self) -> FeatureKind {
        match self {
            Self::Numerical(_) => FeatureKind::Numerical,
            Self::Categorical(v) => FeatureKind::Categorical {
                cardinality: v.cardinality,
            },
        }
    }

    /// Value as `f64`: numerical value, or category code (NaN when missing).
    #[inline]
    pub fn value(&self, row: usize) -> f64 {
        match self {
            Self::Numerical(v) => v.get(row),
            Self::Categorical(v) => v.get(row).map_or(f64::NAN, |c| c as f64),
        }
    }
}

/// Check optional sample weights of `n_rows` rows: one finite, non-negative
/// value per row, not all zero. `what` names them in errors (e.g.
/// `"eval sample_weight"`).
pub fn check_sample_weight(weights: Option<&[f64]>, n_rows: usize, what: &str) -> Result<()> {
    let Some(w) = weights else {
        return Ok(());
    };
    ensure_data!(
        w.len() == n_rows,
        "{what} has {} values for {n_rows} rows",
        w.len()
    );
    ensure_data!(
        w.iter().all(|v| v.is_finite() && *v >= 0.0),
        "{what} must be finite and >= 0"
    );
    ensure_data!(
        n_rows == 0 || w.iter().any(|&v| v > 0.0),
        "{what} must have a positive value"
    );
    Ok(())
}

/// Name and kind of a feature, stored inside fitted models.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureSpec {
    pub name: String,
    pub kind: FeatureKind,
}

/// A set of equally long feature columns. Borrows all data.
#[derive(Debug, Clone, Default)]
pub struct Dataset<'a> {
    names: Vec<String>,
    columns: Vec<ColumnData<'a>>,
    /// Text columns (not features; read by feature pipelines).
    texts: Vec<(String, TextView<'a>)>,
    n_rows: usize,
}

impl<'a> Dataset<'a> {
    /// Empty dataset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a column; all columns must have the same length.
    pub fn push(&mut self, name: impl Into<String>, column: ColumnData<'a>) -> Result<()> {
        if self.columns.is_empty() && self.texts.is_empty() {
            self.n_rows = column.len();
        } else {
            ensure_data!(
                column.len() == self.n_rows,
                "column length {} != {} rows",
                column.len(),
                self.n_rows
            );
        }
        self.names.push(name.into());
        self.columns.push(column);
        Ok(())
    }

    /// Append a text column; it must have as many rows as the other columns.
    pub fn push_text(&mut self, name: impl Into<String>, text: TextView<'a>) -> Result<()> {
        if self.columns.is_empty() && self.texts.is_empty() {
            self.n_rows = text.len();
        } else {
            ensure_data!(
                text.len() == self.n_rows,
                "text column length {} != {} rows",
                text.len(),
                self.n_rows
            );
        }
        self.texts.push((name.into(), text));
        Ok(())
    }

    /// Text columns, in order.
    pub fn texts(&self) -> &[(String, TextView<'a>)] {
        &self.texts
    }

    /// View a dense row-major (C order) `f64` matrix as numerical columns.
    pub fn from_row_major_f64(data: &'a [f64], n_rows: usize, n_cols: usize) -> Result<Self> {
        ensure_data!(data.len() == n_rows * n_cols, "matrix size mismatch");
        let mut ds = Self::new();
        for c in 0..n_cols {
            let v = NumericView::new(NumericBuffer::F64(data), c, n_cols, n_rows)?;
            ds.push(format!("f{c}"), ColumnData::Numerical(v))?;
        }
        ds.n_rows = n_rows;
        Ok(ds)
    }

    /// View a dense row-major (C order) `f32` matrix as numerical columns.
    pub fn from_row_major_f32(data: &'a [f32], n_rows: usize, n_cols: usize) -> Result<Self> {
        ensure_data!(data.len() == n_rows * n_cols, "matrix size mismatch");
        let mut ds = Self::new();
        for c in 0..n_cols {
            let v = NumericView::new(NumericBuffer::F32(data), c, n_cols, n_rows)?;
            ds.push(format!("f{c}"), ColumnData::Numerical(v))?;
        }
        ds.n_rows = n_rows;
        Ok(ds)
    }

    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of feature columns.
    pub fn n_features(&self) -> usize {
        self.columns.len()
    }

    /// Column `j`.
    #[inline]
    pub fn column(&self, j: usize) -> &ColumnData<'a> {
        &self.columns[j]
    }

    /// All columns.
    pub fn columns(&self) -> &[ColumnData<'a>] {
        &self.columns
    }

    /// Column names.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Feature specifications (name + kind) of all columns.
    pub fn specs(&self) -> Vec<FeatureSpec> {
        self.names
            .iter()
            .zip(&self.columns)
            .map(|(n, c)| FeatureSpec {
                name: n.clone(),
                kind: c.kind(),
            })
            .collect()
    }

    /// Check that this dataset is compatible with the schema a model was trained on.
    pub fn check_schema(&self, specs: &[FeatureSpec]) -> Result<()> {
        ensure_data!(
            self.n_features() == specs.len(),
            "expected {} features, got {}",
            specs.len(),
            self.n_features()
        );
        for (j, (c, s)) in self.columns.iter().zip(specs).enumerate() {
            let ok = matches!(
                (c.kind(), s.kind),
                (FeatureKind::Numerical, FeatureKind::Numerical)
                    | (
                        FeatureKind::Categorical { .. },
                        FeatureKind::Categorical { .. }
                    )
            );
            ensure_data!(
                ok,
                "feature {j} ('{}') has kind {:?}, expected {:?}",
                s.name,
                c.kind(),
                s.kind
            );
        }
        Ok(())
    }

    /// Copy the feature columns of `rows` (in that order); text columns are not
    /// copied. Categories keep their cardinality, so the copy has this
    /// dataset's schema; numbers are stored as `f64`.
    pub fn take_rows(&self, rows: &[usize]) -> RowSubset {
        let columns = self
            .columns
            .iter()
            .map(|c| match c {
                ColumnData::Numerical(v) => {
                    OwnedColumn::Numerical(rows.iter().map(|&i| v.get(i)).collect())
                }
                ColumnData::Categorical(v) => OwnedColumn::Categorical(
                    rows.iter()
                        .map(|&i| v.get(i).map_or(-1, |code| code as i32))
                        .collect(),
                    v.cardinality,
                ),
            })
            .collect();
        RowSubset {
            names: self.names.clone(),
            columns,
        }
    }
}

/// Owned copies of some rows of a dataset (see [`Dataset::take_rows`]).
#[derive(Debug, Clone)]
pub struct RowSubset {
    names: Vec<String>,
    columns: Vec<OwnedColumn>,
}

#[derive(Debug, Clone)]
enum OwnedColumn {
    Numerical(Vec<f64>),
    Categorical(Vec<i32>, u32),
}

impl RowSubset {
    /// A dataset viewing the copied rows.
    pub fn dataset(&self) -> Dataset<'_> {
        let mut ds = Dataset::new();
        for (name, c) in self.names.iter().zip(&self.columns) {
            let column = match c {
                OwnedColumn::Numerical(v) => ColumnData::Numerical(NumericView::from_f64(v)),
                OwnedColumn::Categorical(v, card) => {
                    ColumnData::Categorical(CategoricalView::from_i32(v, *card))
                }
            };
            ds.push(name.clone(), column)
                .expect("copied columns have equal lengths");
        }
        ds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_weights_are_checked() {
        assert!(check_sample_weight(None, 3, "w").is_ok());
        assert!(check_sample_weight(Some(&[1.0, 0.0, 2.0]), 3, "w").is_ok());
        for bad in [
            &[1.0, 2.0][..],
            &[1.0, -1.0, 1.0],
            &[1.0, f64::NAN, 1.0],
            &[0.0; 3],
        ] {
            assert!(check_sample_weight(Some(bad), 3, "w").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn strided_views_read_row_major() {
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3 rows x 2 cols
        let ds = Dataset::from_row_major_f64(&m, 3, 2).unwrap();
        assert_eq!(ds.column(1).value(2), 6.0);
        assert_eq!(ds.column(0).value(1), 3.0);
    }

    #[test]
    fn out_of_bounds_is_rejected() {
        let m = [1.0f64; 5];
        assert!(NumericView::new(NumericBuffer::F64(&m), 1, 2, 3).is_err());
    }

    #[test]
    fn text_views() {
        let b = TextBuffer::from_values([Some("héllo"), None, Some("")]);
        let v = b.view();
        assert_eq!(
            (v.get(0), v.get(1), v.get(2)),
            (Some("héllo"), None, Some(""))
        );
        let data = b"abcd";
        assert!(TextView::new(data, Offsets::I32(&[0, 2, 4]), None, 2).is_ok());
        assert!(TextView::new(data, Offsets::I32(&[0, 3, 2]), None, 2).is_err());
        assert!(TextView::new(data, Offsets::I32(&[0, 5]), None, 1).is_err());
        assert!(TextView::new(&[0xff], Offsets::I32(&[0, 1]), None, 1).is_err());
        let mut ds = Dataset::new();
        ds.push_text("t", v).unwrap();
        assert_eq!(ds.n_rows(), 3);
        assert_eq!(ds.n_features(), 0);
    }

    #[test]
    fn categorical_missing() {
        let codes = [0, -1, 5, 2];
        let v = CategoricalView::from_i32(&codes, 3);
        assert_eq!(v.get(0), Some(0));
        assert_eq!(v.get(1), None);
        assert_eq!(v.get(2), None);
        assert_eq!(v.get(3), Some(2));
    }

    #[test]
    fn take_rows_copies_values_and_keeps_the_schema() {
        let num = [1.0f32, f32::NAN, 3.0, 4.0];
        let codes = [0i32, 5, -1, 2];
        let mut ds = Dataset::new();
        ds.push("x", ColumnData::Numerical(NumericView::from_f32(&num)))
            .unwrap();
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 3)),
        )
        .unwrap();
        let text = TextBuffer::from_values([Some("a"), None, Some("b"), Some("c")]);
        ds.push_text("t", text.view()).unwrap();
        let sub = ds.take_rows(&[3, 1, 0]);
        let d = sub.dataset();
        assert_eq!(d.n_rows(), 3);
        assert_eq!(d.specs(), ds.specs());
        assert!(d.texts().is_empty());
        assert_eq!(d.column(0).value(0), 4.0);
        assert!(d.column(0).value(1).is_nan());
        // Codes out of range are missing, as in the source.
        assert!(d.column(1).value(1).is_nan());
        assert_eq!(d.column(1).value(0), 2.0);
        assert_eq!(d.column(1).value(2), 0.0);
    }
}
