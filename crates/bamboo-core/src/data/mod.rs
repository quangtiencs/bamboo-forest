//! Zero-copy, strided column views and the [`Dataset`] container.
//!
//! A view borrows the caller's buffer and addresses element `i` at
//! `offset + i * stride`. This lets a C-ordered matrix (stride = n_cols), an
//! F-ordered matrix (stride = 1), a pandas/polars column, or one dimension of a
//! 2-D vector column be consumed without copying.

use crate::error::{BambooError, Result, ensure_data};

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
        .ok_or_else(|| BambooError::InvalidData("view index overflow".into()))?;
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
    n_rows: usize,
}

impl<'a> Dataset<'a> {
    /// Empty dataset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a column; all columns must have the same length.
    pub fn push(&mut self, name: impl Into<String>, column: ColumnData<'a>) -> Result<()> {
        if self.columns.is_empty() {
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn categorical_missing() {
        let codes = [0, -1, 5, 2];
        let v = CategoricalView::from_i32(&codes, 3);
        assert_eq!(v.get(0), Some(0));
        assert_eq!(v.get(1), None);
        assert_eq!(v.get(2), None);
        assert_eq!(v.get(3), Some(2));
    }
}
