//! Standalone categorical encoder model: ordered target statistics per column.
//!
//! Wraps [`OrderedTargetEncoder`] (CatBoost's ordered target statistics) for use
//! outside the booster, e.g. as a preprocessing step of a linear model. Every
//! input column must be categorical.
//!
//! * [`TargetEncoderModel::transform`] encodes with the statistics of the whole
//!   training set (for new data);
//! * [`TargetEncoderModel::ordered`] recomputes the leakage-free training encoding
//!   (each row sees only the rows before it in a seeded permutation), which is what
//!   a downstream model should be trained on.

use crate::data::{ColumnData, Dataset, FeatureSpec};
use crate::encoding::OrderedTargetEncoder;
use crate::error::{Result, ensure_data, ensure_param};
use crate::parallel;

/// Hyper-parameters of [`TargetEncoderModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct TargetEncoderConfig {
    /// Weight of the prior (the target mean) in every category's average.
    pub prior_weight: f64,
    pub seed: u64,
}

impl Default for TargetEncoderConfig {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            seed: 0,
        }
    }
}

/// Fitted ordered target encoder, one [`OrderedTargetEncoder`] per column.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetEncoderModel {
    pub specs: Vec<FeatureSpec>,
    pub seed: u64,
    pub encoders: Vec<OrderedTargetEncoder>,
}

/// Permutation seed of column `j` (independent permutations per column).
fn column_seed(seed: u64, j: usize) -> u64 {
    seed ^ (j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

impl TargetEncoderModel {
    /// Fit on categorical columns and a numeric target (regression or 0/1).
    pub fn fit(ds: &Dataset<'_>, y: &[f64], cfg: &TargetEncoderConfig) -> Result<Self> {
        ensure_param!(cfg.prior_weight > 0.0, "prior_weight must be > 0");
        let (encoders, _) = Self::encode_ordered(ds, y, cfg.prior_weight, cfg.seed)?;
        Ok(Self {
            specs: ds.specs(),
            seed: cfg.seed,
            encoders,
        })
    }

    fn encode_ordered(
        ds: &Dataset<'_>,
        y: &[f64],
        prior_weight: f64,
        seed: u64,
    ) -> Result<(Vec<OrderedTargetEncoder>, Vec<Vec<f64>>)> {
        let n = ds.n_rows();
        ensure_data!(n > 0, "empty dataset");
        ensure_data!(y.len() == n, "target length {} != {} rows", y.len(), n);
        ensure_data!(y.iter().all(|v| v.is_finite()), "target has NaN/inf values");
        let mut encoders = Vec::with_capacity(ds.n_features());
        let mut columns = Vec::with_capacity(ds.n_features());
        for j in 0..ds.n_features() {
            let ColumnData::Categorical(view) = ds.column(j) else {
                return Err(crate::error::BambooForestError::InvalidData(format!(
                    "target encoding needs categorical columns; feature {j} ('{}') is numerical",
                    ds.names()[j]
                )));
            };
            let mut enc = OrderedTargetEncoder::new(prior_weight)?;
            columns.push(enc.fit_transform(view, y, column_seed(seed, j))?);
            encoders.push(enc);
        }
        Ok((encoders, columns))
    }

    /// Encode with the full training statistics; row-major `n x n_features`.
    pub fn transform(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let threads = parallel::resolve_threads(n_jobs);
        let columns = parallel::map_indexed(self.encoders.len(), threads, |j| {
            match ds.column(j) {
                ColumnData::Categorical(view) => self.encoders[j].transform(view),
                // The schema check guarantees categorical columns.
                ColumnData::Numerical(_) => vec![f64::NAN; ds.n_rows()],
            }
        });
        Ok(row_major(&columns, ds.n_rows()))
    }

    /// Leakage-free (ordered) encoding of a training set `(ds, y)` with this
    /// model's prior weight and seed: equal to what fitting computed internally
    /// when `ds` and `y` are the training data.
    pub fn ordered(&self, ds: &Dataset<'_>, y: &[f64]) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let prior_weight = self.encoders.first().map_or(1.0, |e| e.prior_weight);
        let (_, columns) = Self::encode_ordered(ds, y, prior_weight, self.seed)?;
        Ok(row_major(&columns, ds.n_rows()))
    }
}

/// Hyper-parameters of [`FrequencyEncoderModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyEncoderConfig {
    /// Relative frequencies (`true`) or raw counts.
    pub normalize: bool,
}

impl Default for FrequencyEncoderConfig {
    fn default() -> Self {
        Self { normalize: true }
    }
}

/// Fitted frequency encoder: per column, the training frequency of every
/// category; the last entry is the frequency of missing (and unseen) values.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyEncoderModel {
    pub specs: Vec<FeatureSpec>,
    pub tables: Vec<Vec<f64>>,
}

impl FrequencyEncoderModel {
    /// Count the categories of every (categorical) column.
    pub fn fit(ds: &Dataset<'_>, cfg: &FrequencyEncoderConfig) -> Result<Self> {
        let n = ds.n_rows();
        ensure_data!(n > 0, "empty dataset");
        let mut tables = Vec::with_capacity(ds.n_features());
        for j in 0..ds.n_features() {
            let ColumnData::Categorical(view) = ds.column(j) else {
                return Err(crate::error::BambooForestError::InvalidData(format!(
                    "frequency encoding needs categorical columns; feature {j} ('{}') is numerical",
                    ds.names()[j]
                )));
            };
            let card = view.cardinality as usize;
            let mut t = vec![0.0; card + 1];
            for i in 0..n {
                t[view.get(i).map_or(card, |c| c as usize)] += 1.0;
            }
            if cfg.normalize {
                t.iter_mut().for_each(|v| *v /= n as f64);
            }
            tables.push(t);
        }
        Ok(Self {
            specs: ds.specs(),
            tables,
        })
    }

    /// Encode every column; row-major `n x n_features`.
    pub fn transform(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let threads = parallel::resolve_threads(n_jobs);
        let columns = parallel::map_indexed(self.tables.len(), threads, |j| {
            let t = &self.tables[j];
            let missing = t.len() - 1;
            match ds.column(j) {
                ColumnData::Categorical(view) => (0..ds.n_rows())
                    .map(|i| t[view.get(i).map_or(missing, |c| (c as usize).min(missing))])
                    .collect(),
                ColumnData::Numerical(_) => vec![f64::NAN; ds.n_rows()],
            }
        });
        Ok(row_major(&columns, ds.n_rows()))
    }
}

fn row_major(columns: &[Vec<f64>], n: usize) -> Vec<f64> {
    let p = columns.len();
    let mut out = vec![0.0; n * p];
    for (j, col) in columns.iter().enumerate() {
        for (i, v) in col.iter().enumerate() {
            out[i * p + j] = *v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CategoricalView;

    #[test]
    fn ordered_training_encoding_differs_from_full_statistics() {
        let codes: Vec<i32> = (0..200).map(|i| i % 4).collect();
        let y: Vec<f64> = codes.iter().map(|&c| f64::from(c)).collect();
        let mut ds = Dataset::new();
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 4)),
        )
        .unwrap();
        let m = TargetEncoderModel::fit(&ds, &y, &TargetEncoderConfig::default()).unwrap();
        let full = m.transform(&ds, 1).unwrap();
        let ordered = m.ordered(&ds, &y).unwrap();
        // Full statistics: category c -> (50 c + prior) / 51, close to c.
        for (i, &c) in codes.iter().enumerate() {
            assert!((full[i] - f64::from(c)).abs() < 0.05);
        }
        assert_ne!(full, ordered);
        // Deterministic.
        assert_eq!(ordered, m.ordered(&ds, &y).unwrap());
    }

    #[test]
    fn numerical_columns_are_rejected() {
        let x = [1.0, 2.0, 3.0];
        let ds = Dataset::from_row_major_f64(&x, 3, 1).unwrap();
        assert!(
            TargetEncoderModel::fit(&ds, &[0.0, 1.0, 0.0], &TargetEncoderConfig::default())
                .is_err()
        );
    }
}
