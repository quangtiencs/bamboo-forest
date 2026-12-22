//! Feature discretisation ("binning").
//!
//! Every feature is mapped to small integer bins before tree growing. Layout of the
//! bins of one feature:
//!
//! * numerical: `edges.len() + 1` value bins (bin `b` holds `edges[b-1] < x <= edges[b]`),
//! * categorical: one bin per frequent category (+ one shared "other" bin),
//! * the **last bin is always the missing-value bin**.
//!
//! Binners are standalone and reusable: see [`quantile`] (default, scikit-learn
//! HistGradientBoosting style) and [`greedy_logsum`] (CatBoost `GreedyLogSum` style).

pub mod greedy_logsum;
pub mod quantile;

use crate::data::{ColumnData, Dataset, FeatureKind};
use crate::error::{Result, ensure_param};
use crate::parallel;
use crate::rng::Rng;

/// Algorithm used to place numerical bin edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinningMethod {
    /// Quantiles of the (subsampled) data; exact midpoints when there are few distinct values.
    #[default]
    Quantile,
    /// Greedy maximisation of the sum of log bin sizes (CatBoost default).
    GreedyLogSum,
}

impl BinningMethod {
    /// Parse from a lowercase name.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "quantile" => Ok(Self::Quantile),
            "greedy_logsum" => Ok(Self::GreedyLogSum),
            _ => Err(crate::BambooError::InvalidParameter(format!(
                "unknown binning method '{s}' (expected 'quantile' or 'greedy_logsum')"
            ))),
        }
    }
}

/// Binning hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct BinningConfig {
    pub method: BinningMethod,
    /// Maximum number of value bins per numerical feature (missing bin excluded).
    pub max_bins: usize,
    /// Maximum number of bins per categorical feature (rare categories are merged).
    pub max_categorical_bins: usize,
    /// Rows used to compute edges (scikit-learn uses 200 000).
    pub subsample: usize,
    pub seed: u64,
}

impl Default for BinningConfig {
    fn default() -> Self {
        Self {
            method: BinningMethod::Quantile,
            max_bins: 255,
            max_categorical_bins: 255,
            subsample: 200_000,
            seed: 0,
        }
    }
}

/// Learned bin layout of one feature.
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureBins {
    /// Sorted, strictly increasing upper edges.
    Numerical { edges: Vec<f64> },
    /// `code_to_bin[c]` for every code `c < cardinality`; `n_value_bins` bins.
    Categorical {
        code_to_bin: Vec<u32>,
        n_value_bins: u32,
    },
}

impl FeatureBins {
    /// Number of bins, including the trailing missing bin.
    pub fn n_bins(&self) -> usize {
        match self {
            Self::Numerical { edges } => edges.len() + 2,
            Self::Categorical { n_value_bins, .. } => *n_value_bins as usize + 1,
        }
    }

    /// Index of the missing-value bin.
    pub fn missing_bin(&self) -> usize {
        self.n_bins() - 1
    }

    /// True for categorical features.
    pub fn is_categorical(&self) -> bool {
        matches!(self, Self::Categorical { .. })
    }

    /// Bin of a raw numerical value.
    #[inline]
    pub fn bin_numerical(edges: &[f64], x: f64) -> usize {
        if x.is_nan() {
            edges.len() + 1
        } else {
            edges.partition_point(|&e| e < x)
        }
    }

    /// Bin of row `row` of `column`.
    #[inline]
    pub fn bin_of(&self, column: &ColumnData<'_>, row: usize) -> usize {
        match (self, column) {
            (Self::Numerical { edges }, ColumnData::Numerical(v)) => {
                Self::bin_numerical(edges, v.get(row))
            }
            (
                Self::Categorical {
                    code_to_bin,
                    n_value_bins,
                },
                ColumnData::Categorical(v),
            ) => match v.get(row) {
                Some(c) if (c as usize) < code_to_bin.len() => code_to_bin[c as usize] as usize,
                _ => *n_value_bins as usize,
            },
            // Schema mismatch is rejected earlier; treat as missing defensively.
            _ => self.missing_bin(),
        }
    }
}

/// Learn bins for a categorical column: frequent categories get their own bin.
fn fit_categorical(
    view: &crate::data::CategoricalView<'_>,
    rows: &[usize],
    max_bins: usize,
) -> FeatureBins {
    let card = view.cardinality as usize;
    let mut counts = vec![0u64; card];
    for &r in rows {
        if let Some(c) = view.get(r) {
            counts[c as usize] += 1;
        }
    }
    let seen: Vec<usize> = (0..card).filter(|&c| counts[c] > 0).collect();
    let mut code_to_bin = vec![u32::MAX; card];
    let n_value_bins = if seen.len() <= max_bins {
        for (b, &c) in seen.iter().enumerate() {
            code_to_bin[c] = b as u32;
        }
        seen.len() as u32
    } else {
        let mut order = seen.clone();
        // Most frequent first; ties by code for determinism.
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        let other = (max_bins - 1) as u32;
        for (rank, &c) in order.iter().enumerate() {
            code_to_bin[c] = if rank < max_bins - 1 {
                rank as u32
            } else {
                other
            };
        }
        max_bins as u32
    };
    // Categories never seen in training are routed to the missing bin.
    for b in code_to_bin.iter_mut() {
        if *b == u32::MAX {
            *b = n_value_bins;
        }
    }
    FeatureBins::Categorical {
        code_to_bin,
        n_value_bins,
    }
}

/// Fitted binner for all features of a dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct Binner {
    pub features: Vec<FeatureBins>,
}

impl Binner {
    /// Learn the bin layout of every feature of `ds`.
    pub fn fit(ds: &Dataset<'_>, config: &BinningConfig, n_jobs: i32) -> Result<Self> {
        ensure_param!(
            (2..=65_534).contains(&config.max_bins),
            "max_bins must be in [2, 65534], got {}",
            config.max_bins
        );
        ensure_param!(
            (2..=65_534).contains(&config.max_categorical_bins),
            "max_categorical_bins must be in [2, 65534]"
        );
        let n = ds.n_rows();
        let rows: Vec<usize> = if n > config.subsample {
            let mut r = Rng::new(config.seed).sample_indices(n, config.subsample);
            r.sort_unstable();
            r
        } else {
            (0..n).collect()
        };
        let threads = parallel::resolve_threads(n_jobs);
        let features = parallel::map_indexed(ds.n_features(), threads, |j| match ds.column(j) {
            ColumnData::Numerical(v) => {
                let mut values: Vec<f64> = rows
                    .iter()
                    .map(|&r| v.get(r))
                    .filter(|x| !x.is_nan())
                    .collect();
                let edges = match config.method {
                    BinningMethod::Quantile => quantile::edges(&mut values, config.max_bins),
                    BinningMethod::GreedyLogSum => {
                        greedy_logsum::edges(&mut values, config.max_bins)
                    }
                };
                FeatureBins::Numerical { edges }
            }
            ColumnData::Categorical(v) => fit_categorical(v, &rows, config.max_categorical_bins),
        });
        Ok(Self { features })
    }

    /// Discretise `ds` (column-major, u8 or u16 per feature).
    pub fn transform(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<BinnedMatrix> {
        crate::error::ensure_data!(
            ds.n_features() == self.features.len(),
            "expected {} features, got {}",
            self.features.len(),
            ds.n_features()
        );
        let n = ds.n_rows();
        let threads = parallel::resolve_threads(n_jobs);
        let columns = parallel::map_indexed(ds.n_features(), threads, |j| {
            let fb = &self.features[j];
            let col = ds.column(j);
            if fb.n_bins() <= 256 {
                BinColumn::U8((0..n).map(|r| fb.bin_of(col, r) as u8).collect())
            } else {
                BinColumn::U16((0..n).map(|r| fb.bin_of(col, r) as u16).collect())
            }
        });
        let n_bins = self.features.iter().map(FeatureBins::n_bins).collect();
        let is_categorical = self
            .features
            .iter()
            .map(FeatureBins::is_categorical)
            .collect();
        Ok(BinnedMatrix {
            columns,
            n_bins,
            is_categorical,
            n_rows: n,
        })
    }

    /// Kinds implied by the bins (used for schema checks).
    pub fn kinds(&self) -> Vec<FeatureKind> {
        self.features
            .iter()
            .map(|f| match f {
                FeatureBins::Numerical { .. } => FeatureKind::Numerical,
                FeatureBins::Categorical { code_to_bin, .. } => FeatureKind::Categorical {
                    cardinality: code_to_bin.len() as u32,
                },
            })
            .collect()
    }
}

/// Bin indices of one feature for all rows.
#[derive(Debug, Clone)]
pub enum BinColumn {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl BinColumn {
    /// Bin of `row`.
    #[inline]
    pub fn get(&self, row: usize) -> usize {
        match self {
            Self::U8(v) => v[row] as usize,
            Self::U16(v) => v[row] as usize,
        }
    }
}

/// Column-major matrix of bin indices.
#[derive(Debug, Clone)]
pub struct BinnedMatrix {
    pub columns: Vec<BinColumn>,
    /// Bins per feature, including the missing bin (always the last one).
    pub n_bins: Vec<usize>,
    pub is_categorical: Vec<bool>,
    pub n_rows: usize,
}

impl BinnedMatrix {
    /// Number of features.
    pub fn n_features(&self) -> usize {
        self.columns.len()
    }

    /// Bin of (`row`, `feature`).
    #[inline]
    pub fn get(&self, row: usize, feature: usize) -> usize {
        self.columns[feature].get(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{CategoricalView, ColumnData, NumericView};

    #[test]
    fn numerical_and_missing_bins() {
        let x = [1.0, 2.0, f64::NAN, 3.0, 2.0];
        let mut ds = Dataset::new();
        ds.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
            .unwrap();
        let b = Binner::fit(&ds, &BinningConfig::default(), 1).unwrap();
        let m = b.transform(&ds, 1).unwrap();
        assert_eq!(m.n_bins[0], 4); // 3 distinct values + missing
        let bins: Vec<usize> = (0..5).map(|r| m.get(r, 0)).collect();
        assert_eq!(bins, vec![0, 1, 3, 2, 1]);
    }

    #[test]
    fn rare_categories_are_merged() {
        let codes = [0, 0, 0, 1, 1, 2, 3, -1];
        let mut ds = Dataset::new();
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 5)),
        )
        .unwrap();
        let cfg = BinningConfig {
            max_categorical_bins: 3,
            ..Default::default()
        };
        let b = Binner::fit(&ds, &cfg, 1).unwrap();
        let m = b.transform(&ds, 1).unwrap();
        assert_eq!(m.n_bins[0], 4);
        let bins: Vec<usize> = (0..8).map(|r| m.get(r, 0)).collect();
        assert_eq!(bins, vec![0, 0, 0, 1, 1, 2, 2, 3]);
    }
}
