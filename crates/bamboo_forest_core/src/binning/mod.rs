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
//! HistGradientBoosting style), [`greedy_logsum`] (CatBoost `GreedyLogSum` style),
//! [`uniform`] and [`kmeans`]. [`point_mass`] gives heavy repeated values (the
//! zeros of a zero-inflated feature) bins of their own before any of them runs.

pub mod greedy_logsum;
pub mod kmeans;
pub mod point_mass;
pub mod quantile;
pub mod uniform;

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
    /// Equal-width bins between the smallest and the largest value.
    Uniform,
    /// One-dimensional k-means: edges halfway between consecutive centres.
    KMeans,
    /// One bin per distinct value (all rows, up to 65 534 values): exact splits,
    /// as in a non-histogram tree. Meant for small data.
    Exact,
}

impl BinningMethod {
    /// Parse from a lowercase name.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "quantile" => Ok(Self::Quantile),
            "greedy_logsum" => Ok(Self::GreedyLogSum),
            "uniform" => Ok(Self::Uniform),
            "kmeans" => Ok(Self::KMeans),
            "exact" => Ok(Self::Exact),
            _ => Err(crate::BambooForestError::InvalidParameter(format!(
                "unknown binning method '{s}' (expected 'quantile', 'greedy_logsum', \
                 'uniform', 'kmeans' or 'exact')"
            ))),
        }
    }

    /// Edges of `values` (non-missing, sorted in place) with at most `max_bins` bins.
    fn edges(self, values: &mut [f64], max_bins: usize) -> Vec<f64> {
        match self {
            Self::Quantile => quantile::edges(values, max_bins),
            Self::GreedyLogSum => greedy_logsum::edges(values, max_bins),
            Self::Uniform => uniform::edges(values, max_bins),
            Self::KMeans => kmeans::edges(values, max_bins),
            Self::Exact => quantile::edges(values, MAX_BINS),
        }
    }
}

/// Largest number of value bins of a numerical feature (bins are stored as `u16`,
/// one of them is the missing bin).
pub const MAX_BINS: usize = 65_534;

/// Binning hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct BinningConfig {
    pub method: BinningMethod,
    /// Maximum number of value bins per numerical feature (missing bin excluded).
    pub max_bins: usize,
    /// Per-feature override of `max_bins` (`0` keeps `max_bins`); empty = none.
    pub feature_max_bins: Vec<usize>,
    /// Give values holding at least one bin's share of the rows a bin of their own
    /// (see [`point_mass`]).
    pub point_masses: bool,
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
            feature_max_bins: Vec::new(),
            point_masses: true,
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

/// Sort `values` in place and return its distinct values.
fn sorted_distinct(values: &mut [f64]) -> Vec<f64> {
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut distinct: Vec<f64> = Vec::new();
    for &v in values.iter() {
        if distinct.last() != Some(&v) {
            distinct.push(v);
        }
    }
    distinct
}

/// Move raw edges to the midpoints between the distinct values around them and drop
/// duplicates and edges outside the values: no bin is left empty.
fn snap(distinct: &[f64], raw: &[f64]) -> Vec<f64> {
    let m = distinct.len();
    let mut cuts: Vec<usize> = raw
        .iter()
        .map(|&e| distinct.partition_point(|&d| d <= e))
        .filter(|&c| c > 0 && c < m)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts.iter()
        .map(|&c| quantile::midpoint(distinct[c - 1], distinct[c]))
        .collect()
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
            (2..=MAX_BINS).contains(&config.max_bins),
            "max_bins must be in [2, 65534], got {}",
            config.max_bins
        );
        ensure_param!(
            config.feature_max_bins.is_empty() || config.feature_max_bins.len() == ds.n_features(),
            "feature_max_bins has {} values, expected one per feature ({})",
            config.feature_max_bins.len(),
            ds.n_features()
        );
        ensure_param!(
            config
                .feature_max_bins
                .iter()
                .all(|&b| b == 0 || (2..=MAX_BINS).contains(&b)),
            "feature_max_bins values must be 0 (default) or in [2, 65534]"
        );
        ensure_param!(
            (2..=65_534).contains(&config.max_categorical_bins),
            "max_categorical_bins must be in [2, 65534]"
        );
        let n = ds.n_rows();
        // Exact bins see every row: a value left out by subsampling would share a bin.
        let rows: Vec<usize> = if n > config.subsample && config.method != BinningMethod::Exact {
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
                let max_bins = match config.feature_max_bins.get(j) {
                    Some(&b) if b > 0 => b,
                    _ => config.max_bins,
                };
                let edges = if config.point_masses && config.method != BinningMethod::Exact {
                    point_mass::edges(&mut values, max_bins, |v, b| config.method.edges(v, b))
                } else {
                    config.method.edges(&mut values, max_bins)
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
            raw: Vec::new(),
        })
    }

    /// An empty matrix with the layout of these bins (rows are added by
    /// [`Self::transform_append`]).
    pub fn empty_matrix(&self) -> BinnedMatrix {
        BinnedMatrix {
            columns: self
                .features
                .iter()
                .map(|fb| {
                    if fb.n_bins() <= 256 {
                        BinColumn::U8(Vec::new())
                    } else {
                        BinColumn::U16(Vec::new())
                    }
                })
                .collect(),
            n_bins: self.features.iter().map(FeatureBins::n_bins).collect(),
            is_categorical: self
                .features
                .iter()
                .map(FeatureBins::is_categorical)
                .collect(),
            n_rows: 0,
            raw: Vec::new(),
        }
    }

    /// Discretise `ds` and append its rows to `out` (from [`Self::empty_matrix`]),
    /// one chunk at a time: the raw chunk can be dropped right after.
    pub fn transform_append(
        &self,
        ds: &Dataset<'_>,
        out: &mut BinnedMatrix,
        n_jobs: i32,
    ) -> Result<()> {
        crate::error::ensure_data!(
            ds.n_features() == self.features.len() && out.columns.len() == self.features.len(),
            "expected {} features, got {}",
            self.features.len(),
            ds.n_features()
        );
        let n = ds.n_rows();
        let threads = parallel::resolve_threads(n_jobs);
        let threads = if n * ds.n_features() < 1 << 16 {
            1
        } else {
            threads
        };
        let mut work: Vec<(usize, &mut BinColumn)> = out.columns.iter_mut().enumerate().collect();
        parallel::for_each_chunk_mut(&mut work, 1, threads, |_, item| {
            let (j, col) = (item[0].0, &mut *item[0].1);
            let fb = &self.features[j];
            let column = ds.column(j);
            match col {
                BinColumn::U8(v) => v.extend((0..n).map(|r| fb.bin_of(column, r) as u8)),
                BinColumn::U16(v) => v.extend((0..n).map(|r| fb.bin_of(column, r) as u16)),
            }
        });
        if !out.raw.is_empty() {
            out.append_raw(ds);
        }
        out.n_rows += n;
        Ok(())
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
    /// Raw values of the numerical features rounded to `f32` (one empty column
    /// per categorical feature), kept only for oblique splits in a raw space
    /// (see [`Self::keep_raw`]); empty otherwise.
    pub raw: Vec<Vec<f32>>,
}

impl BinnedMatrix {
    /// Keep the raw values of the numerical features of `ds` (the rows of this
    /// matrix) next to the bins.
    pub fn keep_raw(&mut self, ds: &Dataset<'_>) {
        self.raw = vec![Vec::new(); self.n_features()];
        self.append_raw(ds);
    }

    /// Append the raw values of `ds`'s numerical features.
    fn append_raw(&mut self, ds: &Dataset<'_>) {
        for (j, out) in self.raw.iter_mut().enumerate() {
            if let ColumnData::Numerical(v) = ds.column(j) {
                out.extend((0..ds.n_rows()).map(|r| v.get(r) as f32));
            }
        }
    }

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
