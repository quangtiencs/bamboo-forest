//! Sparse oblique splits (Sparse Projection Oblique Randomer Forests, Tomita et
//! al., JMLR 2020).
//!
//! At every node, `d` candidate directions are the columns of a random sparse
//! `p x d` matrix over the `p` numerical features that vary in the node:
//! `⌈λ·p·d⌉` nonzero entries, each `+1` or `-1` with equal probability, placed
//! uniformly at random without replacement (`λ·p` features per direction on
//! average). A direction with a single nonzero is an ordinary axis-aligned
//! candidate; with two or more, rows go left when `Σ_j a_j v_j(x) <= t`, where
//! `v_j` is the value of feature `j` in the chosen [`ObliqueSpace`]. The
//! threshold `t` is searched like a numerical feature's: on the sorted
//! projections of the node's rows, grouped into at most `max(255, max_bins)`
//! equal-frequency buckets when there are more distinct values. A row missing
//! any feature of the projection follows the split's learned default direction.

use std::collections::HashSet;
use std::sync::Arc;

use super::config::{Bounds, TreeConfig};
use super::learner::Gradients;
use super::split::{CandidateKind, SplitContext};
use crate::binning::{BinnedMatrix, FeatureBins};
use crate::data::{ColumnData, Dataset};
use crate::error::{BambooForestError, Result, ensure_param};
use crate::rng::Rng;

/// Value a feature contributes to a projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ObliqueSpace {
    /// Bin index scaled to a common range: `b · S / (n_value_bins - 1)` with `S`
    /// the largest `n_value_bins - 1` over the numerical features. With quantile
    /// bins this is the feature's quantile rank, so the projection does not
    /// depend on the features' scales or outliers.
    #[default]
    Bin,
    /// The raw value, as in the paper (rounded to `f32`).
    Raw,
    /// The raw value divided by its standard deviation over the training rows.
    Standardized,
}

impl ObliqueSpace {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "bin" => Ok(Self::Bin),
            "raw" => Ok(Self::Raw),
            "standardized" => Ok(Self::Standardized),
            _ => Err(BambooForestError::InvalidParameter(format!(
                "unknown oblique_space '{s}' (expected 'bin', 'raw' or 'standardized')"
            ))),
        }
    }

    /// Whether training needs the raw values next to the bins.
    pub fn needs_raw(self) -> bool {
        self != Self::Bin
    }
}

/// Settings of sparse oblique splits.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ObliqueConfig {
    pub space: ObliqueSpace,
    /// Average number of features per direction (`λ·p`). `None`: 3, or 1 with
    /// fewer than 10 numerical features (the reference implementation's rule).
    pub features: Option<f64>,
    /// Candidate directions per node (`d`). `None`: `max_features` resolved on
    /// the numerical features. May exceed the number of features.
    pub projections: Option<usize>,
}

impl ObliqueConfig {
    pub fn validate(&self) -> Result<()> {
        ensure_param!(
            self.features.is_none_or(|f| f.is_finite() && f > 0.0),
            "oblique_features must be > 0"
        );
        ensure_param!(
            self.projections.is_none_or(|d| d >= 1),
            "oblique_projections must be >= 1"
        );
        Ok(())
    }
}

/// Bin edges of every feature (empty for categorical ones), shared by all the
/// bin-space projections of a model: raw inputs are binned with them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BinEdges(pub Vec<Vec<f64>>);

/// How a projection reads its features.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectionValues {
    /// Bin `b` of feature `j` counts as `(b · scale) / levels_j` (integer
    /// division), `levels_j = edges[j].len()` (number of value bins - 1).
    Bin { scale: u32, edges: Arc<BinEdges> },
    /// The raw value rounded to `f32` (training reads it from the raw copy kept
    /// in the binned matrix).
    Raw,
}

/// An oblique split direction: rows go left when `Σ_j weights[j] · v(features[j]) <= threshold`.
#[derive(Debug, Clone, PartialEq)]
pub struct Projection {
    pub features: Vec<u32>,
    pub weights: Vec<f64>,
    pub threshold: f64,
    pub values: ProjectionValues,
}

#[inline]
fn scaled_bin(b: usize, scale: u32, levels: usize) -> f64 {
    ((b as u64 * u64::from(scale)) / levels.max(1) as u64) as f64
}

impl Projection {
    /// Projection of binned row `row` (`None` when a feature is missing).
    #[inline]
    pub fn value_binned(&self, bins: &BinnedMatrix, row: usize) -> Option<f64> {
        let mut z = 0.0;
        for (&f, &w) in self.features.iter().zip(&self.weights) {
            let f = f as usize;
            let v = match &self.values {
                ProjectionValues::Bin { scale, edges } => {
                    let levels = edges.0[f].len();
                    let b = bins.get(row, f);
                    if b > levels {
                        return None;
                    }
                    scaled_bin(b, *scale, levels)
                }
                ProjectionValues::Raw => {
                    let x = bins.raw[f][row];
                    if x.is_nan() {
                        return None;
                    }
                    f64::from(x)
                }
            };
            z += w * v;
        }
        (!z.is_nan()).then_some(z)
    }

    /// Projection of raw row `row` (`None` when a feature is missing).
    #[inline]
    pub fn value(&self, ds: &Dataset<'_>, row: usize) -> Option<f64> {
        let mut z = 0.0;
        for (&f, &w) in self.features.iter().zip(&self.weights) {
            let f = f as usize;
            let ColumnData::Numerical(col) = ds.column(f) else {
                return None;
            };
            let x = col.get(row);
            let v = match &self.values {
                ProjectionValues::Bin { scale, edges } => {
                    let e = &edges.0[f];
                    let b = FeatureBins::bin_numerical(e, x);
                    if b > e.len() {
                        return None;
                    }
                    scaled_bin(b, *scale, e.len())
                }
                ProjectionValues::Raw => {
                    let x = x as f32;
                    if x.is_nan() {
                        return None;
                    }
                    f64::from(x)
                }
            };
            z += w * v;
        }
        (!z.is_nan()).then_some(z)
    }

    /// Side of a projected value (`None`: missing, goes to `default_left`).
    #[inline]
    pub fn goes_left(&self, z: Option<f64>, default_left: bool) -> bool {
        z.map_or(default_left, |z| z <= self.threshold)
    }

    /// Check a decoded projection against the number of features.
    pub fn is_valid(&self, n_features: usize) -> bool {
        let shape = !self.features.is_empty()
            && self.features.len() == self.weights.len()
            && self.features.iter().all(|&f| (f as usize) < n_features)
            && self.weights.iter().all(|w| w.is_finite())
            && !self.threshold.is_nan();
        shape
            && match &self.values {
                ProjectionValues::Raw => true,
                ProjectionValues::Bin { scale, edges } => {
                    *scale >= 1 && self.features.iter().all(|&f| (f as usize) < edges.0.len())
                }
            }
    }
}

/// Everything a fit needs to draw and evaluate projections.
#[derive(Debug, Clone)]
pub struct ObliqueBasis {
    pub config: ObliqueConfig,
    /// Numerical features (the rows of the projection matrix).
    pub numerical: Vec<usize>,
    /// Weight magnitude per feature: `1 / std` in the standardized space, else 1.
    pub magnitude: Vec<f64>,
    /// Template of the projections' values.
    pub values: ProjectionValues,
    /// Most buckets of a threshold search.
    pub max_buckets: usize,
    /// Average features per direction.
    pub per_direction: f64,
}

impl ObliqueBasis {
    /// Basis of a fit, `None` without oblique splits. The raw spaces need the raw
    /// values in `bins` (see [`BinnedMatrix::keep_raw`]).
    pub fn new(
        cfg: &TreeConfig,
        feature_bins: &[FeatureBins],
        bins: &BinnedMatrix,
    ) -> Result<Option<Self>> {
        let Some(config) = cfg.oblique else {
            return Ok(None);
        };
        let numerical: Vec<usize> = (0..feature_bins.len())
            .filter(|&f| !feature_bins[f].is_categorical())
            .collect();
        let levels = |f: usize| match &feature_bins[f] {
            FeatureBins::Numerical { edges } => edges.len(),
            FeatureBins::Categorical { .. } => 0,
        };
        let max_levels = numerical.iter().map(|&f| levels(f)).max().unwrap_or(0);
        if config.space.needs_raw() && !numerical.is_empty() {
            ensure_param!(
                bins.raw.len() == bins.n_features(),
                "internal error: oblique_space='{}' needs the raw values",
                if config.space == ObliqueSpace::Raw {
                    "raw"
                } else {
                    "standardized"
                }
            );
        }
        let mut magnitude = vec![1.0; feature_bins.len()];
        if config.space == ObliqueSpace::Standardized {
            for &f in &numerical {
                magnitude[f] = inverse_std(&bins.raw[f]);
            }
        }
        let values = match config.space {
            ObliqueSpace::Bin => ProjectionValues::Bin {
                scale: max_levels.max(1) as u32,
                edges: Arc::new(BinEdges(
                    feature_bins
                        .iter()
                        .map(|fb| match fb {
                            FeatureBins::Numerical { edges } => edges.clone(),
                            FeatureBins::Categorical { .. } => Vec::new(),
                        })
                        .collect(),
                )),
            },
            ObliqueSpace::Raw | ObliqueSpace::Standardized => ProjectionValues::Raw,
        };
        let per_direction =
            config
                .features
                .unwrap_or(if numerical.len() >= 10 { 3.0 } else { 1.0 });
        Ok(Some(Self {
            config,
            numerical,
            magnitude,
            values,
            max_buckets: (max_levels + 1).max(255),
            per_direction,
        }))
    }

    /// Number of candidate directions per node.
    pub fn n_directions(&self, cfg: &TreeConfig) -> usize {
        self.config
            .projections
            .unwrap_or_else(|| cfg.max_features.resolve(self.numerical.len()))
            .max(1)
    }

    /// Draw `d` directions over the features of `pool` (sorted). Each direction
    /// is a list of `(feature, sign)`, features increasing; empty directions are
    /// dropped.
    pub fn sample(&self, pool: &[usize], d: usize, rng: &mut Rng) -> Vec<Vec<(usize, f64)>> {
        let p = pool.len();
        if p == 0 || d == 0 {
            return Vec::new();
        }
        let cells = p.saturating_mul(d);
        let nnz = ((self.per_direction.min(p as f64) * d as f64).ceil() as usize).clamp(1, cells);
        let mut positions = sample_distinct(cells, nnz, rng);
        positions.sort_unstable();
        // Column-major positions: direction `pos / p`, feature `pool[pos % p]`.
        let mut out: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut current = usize::MAX;
        for pos in positions {
            let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            if pos / p != current {
                current = pos / p;
                out.push(Vec::new());
            }
            out.last_mut()
                .expect("a direction was just pushed")
                .push((pool[pos % p], sign));
        }
        out
    }

    /// The projection of a direction (threshold left unset).
    pub fn projection(&self, direction: &[(usize, f64)]) -> Projection {
        Projection {
            features: direction.iter().map(|&(f, _)| f as u32).collect(),
            weights: direction
                .iter()
                .map(|&(f, s)| s * self.magnitude[f])
                .collect(),
            threshold: f64::NAN,
            values: self.values.clone(),
        }
    }
}

/// `1 / std` of the finite values of `x` (1 when they do not vary).
pub(crate) fn inverse_std(x: &[f32]) -> f64 {
    let (mut n, mut sum) = (0usize, 0.0f64);
    for &v in x.iter().filter(|v| v.is_finite()) {
        n += 1;
        sum += f64::from(v);
    }
    if n < 2 {
        return 1.0;
    }
    let mean = sum / n as f64;
    let ss: f64 = x
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum();
    let sd = (ss / n as f64).sqrt();
    if sd > 0.0 && sd.is_finite() {
        1.0 / sd
    } else {
        1.0
    }
}

/// `k` distinct integers of `0..n` (Floyd's algorithm: `O(k)` draws and memory).
fn sample_distinct(n: usize, k: usize, rng: &mut Rng) -> Vec<usize> {
    let k = k.min(n);
    if 2 * k >= n {
        return rng.sample_indices(n, k);
    }
    let mut seen = HashSet::with_capacity(k);
    let mut out = Vec::with_capacity(k);
    for j in n - k..n {
        let t = rng.below(j + 1);
        let v = if seen.contains(&t) { j } else { t };
        seen.insert(v);
        out.push(v);
    }
    out
}

/// Best threshold of `proj` over `rows`: `(gain, threshold, default_left)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn best_threshold(
    split_ctx: &SplitContext<'_>,
    proj: &Projection,
    bins: &BinnedMatrix,
    rows: &[u32],
    g: &Gradients<'_>,
    total: &[f64],
    bounds: Bounds,
    max_buckets: usize,
    rng: &mut Rng,
) -> Option<(f64, f64, bool)> {
    let k = g.k;
    let s = 2 * k + 1;
    let add = |e: &mut [f64], r: usize| {
        for j in 0..k {
            e[j] += g.grad[r * k + j];
            e[k + j] += g.hess[r * k + j];
        }
        e[2 * k] += 1.0;
    };
    let mut miss = vec![0.0; s];
    let mut pairs: Vec<(f64, u32)> = Vec::with_capacity(rows.len());
    for &r in rows {
        match proj.value_binned(bins, r as usize) {
            Some(z) => pairs.push((z, r)),
            None => add(&mut miss, r as usize),
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let distinct = 1 + pairs.windows(2).filter(|w| w[0].0 != w[1].0).count();
    if distinct < 2 {
        return None;
    }
    // One bucket per distinct value, or equal-frequency buckets of distinct values.
    let target = if distinct <= max_buckets {
        0
    } else {
        pairs.len().div_ceil(max_buckets)
    };
    let mut hist: Vec<f64> = Vec::new();
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    let mut count = 0usize;
    for (i, &(z, r)) in pairs.iter().enumerate() {
        if i == 0 || (z != pairs[i - 1].0 && count >= target) {
            hist.extend(std::iter::repeat_n(0.0, s));
            lower.push(z);
            upper.push(z);
            count = 0;
        }
        let at = hist.len() - s;
        add(&mut hist[at..], r as usize);
        *upper.last_mut().expect("a bucket exists") = z;
        count += 1;
    }
    hist.extend_from_slice(&miss);
    // No feature index: monotone constraints never apply to projections.
    let c = split_ctx.best_for_feature(usize::MAX, false, &hist, total, bounds, rng)?;
    let CandidateKind::Numerical { bin } = c.kind else {
        return None;
    };
    let (a, b) = (upper[bin], lower[bin + 1]);
    let mid = a + (b - a) * 0.5;
    // Rounding may land the midpoint on `b`: keep every left row left.
    let threshold = if mid >= a && mid < b { mid } else { a };
    Some((c.gain, threshold, c.default_left))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::{Binner, BinningConfig};
    use crate::data::NumericView;
    use crate::tree::{GrowthPolicy, TreeModel, grow_tree, learner::GrowContext};

    /// `x1` in `[0, 1]`, `x2` in `[0, 1000]` with a few missing values, label
    /// `x1 + x2 / 1000 > 1`.
    fn diagonal(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let x1: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let x2: Vec<f64> = (0..n).map(|_| 1000.0 * rng.next_f64()).collect();
        let y = (0..n)
            .map(|i| f64::from(u8::from(x1[i] + x2[i] / 1000.0 > 1.0)))
            .collect();
        (x1, x2, y)
    }

    fn dataset<'a>(x1: &'a [f64], x2: &'a [f64]) -> Dataset<'a> {
        let mut ds = Dataset::new();
        ds.push("x1", ColumnData::Numerical(NumericView::from_f64(x1)))
            .unwrap();
        ds.push("x2", ColumnData::Numerical(NumericView::from_f64(x2)))
            .unwrap();
        ds
    }

    fn grow(cfg: &TreeConfig, ds: &Dataset<'_>, y: &[f64]) -> (TreeModel, Binner) {
        let binner = Binner::fit(ds, &BinningConfig::default(), 1).unwrap();
        let mut bins = binner.transform(ds, 1).unwrap();
        if cfg.needs_raw() {
            bins.keep_raw(ds);
        }
        let basis = ObliqueBasis::new(cfg, &binner.features, &bins).unwrap();
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads: 1,
            oblique: basis.as_ref(),
        };
        let grad: Vec<f64> = y.iter().map(|v| -v).collect();
        let hess = vec![1.0; y.len()];
        let g = Gradients {
            k: 1,
            grad: &grad,
            hess: &hess,
        };
        let rows = (0..y.len() as u32).collect();
        let tree = grow_tree(cfg, &ctx, &g, rows, &mut Rng::new(3));
        (tree, binner)
    }

    fn oblique(space: ObliqueSpace) -> TreeConfig {
        TreeConfig {
            oblique: Some(ObliqueConfig {
                space,
                features: Some(2.0),
                projections: Some(8),
            }),
            ..TreeConfig::default()
        }
    }

    const SPACES: [ObliqueSpace; 3] = [
        ObliqueSpace::Bin,
        ObliqueSpace::Raw,
        ObliqueSpace::Standardized,
    ];

    #[test]
    fn an_oblique_stump_learns_a_diagonal() {
        let (x1, x2, y) = diagonal(2000, 0);
        let ds = dataset(&x1, &x2);
        let accuracy = |t: &TreeModel| {
            let hits = (0..y.len())
                .filter(|&i| (t.leaf_value(t.leaf_index(&ds, i))[0] > 0.5) == (y[i] > 0.5))
                .count();
            hits as f64 / y.len() as f64
        };
        let stump = |cfg: TreeConfig| TreeConfig {
            max_depth: Some(1),
            ..cfg
        };
        let (axis, _) = grow(&stump(TreeConfig::default()), &ds, &y);
        assert!(accuracy(&axis) < 0.8, "axis-aligned {}", accuracy(&axis));
        // Raw values: x2 dominates `x1 ± x2`, the best direction is nearly
        // axis-aligned; the other spaces put both features on one scale.
        for space in [ObliqueSpace::Bin, ObliqueSpace::Standardized] {
            for growth in [GrowthPolicy::DepthWise, GrowthPolicy::Oblivious] {
                let cfg = TreeConfig {
                    growth,
                    ..stump(oblique(space))
                };
                let (t, _) = grow(&cfg, &ds, &y);
                assert!(t.has_oblique(), "{space:?} {growth:?}");
                assert!(
                    accuracy(&t) > 0.95,
                    "{space:?} {growth:?}: {}",
                    accuracy(&t)
                );
            }
        }
    }

    #[test]
    fn raw_and_binned_predictions_agree() {
        let (mut x1, mut x2, y) = diagonal(1500, 1);
        for i in (0..x1.len()).step_by(17) {
            x1[i] = f64::NAN;
        }
        for i in (0..x2.len()).step_by(23) {
            x2[i] = f64::NAN;
        }
        let ds = dataset(&x1, &x2);
        let (t1, t2, _) = diagonal(500, 2);
        let fresh = dataset(&t1, &t2);
        let shapes = [
            (GrowthPolicy::DepthWise, Some(8), None),
            (GrowthPolicy::LeafWise, None, Some(20)),
            (GrowthPolicy::Oblivious, Some(6), None),
        ];
        for (space, (growth, max_depth, max_leaves)) in SPACES
            .into_iter()
            .flat_map(|s| shapes.map(|shape| (s, shape)))
        {
            let cfg = TreeConfig {
                growth,
                max_depth,
                max_leaves,
                ..oblique(space)
            };
            let (tree, binner) = grow(&cfg, &ds, &y);
            assert!(tree.has_oblique(), "{space:?} {growth:?}");
            for d in [&ds, &fresh] {
                let mut bins = binner.transform(d, 1).unwrap();
                bins.keep_raw(d);
                for r in 0..d.n_rows() {
                    assert_eq!(
                        tree.leaf_index(d, r),
                        tree.leaf_index_binned(&bins, r),
                        "{space:?} {growth:?} row {r}"
                    );
                }
                let mut leaves = vec![0u32; d.n_rows()];
                tree.leaf_indices_binned(&bins, |j| j, &mut leaves);
                assert!((0..d.n_rows()).all(|r| leaves[r] as usize == tree.leaf_index(d, r)));
            }
        }
    }

    #[test]
    fn sampled_directions_have_the_requested_density() {
        let basis = ObliqueBasis {
            config: ObliqueConfig::default(),
            numerical: (0..20).collect(),
            magnitude: vec![1.0; 20],
            values: ProjectionValues::Raw,
            max_buckets: 255,
            per_direction: 3.0,
        };
        let pool: Vec<usize> = (0..20).collect();
        let mut rng = Rng::new(7);
        let dirs = basis.sample(&pool, 20, &mut rng);
        let nnz: usize = dirs.iter().map(Vec::len).sum();
        assert_eq!(nnz, 60);
        for d in &dirs {
            assert!(d.windows(2).all(|w| w[0].0 < w[1].0), "features increase");
            assert!(d.iter().all(|&(_, s)| s == 1.0 || s == -1.0));
        }
        // Dense request: capped at every cell.
        let dirs = basis.sample(&pool[..2], 3, &mut rng);
        assert_eq!(dirs.iter().map(Vec::len).sum::<usize>(), 6);
    }

    #[test]
    fn floyd_sampling_is_distinct() {
        let mut rng = Rng::new(1);
        let mut v = sample_distinct(1_000_000, 500, &mut rng);
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), 500);
        assert!(v.iter().all(|&x| x < 1_000_000));
    }

    #[test]
    fn inverse_std_ignores_missing_values() {
        let x = [1.0f32, f32::NAN, 3.0];
        assert!((inverse_std(&x) - 1.0).abs() < 1e-12);
        assert_eq!(inverse_std(&[2.0, 2.0]), 1.0);
    }
}
