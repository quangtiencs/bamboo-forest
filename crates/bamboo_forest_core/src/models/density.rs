//! Density estimation: density estimation trees (Ram & Gray, KDD 2011 — the
//! DET algorithm) and a bagged, feature-randomised forest of them.
//!
//! A leaf `l` with `n_l` of `N` training points and box volume `V_l` has density
//! `n_l / (N V_l)`. Splits greedily minimise the integrated squared error, i.e.
//! maximise `n_L²/V_L + n_R²/V_R - n²/V`. Averaging many randomised trees
//! (`DensityForest`) gives a much smoother, lower-variance estimate than one tree.
//!
//! Extensions:
//! * `splitter = Random`: one random threshold per candidate dimension (the best
//!   of them by ISE gain is used), in the spirit of random-partition forests
//!   (Wen & Hang, *Random Forest Density Estimation*, ICML 2022). Averaging many
//!   such partitions is smoother than averaging greedy ones.
//! * `tail_weight`: the estimate is the mixture `(1 - w) p_trees + w q` with a broad
//!   diagonal Gaussian `q` (training mean, twice the training standard deviation),
//!   so that points outside the training bounding box keep a positive density
//!   instead of a log-likelihood of minus infinity.
//! * `leaf_model = Linear`: each leaf is a *distribution element* (Meyer, *Density
//!   estimation with distribution element trees*, Statistics and Computing 2018):
//!   the product over dimensions of linear densities on the leaf's box,
//!   `(n_l / N V_l) Π_d (1 + s_d u_d)` with `u_d ∈ [-1, 1]` the position in the box
//!   and slopes `|s_d| ≤ 1`, so it still integrates to `n_l / N`. The slope is the
//!   moment estimate `ŝ = 3 mean(u_d)` shrunk by `max(0, 1 - 6 / (n ŝ²))`: under a
//!   flat leaf `Var(ŝ) = 3/n`, and keeping a slope only beyond twice that noise
//!   (a positive-part James–Stein rule with a doubled threshold) keeps small or
//!   flat leaves constant; the plain rule lost log-likelihood on unpruned trees. Leaves store `[log density, s_1..s_d]`.
//! * `rotation`: every tree is grown on `z = Q (x - μ) / σ`, the standardized
//!   features turned by its own random rotation `Q` (uniform on the orthogonal
//!   group; random rotation ensembles, Blaser & Fryzlewicz, JMLR 2016). Leaves
//!   stay boxes in `z`, so their volumes stay exact, and the density of `x` is
//!   that of `z` times the Jacobian `Π 1/σ_j` (`|det Q| = 1`). Cutting each
//!   node along a different direction would make leaves polytopes, whose volumes
//!   have no cheap exact form.

use crate::data::{ColumnData, Dataset, FeatureSpec};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::{MaxFeatures, Node, Split, SplitCondition, Splitter, Tree, TreeModel};

/// Density estimation hyper-parameters (a single tree is `n_trees = 1`, no bagging).
#[derive(Debug, Clone, PartialEq)]
pub struct DensityConfig {
    pub n_trees: usize,
    /// Minimum points in a leaf.
    pub min_leaf_size: usize,
    /// Nodes with at most this many points are not split.
    pub max_leaf_size: usize,
    pub max_depth: Option<usize>,
    /// Candidate dimensions per node (forest randomisation).
    pub max_features: MaxFeatures,
    /// Fraction of rows drawn (without replacement) per tree.
    pub sample_fraction: f64,
    /// Cost-complexity pruning strength (0 = no pruning), relative to the root risk.
    pub prune_alpha: f64,
    /// When >= 2, choose `prune_alpha` from [`PRUNE_GRID`] by `cv_folds`-fold
    /// cross-validated log-likelihood (Ram & Gray's DET), then refit on all rows.
    pub cv_folds: usize,
    /// Greedy ISE thresholds (`Best`) or one random threshold per dimension.
    pub splitter: Splitter,
    /// Weight of the background Gaussian in the mixture (0 = none).
    pub tail_weight: f64,
    /// Constant or linear densities in the leaves.
    pub leaf_model: LeafModel,
    /// Grow each tree on randomly rotated standardized features.
    pub rotation: bool,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for DensityConfig {
    fn default() -> Self {
        Self {
            n_trees: 1,
            min_leaf_size: 5,
            max_leaf_size: 10,
            max_depth: None,
            max_features: MaxFeatures::All,
            sample_fraction: 1.0,
            prune_alpha: 0.0,
            cv_folds: 0,
            splitter: Splitter::Best,
            tail_weight: 1e-3,
            leaf_model: LeafModel::Constant,
            rotation: false,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// Density inside a leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafModel {
    /// Uniform on the leaf's box (Ram & Gray's DET).
    Constant,
    /// Product of one linear density per dimension (Meyer's distribution elements).
    Linear,
}

impl LeafModel {
    /// Parse `"constant"` or `"linear"`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "constant" => Ok(Self::Constant),
            "linear" => Ok(Self::Linear),
            _ => Err(BambooForestError::InvalidParameter(format!(
                "leaf_model must be 'constant' or 'linear', got '{s}'"
            ))),
        }
    }
}

/// Shrunk linear slopes of `rows` in the box `[lo, hi]` (see the module docs).
fn leaf_slopes(cols: &[Vec<f64>], rows: &[u32], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    let n = rows.len() as f64;
    (0..cols.len())
        .map(|d| {
            if rows.is_empty() {
                return 0.0;
            }
            let w = hi[d] - lo[d];
            let mean_u = rows
                .iter()
                .map(|&r| 2.0 * (cols[d][r as usize] - lo[d]) / w - 1.0)
                .sum::<f64>()
                / n;
            let s = 3.0 * mean_u;
            let shrink = if s == 0.0 {
                0.0
            } else {
                (1.0 - 2.0 * 3.0 / (n * s * s)).max(0.0)
            };
            (s * shrink).clamp(-1.0, 1.0)
        })
        .collect()
}

/// Pruning strengths tried by cross-validation (relative to the root risk).
pub const PRUNE_GRID: [f64; 9] = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2];

/// `prune_alpha` with the best mean held-out log-density over `cv_folds` folds
/// (ties go to the stronger pruning, i.e. the simpler model).
fn select_alpha(ds: &Dataset<'_>, cfg: &DensityConfig) -> Result<f64> {
    let (n, p) = (ds.n_rows(), ds.n_features());
    let k = cfg.cv_folds;
    ensure_data!(n >= 2 * k, "cv_folds needs at least two rows per fold");
    let mut x = Vec::with_capacity(n * p);
    for i in 0..n {
        for c in ds.columns() {
            match c {
                ColumnData::Numerical(v) => x.push(v.get(i)),
                ColumnData::Categorical(_) => {
                    return Err(BambooForestError::Unsupported(
                        "categorical features in density estimation".into(),
                    ));
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    Rng::new(cfg.seed ^ 0xC0FF_EE00).shuffle(&mut order);
    let mut scores = vec![0.0f64; PRUNE_GRID.len()];
    for fold in 0..k {
        let (mut train, mut test) = (Vec::new(), Vec::new());
        for (pos, &i) in order.iter().enumerate() {
            let dst = if pos % k == fold {
                &mut test
            } else {
                &mut train
            };
            dst.extend_from_slice(&x[i * p..(i + 1) * p]);
        }
        let (n_train, n_test) = (train.len() / p, test.len() / p);
        let dtr = Dataset::from_row_major_f64(&train, n_train, p)?;
        let dte = Dataset::from_row_major_f64(&test, n_test, p)?;
        for (a, score) in PRUNE_GRID.iter().zip(scores.iter_mut()) {
            let fold_cfg = DensityConfig {
                prune_alpha: *a,
                cv_folds: 0,
                ..cfg.clone()
            };
            let m = DensityModel::fit(&dtr, &fold_cfg)?;
            let ll = m.log_density(&dte, cfg.n_jobs)?;
            *score += ll.iter().sum::<f64>() / n as f64;
        }
    }
    let mut best = 0;
    for (i, s) in scores.iter().enumerate() {
        if *s >= scores[best] - 1e-12 * scores[best].abs() {
            best = i;
        }
    }
    Ok(PRUNE_GRID[best])
}

/// A fitted density tree or forest. Leaf values hold log-densities.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityModel {
    pub specs: Vec<FeatureSpec>,
    pub trees: Vec<TreeModel>,
    /// Bounding box of each tree's root, `[lo_0, hi_0, lo_1, hi_1, ...]`.
    pub bounds: Vec<Vec<f64>>,
    /// Background Gaussian: weight, then per-dimension mean and standard deviation.
    pub tail_weight: f64,
    pub tail_mean: Vec<f64>,
    pub tail_std: Vec<f64>,
    /// Random rotations: the centre and scale of the standardization, and one
    /// `d x d` row-major orthogonal matrix per tree (all empty without rotation).
    /// Bounds and leaves of a rotated tree are in rotated coordinates; its leaf
    /// log-densities include the Jacobian.
    pub rotation_center: Vec<f64>,
    pub rotation_scale: Vec<f64>,
    pub rotations: Vec<Vec<f64>>,
}

/// A `d x d` row-major matrix uniform on the orthogonal group: Gram-Schmidt on
/// a Gaussian matrix (the diagonal of its `R` factor is positive, which makes
/// `Q` Haar-distributed).
fn random_rotation(d: usize, rng: &mut Rng) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    while cols.len() < d {
        let mut v: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        for q in &cols {
            let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(q).for_each(|(a, b)| *a -= dot * b);
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-8 {
            v.iter_mut().for_each(|a| *a /= norm);
            cols.push(v);
        }
    }
    // Row i of Q is the i-th coordinate of every column.
    (0..d)
        .flat_map(|i| cols.iter().map(move |c| c[i]))
        .collect()
}

/// `ln Σ exp(v)` without overflow or underflow (`-inf` for no terms).
fn log_sum_exp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m.is_infinite() {
        return m;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// `z = Q (x - centre) / scale`.
fn rotate(q: &[f64], center: &[f64], scale: &[f64], x: &[f64], z: &mut [f64]) {
    let d = x.len();
    for (i, zi) in z.iter_mut().enumerate() {
        *zi = (0..d)
            .map(|j| q[i * d + j] * (x[j] - center[j]) / scale[j])
            .sum();
    }
}

struct Builder<'a> {
    cols: &'a [Vec<f64>],
    cfg: &'a DensityConfig,
    n_total: f64,
}

struct NodeInfo {
    log_volume: f64,
    n: usize,
    /// Linear-leaf slopes (empty for constant leaves).
    slopes: Vec<f64>,
}

impl Builder<'_> {
    /// Grow recursively; returns (risk of the subtree, number of leaves).
    #[allow(clippy::too_many_arguments)]
    fn grow(
        &self,
        tree: &mut Tree,
        infos: &mut Vec<NodeInfo>,
        rows: &mut [u32],
        lo: &mut [f64],
        hi: &mut [f64],
        depth: usize,
        rng: &mut Rng,
    ) -> usize {
        let n = rows.len();
        let log_volume: f64 = lo.iter().zip(hi.iter()).map(|(a, b)| (b - a).ln()).sum();
        let id = tree.nodes.len();
        tree.nodes.push(Node {
            split: None,
            left: 0,
            right: 0,
            leaf: 0,
            n_samples: n as u32,
            weight: n as f64,
            gain: 0.0,
        });
        let slopes = match self.cfg.leaf_model {
            LeafModel::Constant => Vec::new(),
            LeafModel::Linear => leaf_slopes(self.cols, rows, lo, hi),
        };
        infos.push(NodeInfo {
            log_volume,
            n,
            slopes,
        });
        let can_split = n > self.cfg.max_leaf_size
            && n >= 2 * self.cfg.min_leaf_size
            && self.cfg.max_depth.is_none_or(|d| depth < d);
        let best = if can_split {
            self.best_split(rows, lo, hi, rng)
        } else {
            None
        };
        let Some((dim, threshold, gain)) = best else {
            return id;
        };
        rows.sort_unstable_by(|&a, &b| {
            self.cols[dim][a as usize].total_cmp(&self.cols[dim][b as usize])
        });
        let nl = rows.partition_point(|&r| self.cols[dim][r as usize] <= threshold);
        let (lrows, rrows) = rows.split_at_mut(nl);
        let saved_hi = hi[dim];
        hi[dim] = threshold;
        let li = self.grow(tree, infos, lrows, lo, hi, depth + 1, rng);
        hi[dim] = saved_hi;
        let saved_lo = lo[dim];
        lo[dim] = threshold;
        let ri = self.grow(tree, infos, rrows, lo, hi, depth + 1, rng);
        lo[dim] = saved_lo;
        let node = &mut tree.nodes[id];
        node.split = Some(Split {
            feature: dim as u32,
            condition: SplitCondition::Numerical {
                bin_threshold: 0,
                threshold,
            },
            default_left: true,
            missing_bin: u32::MAX,
        });
        node.left = li as u32;
        node.right = ri as u32;
        node.gain = gain;
        id
    }

    /// Best (dimension, threshold, relative gain) or `None`.
    fn best_split(
        &self,
        rows: &[u32],
        lo: &[f64],
        hi: &[f64],
        rng: &mut Rng,
    ) -> Option<(usize, f64, f64)> {
        let d = self.cols.len();
        let k = self.cfg.max_features.resolve(d);
        let dims = if k >= d {
            (0..d).collect()
        } else {
            rng.sample_indices(d, k)
        };
        let n = rows.len();
        let nf = n as f64;
        let mut best: Option<(usize, f64, f64)> = None;
        let mut vals: Vec<f64> = Vec::with_capacity(n);
        let gain_of = |dim: usize, t: f64, nl: f64| -> Option<f64> {
            let fl = (t - lo[dim]) / (hi[dim] - lo[dim]);
            let fr = 1.0 - fl;
            if fl <= 0.0 || fr <= 0.0 {
                return None;
            }
            let nr = nf - nl;
            // Gain in units of 1/V (V = node volume): nL²/fL + nR²/fR - n².
            Some((nl * nl / fl + nr * nr / fr - nf * nf) / (nf * nf))
        };
        if self.cfg.splitter == Splitter::Random {
            let m = self.cfg.min_leaf_size as f64;
            for dim in dims {
                let (a, b) = rows
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |acc, &r| {
                        let x = self.cols[dim][r as usize];
                        (acc.0.min(x), acc.1.max(x))
                    });
                if a >= b {
                    continue;
                }
                let t = rng.uniform(a, b);
                let nl = rows
                    .iter()
                    .filter(|&&r| self.cols[dim][r as usize] <= t)
                    .count() as f64;
                if nl < m || nf - nl < m || t >= b {
                    continue;
                }
                if let Some(gain) = gain_of(dim, t, nl)
                    && best.is_none_or(|bst| gain > bst.2)
                {
                    best = Some((dim, t, gain));
                }
            }
            return best;
        }
        for dim in dims {
            vals.clear();
            vals.extend(rows.iter().map(|&r| self.cols[dim][r as usize]));
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            let m = self.cfg.min_leaf_size;
            for i in (m - 1)..(n - m) {
                if vals[i] == vals[i + 1] {
                    continue;
                }
                let t = 0.5 * (vals[i] + vals[i + 1]);
                if let Some(gain) = gain_of(dim, t, (i + 1) as f64)
                    && gain > 0.0
                    && best.is_none_or(|b| gain > b.2)
                {
                    best = Some((dim, t, gain));
                }
            }
        }
        best
    }
}

/// Bottom-up cost-complexity pruning; returns (subtree risk, n_leaves) of `id`.
fn prune(tree: &mut Tree, infos: &[NodeInfo], id: usize, n_total: f64, alpha: f64) -> (f64, usize) {
    let info = &infos[id];
    let own_risk = -((info.n as f64) / n_total).powi(2) * (-info.log_volume).exp();
    if tree.nodes[id].split.is_none() {
        return (own_risk, 1);
    }
    let (l, r) = (tree.nodes[id].left as usize, tree.nodes[id].right as usize);
    let (rl, nl) = prune(tree, infos, l, n_total, alpha);
    let (rr, nr) = prune(tree, infos, r, n_total, alpha);
    let sub_risk = rl + rr;
    let leaves = nl + nr;
    let g = (own_risk - sub_risk) / (leaves as f64 - 1.0);
    if g <= alpha {
        tree.nodes[id].split = None;
        (own_risk, 1)
    } else {
        (sub_risk, leaves)
    }
}

/// Compact the tree (drop pruned subtrees) and assign leaf values: the
/// log-density, then the linear slopes when there are some.
fn finalize(tree: &Tree, infos: &[NodeInfo], n_total: f64) -> Tree {
    let mut out = Tree {
        nodes: Vec::new(),
        leaf_values: Vec::new(),
        n_outputs: 1 + infos[0].slopes.len(),
    };
    fn rec(src: &Tree, infos: &[NodeInfo], n_total: f64, id: usize, out: &mut Tree) -> usize {
        let new_id = out.nodes.len();
        let mut node = src.nodes[id].clone();
        out.nodes.push(node.clone());
        if node.split.is_some() {
            let l = rec(src, infos, n_total, node.left as usize, out);
            let r = rec(src, infos, n_total, node.right as usize, out);
            node.left = l as u32;
            node.right = r as u32;
        } else {
            node.leaf = (out.leaf_values.len() / out.n_outputs) as u32;
            let info = &infos[id];
            out.leaf_values
                .push((info.n as f64 / n_total).ln() - info.log_volume);
            out.leaf_values.extend_from_slice(&info.slopes);
        }
        out.nodes[new_id] = node;
        new_id
    }
    rec(tree, infos, n_total, 0, &mut out);
    out
}

/// Log-density of the point `x` in the leaf it reaches (inside the root box
/// `bounds`).
fn leaf_log_density(tree: &TreeModel, bounds: &[f64], x: &[f64]) -> f64 {
    let TreeModel::Standard(t) = tree else {
        unreachable!("density trees are standard trees");
    };
    let k = t.n_outputs;
    let d = x.len();
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    if k > 1 {
        // Linear leaves: track the leaf's box along the path.
        lo = (0..d).map(|f| bounds[2 * f]).collect();
        hi = (0..d).map(|f| bounds[2 * f + 1]).collect();
    }
    let mut i = 0usize;
    loop {
        let node = &t.nodes[i];
        let Some(split) = &node.split else {
            let leaf = node.leaf as usize;
            let v = &t.leaf_values[leaf * k..(leaf + 1) * k];
            let mut log: f64 = v[0];
            if k > 1 {
                for f in 0..d {
                    let u = 2.0 * (x[f] - lo[f]) / (hi[f] - lo[f]) - 1.0;
                    log += (1.0 + v[1 + f] * u.clamp(-1.0, 1.0)).ln();
                }
            }
            return log;
        };
        let f = split.feature as usize;
        let SplitCondition::Numerical { threshold, .. } = split.condition else {
            unreachable!("density trees split numerical features");
        };
        if x[f] <= threshold {
            if k > 1 {
                hi[f] = threshold;
            }
            i = node.left as usize;
        } else {
            if k > 1 {
                lo[f] = threshold;
            }
            i = node.right as usize;
        }
    }
}

impl DensityModel {
    /// Fit a density tree (`n_trees = 1`) or forest.
    pub fn fit(ds: &Dataset<'_>, cfg: &DensityConfig) -> Result<Self> {
        ensure_param!(cfg.cv_folds != 1, "cv_folds must be 0 (off) or >= 2");
        if cfg.cv_folds >= 2 {
            let alpha = select_alpha(ds, cfg)?;
            let refit = DensityConfig {
                prune_alpha: alpha,
                cv_folds: 0,
                ..cfg.clone()
            };
            return Self::fit(ds, &refit);
        }
        ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
        ensure_param!(cfg.min_leaf_size >= 1, "min_leaf_size must be >= 1");
        ensure_param!(
            cfg.max_leaf_size >= cfg.min_leaf_size,
            "max_leaf_size must be >= min_leaf_size"
        );
        ensure_param!(
            cfg.sample_fraction > 0.0 && cfg.sample_fraction <= 1.0,
            "sample_fraction must be in (0, 1]"
        );
        ensure_param!(cfg.prune_alpha >= 0.0, "prune_alpha must be >= 0");
        ensure_param!(
            (0.0..1.0).contains(&cfg.tail_weight),
            "tail_weight must be in [0, 1)"
        );
        let n = ds.n_rows();
        ensure_data!(n >= 2, "need at least two rows");
        let mut cols = Vec::with_capacity(ds.n_features());
        for (j, c) in ds.columns().iter().enumerate() {
            match c {
                ColumnData::Numerical(v) => {
                    let col: Vec<f64> = (0..n).map(|i| v.get(i)).collect();
                    ensure_data!(
                        col.iter().all(|x| x.is_finite()),
                        "feature {j} has NaN/inf values"
                    );
                    cols.push(col);
                }
                ColumnData::Categorical(_) => {
                    return Err(BambooForestError::Unsupported(
                        "categorical features in density estimation".into(),
                    ));
                }
            }
        }
        let nf = n as f64;
        let d = cols.len();
        let (rotation_center, rotation_scale) = if cfg.rotation {
            let center: Vec<f64> = cols.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
            let scale = cols
                .iter()
                .zip(&center)
                .map(|(c, m)| {
                    let sd = (c.iter().map(|x| (x - m).powi(2)).sum::<f64>() / nf).sqrt();
                    if sd > 0.0 { sd } else { 1.0 }
                })
                .collect();
            (center, scale)
        } else {
            (Vec::new(), Vec::new())
        };
        // Jacobian of x -> z: |det Q| / Π σ_j.
        let log_jacobian: f64 = -rotation_scale.iter().map(|s: &f64| s.ln()).sum::<f64>();
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let results = parallel::map_indexed(cfg.n_trees, threads, |t| {
            let mut rng = Rng::new(seeds[t]);
            let (q, rotated) = if cfg.rotation {
                let q = random_rotation(d, &mut rng);
                let mut z = vec![vec![0.0; n]; d];
                let (mut x, mut zi) = (vec![0.0; d], vec![0.0; d]);
                for i in 0..n {
                    x.iter_mut().zip(&cols).for_each(|(v, c)| *v = c[i]);
                    rotate(&q, &rotation_center, &rotation_scale, &x, &mut zi);
                    z.iter_mut().zip(&zi).for_each(|(c, v)| c[i] = *v);
                }
                (q, Some(z))
            } else {
                (Vec::new(), None)
            };
            let cols = rotated.as_deref().unwrap_or(&cols);
            let m = ((n as f64) * cfg.sample_fraction).round().max(2.0) as usize;
            let mut rows: Vec<u32> = if m >= n {
                (0..n as u32).collect()
            } else {
                rng.sample_indices(n, m)
                    .into_iter()
                    .map(|i| i as u32)
                    .collect()
            };
            let mut lo = Vec::new();
            let mut hi = Vec::new();
            for col in cols {
                let (a, b) = rows
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &r| {
                        (a.min(col[r as usize]), b.max(col[r as usize]))
                    });
                let range = b - a;
                // Pad so that boundary points are inside and constant dims have volume.
                let pad = if range > 0.0 { 1e-3 * range } else { 0.5 };
                lo.push(a - pad);
                hi.push(b + pad);
            }
            let local = Builder {
                cols,
                cfg,
                n_total: rows.len() as f64,
            };
            let mut tree = Tree {
                nodes: Vec::new(),
                leaf_values: Vec::new(),
                n_outputs: 1,
            };
            let mut infos = Vec::new();
            let bounds: Vec<f64> = lo.iter().zip(&hi).flat_map(|(a, b)| [*a, *b]).collect();
            local.grow(
                &mut tree, &mut infos, &mut rows, &mut lo, &mut hi, 0, &mut rng,
            );
            if cfg.prune_alpha > 0.0 {
                // alpha is relative to the root risk magnitude.
                let root_scale = (-infos[0].log_volume).exp();
                prune(
                    &mut tree,
                    &infos,
                    0,
                    local.n_total,
                    cfg.prune_alpha * root_scale,
                );
            }
            let mut tree = finalize(&tree, &infos, local.n_total);
            if cfg.rotation {
                let k = tree.n_outputs;
                tree.leaf_values
                    .iter_mut()
                    .step_by(k)
                    .for_each(|v| *v += log_jacobian);
            }
            (tree, bounds, q)
        });
        let mut trees = Vec::with_capacity(cfg.n_trees);
        let mut bounds = Vec::with_capacity(cfg.n_trees);
        let mut rotations = Vec::new();
        for (t, b, q) in results {
            trees.push(TreeModel::Standard(t));
            bounds.push(b);
            if cfg.rotation {
                rotations.push(q);
            }
        }
        let tail_mean: Vec<f64> = cols.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
        let tail_std: Vec<f64> = cols
            .iter()
            .zip(&tail_mean)
            .map(|(c, m)| {
                let sd = (c.iter().map(|x| (x - m).powi(2)).sum::<f64>() / nf).sqrt();
                2.0 * if sd > 0.0 { sd } else { 1.0 }
            })
            .collect();
        Ok(Self {
            specs: ds.specs(),
            trees,
            bounds,
            tail_weight: cfg.tail_weight,
            tail_mean,
            tail_std,
            rotation_center,
            rotation_scale,
            rotations,
        })
    }

    /// Density of every row (average over trees; 0 outside a tree's bounding box).
    pub fn density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        Ok(self
            .log_density(ds, n_jobs)?
            .into_iter()
            .map(f64::exp)
            .collect())
    }

    /// Natural log of [`Self::density`], computed in log space: far from the
    /// data the background Gaussian's density underflows (`exp(-745)` is 0) and
    /// small leaves' densities may overflow, but their logs stay finite.
    pub fn log_density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let n = ds.n_rows();
        let threads = parallel::resolve_threads(n_jobs);
        let mut out = vec![0.0; n];
        let log_trees = (self.trees.len() as f64).ln();
        let d = ds.n_features();
        parallel::for_each_chunk_mut(&mut out, 2048, threads, |ci, chunk| {
            let (mut x, mut z) = (vec![0.0; d], vec![0.0; d]);
            let mut logs = Vec::with_capacity(self.trees.len());
            for (j, o) in chunk.iter_mut().enumerate() {
                let row = ci * 2048 + j;
                x.iter_mut()
                    .enumerate()
                    .for_each(|(f, v)| *v = ds.column(f).value(row));
                logs.clear();
                for (t, (tree, b)) in self.trees.iter().zip(&self.bounds).enumerate() {
                    let point = match self.rotations.get(t) {
                        Some(q) => {
                            rotate(q, &self.rotation_center, &self.rotation_scale, &x, &mut z);
                            &z
                        }
                        None => &x,
                    };
                    let inside = (0..d).all(|f| point[f] >= b[2 * f] && point[f] <= b[2 * f + 1]);
                    if inside {
                        logs.push(leaf_log_density(tree, b, point));
                    }
                }
                let trees = log_sum_exp(&logs) - log_trees;
                *o = if self.tail_weight > 0.0 {
                    let log_q: f64 = x
                        .iter()
                        .zip(self.tail_mean.iter().zip(&self.tail_std))
                        .map(|(v, (m, s))| {
                            let z = (v - m) / s;
                            -0.5 * z * z - s.ln() - 0.918_938_533_204_672_8
                        })
                        .sum();
                    log_sum_exp(&[
                        (1.0 - self.tail_weight).ln() + trees,
                        self.tail_weight.ln() + log_q,
                    ])
                } else {
                    trees
                };
            }
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_square_density_is_about_one() {
        let mut rng = Rng::new(0);
        let n = 4000;
        let x: Vec<f64> = (0..2 * n).map(|_| rng.next_f64()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let cfg = DensityConfig {
            n_trees: 20,
            sample_fraction: 0.5,
            max_leaf_size: 50,
            min_leaf_size: 20,
            ..Default::default()
        };
        let m = DensityModel::fit(&ds, &cfg).unwrap();
        let probe = [0.5, 0.5, 0.25, 0.75, 3.0, 3.0];
        let dp = Dataset::from_row_major_f64(&probe, 3, 2).unwrap();
        let d = m.density(&dp, 1).unwrap();
        assert!((d[0] - 1.0).abs() < 0.35, "{d:?}");
        assert!((d[1] - 1.0).abs() < 0.35, "{d:?}");
        // Outside the box: only the (tiny) background Gaussian remains ...
        assert!(d[2] > 0.0 && d[2] < 1e-6, "{d:?}");
        // ... and nothing at all without it.
        let bare = DensityModel::fit(
            &ds,
            &DensityConfig {
                tail_weight: 0.0,
                ..cfg
            },
        )
        .unwrap();
        assert_eq!(bare.density(&dp, 1).unwrap()[2], 0.0);
    }

    #[test]
    fn cross_validated_pruning_beats_the_unpruned_tree_on_a_flat_density() {
        let mut rng = Rng::new(3);
        let n = 3000;
        let train: Vec<f64> = (0..3 * n).map(|_| rng.next_f64()).collect();
        let test: Vec<f64> = (0..3 * n).map(|_| rng.next_f64()).collect();
        let (dtr, dte) = (
            Dataset::from_row_major_f64(&train, n, 3).unwrap(),
            Dataset::from_row_major_f64(&test, n, 3).unwrap(),
        );
        let held_out = |cv_folds| {
            let cfg = DensityConfig {
                cv_folds,
                ..Default::default()
            };
            let m = DensityModel::fit(&dtr, &cfg).unwrap();
            m.log_density(&dte, 1).unwrap().iter().sum::<f64>() / n as f64
        };
        let (plain, cv) = (held_out(0), held_out(5));
        assert!(cv > plain + 0.05, "{cv} vs {plain}");
        assert!(cv.abs() < 0.1, "true log-density is 0, got {cv}");
        let bad = DensityConfig {
            cv_folds: 1,
            ..Default::default()
        };
        assert!(DensityModel::fit(&dtr, &bad).is_err());
    }

    #[test]
    fn linear_leaves_integrate_to_one_and_follow_a_slope() {
        // f(x, y) = 2x on the unit square: linear leaves capture the slope.
        let mut rng = Rng::new(6);
        let sample = |rng: &mut Rng, n: usize| -> Vec<f64> {
            (0..n)
                .flat_map(|_| [rng.next_f64().sqrt(), rng.next_f64()])
                .collect()
        };
        let (tr, te) = (sample(&mut rng, 4000), sample(&mut rng, 4000));
        let dtr = Dataset::from_row_major_f64(&tr, 4000, 2).unwrap();
        let dte = Dataset::from_row_major_f64(&te, 4000, 2).unwrap();
        let fit = |leaf_model| {
            let cfg = DensityConfig {
                leaf_model,
                min_leaf_size: 100,
                max_leaf_size: 400,
                ..Default::default()
            };
            DensityModel::fit(&dtr, &cfg).unwrap()
        };
        let (constant, linear) = (fit(LeafModel::Constant), fit(LeafModel::Linear));
        let ll = |m: &DensityModel| m.log_density(&dte, 1).unwrap().iter().sum::<f64>() / 4000.0;
        // True mean log-density: E[log 2X] = log 2 - 1/2 ≈ 0.193.
        assert!(
            ll(&linear) > ll(&constant) + 0.002,
            "{} {}",
            ll(&linear),
            ll(&constant)
        );
        assert!(ll(&linear) < 0.2);
        // Riemann sum over the root box (the background Gaussian holds the
        // remaining ~1e-3 of the mass).
        let b = &linear.bounds[0];
        let g = 400;
        let (hx, hy) = ((b[1] - b[0]) / g as f64, (b[3] - b[2]) / g as f64);
        let pts: Vec<f64> = (0..g * g)
            .flat_map(|k| {
                let (i, j) = (k / g, k % g);
                [b[0] + (i as f64 + 0.5) * hx, b[2] + (j as f64 + 0.5) * hy]
            })
            .collect();
        let grid = Dataset::from_row_major_f64(&pts, g * g, 2).unwrap();
        let total: f64 = linear.density(&grid, 1).unwrap().iter().sum::<f64>() * hx * hy;
        assert!((total - 1.0).abs() < 2e-3, "{total}");
        // Round trip through the native format.
        let m = crate::io::Model::Density(linear.clone());
        assert_eq!(crate::io::Model::from_bytes(&m.to_bytes()).unwrap(), m);
    }

    #[test]
    fn single_tree_integrates_to_one() {
        let mut rng = Rng::new(1);
        let n = 2000;
        let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let m = DensityModel::fit(&ds, &DensityConfig::default()).unwrap();
        let b = &m.bounds[0];
        let steps = 20_000;
        let h = (b[1] - b[0]) / steps as f64;
        let grid: Vec<f64> = (0..steps).map(|i| b[0] + (i as f64 + 0.5) * h).collect();
        let dg = Dataset::from_row_major_f64(&grid, steps, 1).unwrap();
        let integral: f64 = m.density(&dg, 1).unwrap().iter().sum::<f64>() * h;
        assert!((integral - 1.0).abs() < 1e-2, "integral {integral}");
    }

    /// With the background Gaussian the density integrates to one over the real
    /// line and stays positive far outside the training range.
    #[test]
    fn tail_mixture_integrates_to_one_and_is_positive_everywhere() {
        let mut rng = Rng::new(2);
        let n = 2000;
        let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        for splitter in [Splitter::Best, Splitter::Random] {
            let cfg = DensityConfig {
                n_trees: 20,
                sample_fraction: 0.5,
                splitter,
                tail_weight: 0.01,
                ..Default::default()
            };
            let m = DensityModel::fit(&ds, &cfg).unwrap();
            let (lo, hi, steps) = (-30.0, 30.0, 200_000);
            let h = (hi - lo) / steps as f64;
            let grid: Vec<f64> = (0..steps).map(|i| lo + (i as f64 + 0.5) * h).collect();
            let dg = Dataset::from_row_major_f64(&grid, steps, 1).unwrap();
            let d = m.density(&dg, 2).unwrap();
            let integral: f64 = d.iter().sum::<f64>() * h;
            assert!(
                (integral - 1.0).abs() < 1e-2,
                "{splitter:?}: integral {integral}"
            );
            let far = Dataset::from_row_major_f64(&[25.0], 1, 1).unwrap();
            assert!(m.log_density(&far, 1).unwrap()[0].is_finite());
        }
    }

    #[test]
    fn random_rotations_are_orthogonal() {
        let mut rng = Rng::new(4);
        for d in [1, 2, 5] {
            let q = random_rotation(d, &mut rng);
            for i in 0..d {
                for j in 0..d {
                    let dot: f64 = (0..d).map(|k| q[i * d + k] * q[j * d + k]).sum();
                    let id = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - id).abs() < 1e-12, "d={d}: {dot}");
                }
            }
        }
    }

    /// A correlated, unequally scaled Gaussian pair.
    fn correlated(rng: &mut Rng, n: usize) -> Vec<f64> {
        (0..n)
            .flat_map(|_| {
                let a = rng.normal();
                [a, 10.0 * (a + 0.3 * rng.normal())]
            })
            .collect()
    }

    #[test]
    fn rotated_trees_integrate_to_one() {
        let mut rng = Rng::new(5);
        let n = 2000;
        let x = correlated(&mut rng, n);
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let cfg = DensityConfig {
            n_trees: 3,
            rotation: true,
            tail_weight: 0.0,
            leaf_model: LeafModel::Linear,
            ..Default::default()
        };
        let m = DensityModel::fit(&ds, &cfg).unwrap();
        assert_eq!(m.rotations.len(), 3);
        let (steps, (a0, a1), (b0, b1)) = (500, (-8.0, 8.0), (-80.0, 80.0));
        let (h0, h1) = ((a1 - a0) / steps as f64, (b1 - b0) / steps as f64);
        let grid: Vec<f64> = (0..steps * steps)
            .flat_map(|k| {
                let (i, j) = (k / steps, k % steps);
                [a0 + (i as f64 + 0.5) * h0, b0 + (j as f64 + 0.5) * h1]
            })
            .collect();
        let dg = Dataset::from_row_major_f64(&grid, steps * steps, 2).unwrap();
        let integral: f64 = m.density(&dg, 2).unwrap().iter().sum::<f64>() * h0 * h1;
        assert!((integral - 1.0).abs() < 2e-2, "integral {integral}");
    }

    #[test]
    fn rotations_help_a_correlated_density() {
        let mut rng = Rng::new(6);
        let n = 3000;
        let (train, test) = (correlated(&mut rng, n), correlated(&mut rng, n));
        let dtr = Dataset::from_row_major_f64(&train, n, 2).unwrap();
        let dte = Dataset::from_row_major_f64(&test, n, 2).unwrap();
        let held_out = |rotation| {
            let cfg = DensityConfig {
                n_trees: 50,
                sample_fraction: 0.5,
                max_leaf_size: 20,
                rotation,
                ..Default::default()
            };
            let m = DensityModel::fit(&dtr, &cfg).unwrap();
            m.log_density(&dte, 1).unwrap().iter().sum::<f64>() / n as f64
        };
        let (axis, rotated) = (held_out(false), held_out(true));
        assert!(rotated > axis + 0.05, "{rotated} vs {axis}");
    }

    /// Far outside the data the mixture's log-density stays finite (the
    /// background Gaussian's density alone underflows to 0 beyond ~38 of its
    /// standard deviations).
    #[test]
    fn far_points_keep_a_finite_log_density() {
        let mut rng = Rng::new(7);
        let n = 1000;
        let x: Vec<f64> = (0..2 * n).map(|_| rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let m = DensityModel::fit(&ds, &DensityConfig::default()).unwrap();
        let far = Dataset::from_row_major_f64(&[200.0, -300.0, 0.0, 0.0], 2, 2).unwrap();
        let ll = m.log_density(&far, 1).unwrap();
        assert!(ll[0].is_finite() && ll[0] < -5000.0, "{ll:?}");
        // Gaussian tail: -0.5 (200² + 300²) / 2² - ln(2π · 2 · 2) + ln(1e-3).
        let expected = -0.5 * (200f64.powi(2) + 300f64.powi(2)) / 4.0;
        assert!((ll[0] - expected).abs() / expected.abs() < 0.05, "{ll:?}");
        // Inside the data, log space agrees with the direct sum.
        assert!((m.density(&far, 1).unwrap()[1].ln() - ll[1]).abs() < 1e-12);
    }
}
