//! Bamboo Isolation Forest, scikit-learn compatible scores.
//!
//! `score_samples(x) = -2^(-E[h(x)] / c(max_samples))`, where `h` is the path length
//! plus the average path length `c(n)` of an unbuilt subtree of `n` samples.
//!
//! Methods:
//! * [`IsolationMethod::Standard`]: axis-parallel random splits (Liu, Ting & Zhou 2008);
//! * [`IsolationMethod::Extended`]: random hyperplanes `(x - p)·n <= 0` whose normal
//!   has `extension_level + 1` non-zero coordinates (Hariri, Kind & Brunner, TKDE
//!   2021). This removes the axis-aligned artefacts of the score map.

use crate::data::{Dataset, FeatureKind, FeatureSpec};
use crate::error::{Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::random::{RandomTreeLimits, grow_random_tree};
use crate::tree::{Tree, TreeModel};

/// Average path length of an unsuccessful BST search among `n` points.
pub fn average_path_length(n: f64) -> f64 {
    if n <= 1.0 {
        0.0
    } else if n <= 2.0 {
        1.0
    } else {
        2.0 * ((n - 1.0).ln() + 0.577_215_664_901_532_9) - 2.0 * (n - 1.0) / n
    }
}

/// How trees isolate points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsolationMethod {
    /// One random feature and threshold per node.
    Standard,
    /// Random hyperplanes over `extension_level + 1` random features
    /// (`None` = all features, the fully extended forest).
    Extended { extension_level: Option<usize> },
}

/// Isolation forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationConfig {
    pub method: IsolationMethod,
    pub n_trees: usize,
    /// Rows per tree; `None` = `min(256, n)`.
    pub max_samples: Option<usize>,
    /// Expected outlier fraction; `None` = scikit-learn "auto" (offset -0.5).
    pub contamination: Option<f64>,
    pub bootstrap: bool,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for IsolationConfig {
    fn default() -> Self {
        Self {
            method: IsolationMethod::Standard,
            n_trees: 100,
            max_samples: None,
            contamination: None,
            bootstrap: false,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// Node of a [`HyperplaneTree`]: a leaf when `features` is empty.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperplaneNode {
    /// Features with a non-zero normal coordinate.
    pub features: Vec<u32>,
    /// Normal coordinates, one per entry of `features`.
    pub normal: Vec<f64>,
    /// Intercept point coordinates, one per entry of `features`.
    pub point: Vec<f64>,
    pub left: u32,
    pub right: u32,
    /// Path length of a leaf (`depth + c(n)`).
    pub value: f64,
}

/// A tree of oblique splits: go left when `sum_j n_j (x_j - p_j) <= 0`.
///
/// A missing value contributes 0 to the sum (it is placed on the hyperplane).
#[derive(Debug, Clone, PartialEq)]
pub struct HyperplaneTree {
    pub nodes: Vec<HyperplaneNode>,
}

impl HyperplaneTree {
    fn path_length(&self, ds: &Dataset<'_>, row: usize) -> f64 {
        let mut i = 0usize;
        loop {
            let node = &self.nodes[i];
            if node.features.is_empty() {
                return node.value;
            }
            let mut dot = 0.0;
            for ((&f, &n), &p) in node.features.iter().zip(&node.normal).zip(&node.point) {
                let x = ds.column(f as usize).value(row);
                if !x.is_nan() {
                    dot += n * (x - p);
                }
            }
            i = if dot <= 0.0 { node.left } else { node.right } as usize;
        }
    }

    fn grow(
        ds: &Dataset<'_>,
        rows: Vec<u32>,
        max_depth: usize,
        n_active: usize,
        rng: &mut Rng,
    ) -> Self {
        let p = ds.n_features();
        let leaf = |depth: usize, n: usize| HyperplaneNode {
            features: Vec::new(),
            normal: Vec::new(),
            point: Vec::new(),
            left: 0,
            right: 0,
            value: depth as f64 + average_path_length(n as f64),
        };
        let mut nodes = vec![leaf(0, rows.len())];
        let mut stack = vec![(0usize, rows, 0usize)];
        while let Some((id, rows, depth)) = stack.pop() {
            if depth >= max_depth || rows.len() <= 1 {
                nodes[id] = leaf(depth, rows.len());
                continue;
            }
            let mut features: Vec<u32> = rng
                .sample_indices(p, n_active)
                .into_iter()
                .map(|f| f as u32)
                .collect();
            features.sort_unstable();
            let normal: Vec<f64> = features.iter().map(|_| rng.normal()).collect();
            let point: Vec<f64> = features
                .iter()
                .map(|&f| {
                    let col = ds.column(f as usize);
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for &r in &rows {
                        let x = col.value(r as usize);
                        if !x.is_nan() {
                            lo = lo.min(x);
                            hi = hi.max(x);
                        }
                    }
                    if lo > hi { 0.0 } else { rng.uniform(lo, hi) }
                })
                .collect();
            let node = HyperplaneNode {
                features,
                normal,
                point,
                left: 0,
                right: 0,
                value: 0.0,
            };
            let (mut l, mut r) = (Vec::new(), Vec::new());
            for &row in &rows {
                let mut dot = 0.0;
                for ((&f, &n), &pt) in node.features.iter().zip(&node.normal).zip(&node.point) {
                    let x = ds.column(f as usize).value(row as usize);
                    if !x.is_nan() {
                        dot += n * (x - pt);
                    }
                }
                if dot <= 0.0 { l.push(row) } else { r.push(row) }
            }
            let left = nodes.len();
            nodes.push(leaf(depth + 1, l.len()));
            nodes.push(leaf(depth + 1, r.len()));
            nodes[id] = HyperplaneNode {
                left: left as u32,
                right: left as u32 + 1,
                ..node
            };
            stack.push((left + 1, r, depth + 1));
            stack.push((left, l, depth + 1));
        }
        Self { nodes }
    }
}

/// A fitted isolation forest.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationForest {
    pub specs: Vec<FeatureSpec>,
    /// Axis-parallel trees (standard method).
    pub trees: Vec<TreeModel>,
    /// Oblique trees (extended method); exactly one of `trees` / `hyperplane_trees`
    /// is non-empty.
    pub hyperplane_trees: Vec<HyperplaneTree>,
    pub max_samples: usize,
    /// `decision_function = score_samples - offset`.
    pub offset: f64,
}

impl IsolationForest {
    /// Fit on unlabeled data.
    pub fn fit(ds: &Dataset<'_>, cfg: &IsolationConfig) -> Result<Self> {
        Self::fit_weighted(ds, None, cfg)
    }

    /// Fit with sample weights: each tree's subsample is drawn with probabilities
    /// proportional to the weights (without replacement by Efraimidis–Spirakis
    /// keys, with replacement by inverse-CDF draws), so integer weights act like
    /// repeated rows. The contamination offset becomes a weighted quantile.
    pub fn fit_weighted(
        ds: &Dataset<'_>,
        sample_weight: Option<&[f64]>,
        cfg: &IsolationConfig,
    ) -> Result<Self> {
        ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
        if let Some(w) = sample_weight {
            ensure_data!(w.len() == ds.n_rows(), "sample_weight length mismatch");
            ensure_data!(
                w.iter().all(|v| v.is_finite() && *v >= 0.0),
                "sample_weight must be finite and >= 0"
            );
            ensure_data!(
                w.iter().filter(|&&v| v > 0.0).count() >= 2,
                "need at least two rows with positive weight"
            );
        }
        // Equal positive weights change nothing: keep the unweighted sampler.
        let sample_weight =
            sample_weight.filter(|w| w.iter().any(|v| *v != w[0]) || w.first() == Some(&0.0));
        if let Some(c) = cfg.contamination {
            ensure_param!(c > 0.0 && c <= 0.5, "contamination must be in (0, 0.5]");
        }
        let n = ds.n_rows();
        ensure_data!(n >= 2, "need at least two rows");
        let n_positive = sample_weight.map_or(n, |w| w.iter().filter(|&&v| v > 0.0).count());
        let m = cfg
            .max_samples
            .unwrap_or(256)
            .clamp(2, if cfg.bootstrap { n } else { n_positive });
        let cumulative: Vec<f64> = sample_weight
            .map(|w| {
                w.iter()
                    .scan(0.0, |acc, v| {
                        *acc += v;
                        Some(*acc)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let limits = RandomTreeLimits {
            max_depth: (m as f64).log2().ceil() as usize,
            min_samples_split: 2,
            min_samples_leaf: 1,
        };
        let n_active = match cfg.method {
            IsolationMethod::Standard => 0,
            IsolationMethod::Extended { extension_level } => {
                ensure_data!(
                    ds.columns()
                        .iter()
                        .all(|c| c.kind() == FeatureKind::Numerical),
                    "the extended isolation forest needs numerical features only"
                );
                let p = ds.n_features();
                let level = extension_level.unwrap_or(p - 1);
                ensure_param!(
                    level < p,
                    "extension_level must be < the number of features ({p})"
                );
                level + 1
            }
        };
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let sample = |rng: &mut Rng| -> Vec<u32> {
            match (sample_weight, cfg.bootstrap) {
                (None, true) => (0..m).map(|_| rng.below(n) as u32).collect(),
                (None, false) => rng
                    .sample_indices(n, m)
                    .into_iter()
                    .map(|i| i as u32)
                    .collect(),
                (Some(_), true) => {
                    let total = cumulative[n - 1];
                    (0..m)
                        .map(|_| {
                            let u = rng.next_f64() * total;
                            cumulative.partition_point(|&c| c <= u).min(n - 1) as u32
                        })
                        .collect()
                }
                (Some(w), false) => {
                    // Keep the m largest keys log(u) / w (zero weights never win).
                    let mut keys: Vec<(f64, u32)> = w
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v > 0.0)
                        .map(|(i, &v)| ((1.0 - rng.next_f64()).ln() / v, i as u32))
                        .collect();
                    keys.select_nth_unstable_by(m - 1, |a, b| {
                        b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
                    });
                    let mut rows: Vec<u32> = keys[..m].iter().map(|k| k.1).collect();
                    rows.sort_unstable();
                    rows
                }
            }
        };
        let (trees, hyperplane_trees) = if n_active == 0 {
            let trees = parallel::map_indexed(cfg.n_trees, threads, |t| {
                let mut rng = Rng::new(seeds[t]);
                let rows = sample(&mut rng);
                let mut tree = grow_random_tree(ds, rows, limits, &mut rng);
                Self::finalize(&mut tree);
                TreeModel::Standard(tree)
            });
            (trees, Vec::new())
        } else {
            let trees = parallel::map_indexed(cfg.n_trees, threads, |t| {
                let mut rng = Rng::new(seeds[t]);
                let rows = sample(&mut rng);
                HyperplaneTree::grow(ds, rows, limits.max_depth, n_active, &mut rng)
            });
            (Vec::new(), trees)
        };
        let mut model = Self {
            specs: ds.specs(),
            trees,
            hyperplane_trees,
            max_samples: m,
            offset: -0.5,
        };
        if let Some(c) = cfg.contamination {
            let mut s = model.score_samples(ds, cfg.n_jobs)?;
            model.offset = match sample_weight {
                None => {
                    s.sort_by(|a, b| a.total_cmp(b));
                    percentile(&s, 100.0 * c)
                }
                Some(w) => crate::objective::weighted_quantile(&s, Some(w), c),
            };
        }
        Ok(model)
    }

    /// Replace `[depth, n]` leaf payloads by the path length `depth + c(n)`.
    fn finalize(tree: &mut Tree) {
        let mut vals = Vec::with_capacity(tree.leaf_values.len() / 2);
        for leaf in tree.leaf_values.chunks(2) {
            vals.push(leaf[0] + average_path_length(leaf[1]));
        }
        tree.leaf_values = vals;
        tree.n_outputs = 1;
    }

    /// Anomaly score in `[-1, 0)`; lower is more abnormal (scikit-learn convention).
    pub fn score_samples(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let (depth, t) = if self.hyperplane_trees.is_empty() {
            let depth = super::sum_trees(&self.trees, ds, 1, &[0.0], n_jobs);
            (depth, self.trees.len() as f64)
        } else {
            let mut depth = vec![0.0; ds.n_rows()];
            let threads = parallel::resolve_threads(n_jobs);
            const CHUNK: usize = 1024;
            parallel::for_each_chunk_mut(&mut depth, CHUNK, threads, |chunk, out| {
                for (i, d) in out.iter_mut().enumerate() {
                    let row = chunk * CHUNK + i;
                    *d = self
                        .hyperplane_trees
                        .iter()
                        .map(|t| t.path_length(ds, row))
                        .sum();
                }
            });
            (depth, self.hyperplane_trees.len() as f64)
        };
        let c = average_path_length(self.max_samples as f64);
        Ok(depth
            .into_iter()
            .map(|d| -(2f64).powf(-(d / t) / c))
            .collect())
    }

    /// `score_samples - offset`; negative values are outliers.
    pub fn decision_function(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        Ok(self
            .score_samples(ds, n_jobs)?
            .into_iter()
            .map(|s| s - self.offset)
            .collect())
    }
}

/// Linear-interpolated percentile of sorted data (numpy default).
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_weights_act_like_repeated_rows() {
        let mut rng = Rng::new(5);
        let n = 600;
        let x: Vec<f64> = (0..2 * n).map(|_| rng.normal()).collect();
        // Weight 0 on half the rows, 3 on the others, against the data with the
        // weighted rows repeated three times.
        let w: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 3.0 } else { 0.0 }).collect();
        let mut rep = Vec::new();
        for i in (0..n).step_by(2) {
            for _ in 0..3 {
                rep.extend_from_slice(&x[2 * i..2 * i + 2]);
            }
        }
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let dr = Dataset::from_row_major_f64(&rep, rep.len() / 2, 2).unwrap();
        let cfg = IsolationConfig {
            n_trees: 400,
            ..Default::default()
        };
        let a = IsolationForest::fit_weighted(&ds, Some(&w), &cfg).unwrap();
        let b = IsolationForest::fit(&dr, &cfg).unwrap();
        let probe = [0.0, 0.0, 2.5, -2.5, 1.0, 0.5];
        let dp = Dataset::from_row_major_f64(&probe, 3, 2).unwrap();
        let (sa, sb) = (
            a.score_samples(&dp, 1).unwrap(),
            b.score_samples(&dp, 1).unwrap(),
        );
        for (u, v) in sa.iter().zip(&sb) {
            assert!((u - v).abs() < 0.02, "{sa:?} vs {sb:?}");
        }
        // A weight that dominates pulls the subsamples (and normality) to its row.
        let mut heavy = vec![1.0; n];
        heavy[0] = 1e6;
        let h = IsolationForest::fit_weighted(&ds, Some(&heavy), &cfg).unwrap();
        let p0 = Dataset::from_row_major_f64(&x[..2], 1, 2).unwrap();
        assert!(
            h.score_samples(&p0, 1).unwrap()[0]
                > IsolationForest::fit(&ds, &cfg)
                    .unwrap()
                    .score_samples(&p0, 1)
                    .unwrap()[0]
        );
        assert!(IsolationForest::fit_weighted(&ds, Some(&[1.0; 3]), &cfg).is_err());
    }

    #[test]
    fn outliers_score_lower() {
        let mut rng = Rng::new(0);
        let mut x = Vec::new();
        for _ in 0..500 {
            x.extend([rng.normal(), rng.normal()]);
        }
        x.extend([8.0, 8.0]);
        let ds = Dataset::from_row_major_f64(&x, 501, 2).unwrap();
        let cfg = IsolationConfig {
            contamination: Some(0.01),
            ..Default::default()
        };
        let f = IsolationForest::fit(&ds, &cfg).unwrap();
        let s = f.score_samples(&ds, 1).unwrap();
        let min = s.iter().copied().fold(f64::INFINITY, f64::min);
        assert_eq!(s[500], min);
        let d = f.decision_function(&ds, 1).unwrap();
        assert!(d[500] < 0.0);
    }

    #[test]
    fn extended_forest_scores_outliers_and_is_thread_independent() {
        let mut rng = Rng::new(1);
        let mut x = Vec::new();
        for _ in 0..3000 {
            let t = rng.normal();
            x.extend([t, t + 0.1 * rng.normal(), rng.normal()]);
        }
        // Off the correlated direction but inside each marginal range (more rows than
        // one prediction chunk, so chunked parallel scoring is exercised).
        x.extend([2.0, -2.0, 0.0]);
        x.extend([f64::NAN, 0.0, 0.0]);
        let ds = Dataset::from_row_major_f64(&x, 3002, 3).unwrap();
        // Rank of the off-axis outlier among the inliers (0 = most abnormal).
        let rank = |level: Option<usize>| {
            let cfg = IsolationConfig {
                method: IsolationMethod::Extended {
                    extension_level: level,
                },
                n_trees: 300,
                ..Default::default()
            };
            let f = IsolationForest::fit(&ds, &cfg).unwrap();
            assert!(f.trees.is_empty() && f.hyperplane_trees.len() == 300);
            let s = f.score_samples(&ds, 1).unwrap();
            assert!(s.iter().all(|v| v.is_finite() && *v < 0.0 && *v >= -1.0));
            assert_eq!(s, f.score_samples(&ds, 4).unwrap());
            s[..3000].iter().filter(|&&v| v < s[3000]).count()
        };
        // Axis-parallel cuts (level 0) barely see a point that is only abnormal
        // across features; oblique cuts do (the motivation of the extended forest).
        let (axis, full) = (rank(Some(0)), rank(None));
        assert!(full < 30, "fully extended rank {full}");
        assert!(full < axis, "extended {full} vs axis-parallel {axis}");
        let bad = IsolationConfig {
            method: IsolationMethod::Extended {
                extension_level: Some(3),
            },
            ..Default::default()
        };
        assert!(IsolationForest::fit(&ds, &bad).is_err());
    }
}
