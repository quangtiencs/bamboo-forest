//! Bamboo Isolation Forest (Liu, Ting & Zhou 2008), scikit-learn compatible scores.
//!
//! `score_samples(x) = -2^(-E[h(x)] / c(max_samples))`, where `h` is the path length
//! plus the average path length `c(n)` of an unbuilt subtree of `n` samples.

use crate::data::{Dataset, FeatureSpec};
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

/// Isolation forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationConfig {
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
            n_trees: 100,
            max_samples: None,
            contamination: None,
            bootstrap: false,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted isolation forest.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationForest {
    pub specs: Vec<FeatureSpec>,
    pub trees: Vec<TreeModel>,
    pub max_samples: usize,
    /// `decision_function = score_samples - offset`.
    pub offset: f64,
}

impl IsolationForest {
    /// Fit on unlabeled data.
    pub fn fit(ds: &Dataset<'_>, cfg: &IsolationConfig) -> Result<Self> {
        ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
        if let Some(c) = cfg.contamination {
            ensure_param!(c > 0.0 && c <= 0.5, "contamination must be in (0, 0.5]");
        }
        let n = ds.n_rows();
        ensure_data!(n >= 2, "need at least two rows");
        let m = cfg.max_samples.unwrap_or(256).clamp(2, n);
        let limits = RandomTreeLimits {
            max_depth: (m as f64).log2().ceil() as usize,
            min_samples_split: 2,
            min_samples_leaf: 1,
        };
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let trees = parallel::map_indexed(cfg.n_trees, threads, |t| {
            let mut rng = Rng::new(seeds[t]);
            let rows: Vec<u32> = if cfg.bootstrap {
                (0..m).map(|_| rng.below(n) as u32).collect()
            } else {
                rng.sample_indices(n, m)
                    .into_iter()
                    .map(|i| i as u32)
                    .collect()
            };
            let mut tree = grow_random_tree(ds, rows, limits, &mut rng);
            Self::finalize(&mut tree);
            TreeModel::Standard(tree)
        });
        let mut model = Self {
            specs: ds.specs(),
            trees,
            max_samples: m,
            offset: -0.5,
        };
        if let Some(c) = cfg.contamination {
            let mut s = model.score_samples(ds, cfg.n_jobs)?;
            s.sort_by(|a, b| a.total_cmp(b));
            model.offset = percentile(&s, 100.0 * c);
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
        let depth = super::sum_trees(&self.trees, ds, 1, &[0.0], n_jobs);
        let c = average_path_length(self.max_samples as f64);
        let t = self.trees.len() as f64;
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
}
