//! Bamboo Random Forest: bagged histogram trees (Breiman 2001), with
//! Extra-Trees (`Splitter::Random`) and honest leaves as options.
//!
//! Classification trees are grown on one-hot targets with `g = -w·y, h = w`, so the
//! split gain equals the weighted Gini decrease and leaf values are class
//! frequencies; regression uses squared error (variance reduction, leaf mean).

use crate::binning::{Binner, BinningConfig};
use crate::data::{Dataset, FeatureSpec};
use crate::error::{Result, ensure_data, ensure_param};
use crate::metrics::{Metric, argmax};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::learner::GrowContext;
use crate::tree::{Gradients, MaxFeatures, TreeConfig, TreeModel, grow_tree};

/// What the forest predicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForestTask {
    /// `n_targets` real-valued targets.
    Regression { n_targets: usize },
    /// Class codes `0..n_classes`.
    Classification { n_classes: usize },
}

impl ForestTask {
    /// Number of outputs per row.
    pub fn n_outputs(&self) -> usize {
        match *self {
            Self::Regression { n_targets } => n_targets,
            Self::Classification { n_classes } => n_classes,
        }
    }
}

/// Forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ForestConfig {
    pub n_trees: usize,
    pub tree: TreeConfig,
    /// Sample rows with replacement for each tree.
    pub bootstrap: bool,
    /// Fraction of rows drawn per tree (default 1.0).
    pub max_samples: f64,
    /// Compute the out-of-bag score (requires `bootstrap`).
    pub oob_score: bool,
    pub binning: BinningConfig,
    pub seed: u64,
    pub n_jobs: i32,
}

impl ForestConfig {
    /// scikit-learn-like defaults for a task.
    pub fn default_for(task: ForestTask) -> Self {
        let max_features = match task {
            ForestTask::Classification { .. } => MaxFeatures::Sqrt,
            ForestTask::Regression { .. } => MaxFeatures::All,
        };
        Self {
            n_trees: 100,
            tree: TreeConfig {
                max_features,
                ..TreeConfig::default()
            },
            bootstrap: true,
            max_samples: 1.0,
            oob_score: false,
            binning: BinningConfig::default(),
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted random forest.
#[derive(Debug, Clone, PartialEq)]
pub struct RandomForest {
    pub task: ForestTask,
    pub specs: Vec<FeatureSpec>,
    pub trees: Vec<TreeModel>,
    pub feature_importances: Vec<f64>,
    /// Accuracy (classification) or R² (regression) on out-of-bag rows.
    pub oob_score: Option<f64>,
}

fn tree_rows(n: usize, cfg: &ForestConfig, rng: &mut Rng) -> Vec<u32> {
    let m = ((n as f64) * cfg.max_samples).round().max(1.0) as usize;
    if cfg.bootstrap {
        (0..m).map(|_| rng.below(n) as u32).collect()
    } else if m >= n {
        (0..n as u32).collect()
    } else {
        let mut r: Vec<u32> = rng
            .sample_indices(n, m)
            .into_iter()
            .map(|i| i as u32)
            .collect();
        r.sort_unstable();
        r
    }
}

impl RandomForest {
    /// Fit a forest. `y` is row-major `n x n_targets` for regression, class codes
    /// for classification.
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        task: ForestTask,
        cfg: &ForestConfig,
    ) -> Result<Self> {
        cfg.tree.validate()?;
        ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
        ensure_param!(
            cfg.max_samples > 0.0 && cfg.max_samples <= 1.0,
            "max_samples must be in (0, 1]"
        );
        ensure_param!(
            !cfg.oob_score || cfg.bootstrap,
            "oob_score requires bootstrap=True"
        );
        let n = ds.n_rows();
        ensure_data!(n > 0, "empty dataset");
        let k = task.n_outputs();
        ensure_data!(k >= 1, "need at least one output");
        let y_len_ok = match task {
            ForestTask::Regression { n_targets } => y.len() == n * n_targets,
            ForestTask::Classification { .. } => y.len() == n,
        };
        ensure_data!(
            y_len_ok,
            "target length {} does not match {} rows",
            y.len(),
            n
        );
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        if let ForestTask::Classification { n_classes } = task {
            ensure_data!(
                y.iter()
                    .all(|&v| v >= 0.0 && v.fract() == 0.0 && (v as usize) < n_classes),
                "class codes must be integers in [0, n_classes)"
            );
        }
        if let Some(w) = sample_weight {
            ensure_data!(
                w.len() == n && w.iter().all(|&v| v >= 0.0 && v.is_finite()),
                "invalid sample_weight"
            );
        }

        let binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let bins = binner.transform(ds, cfg.n_jobs)?;

        let mut grad = vec![0.0; n * k];
        let mut hess = vec![0.0; n * k];
        for i in 0..n {
            let w = sample_weight.map_or(1.0, |w| w[i]);
            match task {
                ForestTask::Regression { .. } => {
                    for j in 0..k {
                        grad[i * k + j] = -w * y[i * k + j];
                    }
                }
                ForestTask::Classification { .. } => grad[i * k + y[i] as usize] = -w,
            }
            hess[i * k..(i + 1) * k].iter_mut().for_each(|h| *h = w);
        }
        let g = Gradients {
            k,
            grad: &grad,
            hess: &hess,
        };
        let tree_cfg = TreeConfig {
            l2: cfg.tree.l2.max(0.0),
            ..cfg.tree.clone()
        };
        tree_cfg.check_monotone(ds.n_features(), &bins.is_categorical, k)?;
        tree_cfg.check_interactions(ds.n_features())?;
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let inner_threads = if cfg.n_trees >= threads { 1 } else { threads };
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads: inner_threads,
        };
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let trees: Vec<TreeModel> = parallel::map_indexed(cfg.n_trees, threads, |t| {
            let mut rng = Rng::new(seeds[t]);
            let rows = tree_rows(n, cfg, &mut rng);
            grow_tree(&tree_cfg, &ctx, &g, rows, &mut rng)
        });

        let oob_score = if cfg.oob_score {
            let mut acc = vec![0.0; n * k];
            let mut cnt = vec![0u32; n];
            for (t, tree) in trees.iter().enumerate() {
                let mut rng = Rng::new(seeds[t]);
                let rows = tree_rows(n, cfg, &mut rng);
                let mut in_bag = vec![false; n];
                rows.iter().for_each(|&r| in_bag[r as usize] = true);
                for i in (0..n).filter(|&i| !in_bag[i]) {
                    let v = tree.leaf_value(tree.leaf_index_binned(&bins, i));
                    for j in 0..k {
                        acc[i * k + j] += v[j];
                    }
                    cnt[i] += 1;
                }
            }
            let idx: Vec<usize> = (0..n).filter(|&i| cnt[i] > 0).collect();
            if idx.is_empty() {
                None
            } else {
                let yy: Vec<f64> = match task {
                    ForestTask::Classification { .. } => idx.iter().map(|&i| y[i]).collect(),
                    ForestTask::Regression { .. } => idx
                        .iter()
                        .flat_map(|&i| y[i * k..(i + 1) * k].to_vec())
                        .collect(),
                };
                let mut pp = Vec::with_capacity(idx.len() * k);
                for &i in &idx {
                    pp.extend(acc[i * k..(i + 1) * k].iter().map(|v| v / cnt[i] as f64));
                }
                Some(match task {
                    ForestTask::Classification { .. } => {
                        let hits = idx
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| argmax(&pp[j * k..(j + 1) * k]) == yy[j] as usize)
                            .count();
                        hits as f64 / idx.len() as f64
                    }
                    ForestTask::Regression { .. } => Metric::R2.evaluate(&yy, &pp, 1, None),
                })
            }
        } else {
            None
        };

        let feature_importances = super::gain_importances(&trees, ds.n_features());
        Ok(Self {
            task,
            specs: ds.specs(),
            trees,
            feature_importances,
            oob_score,
        })
    }

    /// Number of outputs per row.
    pub fn n_outputs(&self) -> usize {
        self.task.n_outputs()
    }

    /// Average of the trees: regression values or class probabilities (`n x k`).
    pub fn predict(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let k = self.n_outputs();
        let mut out = super::sum_trees(&self.trees, ds, k, &vec![0.0; k], n_jobs);
        let inv = 1.0 / self.trees.len() as f64;
        out.iter_mut().for_each(|v| *v *= inv);
        Ok(out)
    }

    /// SHAP values of [`Self::predict`], `n x (n_features + 1) x n_outputs`
    /// (last column: expected value).
    pub fn shap_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let k = self.n_outputs();
        let scale = 1.0 / self.trees.len() as f64;
        Ok(super::shap_values(
            &self.trees,
            ds,
            k,
            &vec![0.0; k],
            scale,
            self.specs.len(),
            None,
            n_jobs,
        ))
    }

    /// Leaf index per (row, tree).
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        Ok(super::leaf_indices(&self.trees, ds, n_jobs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xor_data(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let (a, b) = (rng.next_f64(), rng.next_f64());
            x.extend([a, b, rng.next_f64()]);
            y.push(if (a > 0.5) ^ (b > 0.5) { 1.0 } else { 0.0 });
        }
        (x, y)
    }

    #[test]
    fn classifier_learns_xor() {
        let (x, y) = xor_data(2000, 1);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 3).unwrap();
        let task = ForestTask::Classification { n_classes: 2 };
        let mut cfg = ForestConfig::default_for(task);
        cfg.n_trees = 30;
        cfg.oob_score = true;
        let f = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        let (xt, yt) = xor_data(1000, 2);
        let dt = Dataset::from_row_major_f64(&xt, yt.len(), 3).unwrap();
        let p = f.predict(&dt, 1).unwrap();
        let acc = Metric::Accuracy.evaluate(&yt, &p, 2, None);
        assert!(acc > 0.95, "accuracy {acc}");
        assert!(f.oob_score.unwrap() > 0.9);
        assert!(f.feature_importances[2] < f.feature_importances[0]);
    }

    #[test]
    fn deterministic_across_thread_counts() {
        let (x, y) = xor_data(500, 3);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 3).unwrap();
        let task = ForestTask::Regression { n_targets: 1 };
        let mut cfg = ForestConfig::default_for(task);
        cfg.n_trees = 8;
        cfg.n_jobs = 1;
        let a = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        cfg.n_jobs = 4;
        let b = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        assert_eq!(a.predict(&ds, 1).unwrap(), b.predict(&ds, 3).unwrap());
    }
}
