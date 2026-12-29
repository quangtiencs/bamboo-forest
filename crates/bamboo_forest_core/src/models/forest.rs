//! Random forests: bagged histogram trees (Breiman 2001), with
//! Extra-Trees (`Splitter::Random`) and honest leaves as options.
//!
//! Classification trees are grown on one-hot targets with `g = -w·y, h = w`, so the
//! split gain equals the weighted Gini decrease and leaf values are class
//! frequencies; regression uses squared error (variance reduction, leaf mean).

use crate::binning::{Binner, BinningConfig};
use crate::collective::{Communicator, Failure, Lane, Reducer, RowKeys, poisson_count, uniform_at};
use crate::data::{Dataset, FeatureSpec};
use crate::distributed::ShardData;
use crate::error::{Result, ensure_data, ensure_param};
use crate::metrics::{Metric, argmax};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::learner::GrowContext;
use crate::tree::{
    Gradients, LeafEstimation, MaxFeatures, ObliqueBasis, TreeConfig, TreeModel, grow_tree,
    grow_tree_reduced,
};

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
    /// Keep training targets per leaf (out-of-bag rows with bootstrap, else all
    /// rows; single-output regression) for quantile regression forests.
    pub store_leaf_targets: bool,
    pub binning: BinningConfig,
    pub seed: u64,
    pub n_jobs: i32,
}

/// Fraction of the rows that estimate honest leaves of a forest (the rest
/// grow the structure), chosen on the TabArena-Lite datasets
/// (`docs/algorithms/defaults.rst`).
pub const FOREST_HONEST_FRACTION: f64 = 0.2;

impl ForestConfig {
    /// Defaults for a task: scikit-learn's, except that classification trees
    /// have honest leaves ([`FOREST_HONEST_FRACTION`] of the rows estimate the
    /// class frequencies).
    pub fn default_for(task: ForestTask) -> Self {
        let (max_features, leaf_estimation) = match task {
            ForestTask::Classification { .. } => (
                MaxFeatures::Sqrt,
                LeafEstimation::Honest(FOREST_HONEST_FRACTION),
            ),
            ForestTask::Regression { .. } => (MaxFeatures::All, LeafEstimation::Shared),
        };
        Self {
            n_trees: 100,
            tree: TreeConfig {
                max_features,
                leaf_estimation,
                ..TreeConfig::default()
            },
            bootstrap: true,
            max_samples: 1.0,
            oob_score: false,
            store_leaf_targets: false,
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
    /// Accuracy (classification) or R² (regression; mean over targets) on
    /// out-of-bag rows.
    pub oob_score: Option<f64>,
    /// Training targets per leaf, one entry per tree (when stored).
    pub leaf_targets: Vec<LeafTargets>,
    /// Row sampling of the trees, for out-of-bag proximities (`None` when every
    /// tree saw every row, or for models saved before format version 7).
    pub bags: Option<Bags>,
}

/// Training targets of each leaf of one tree (CSR layout): leaf `l` holds
/// `values[offsets[l]..offsets[l + 1]]`, sorted, with matching `weights`
/// (sample weights).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LeafTargets {
    pub offsets: Vec<u32>,
    pub values: Vec<f64>,
    pub weights: Vec<f64>,
}

impl LeafTargets {
    /// Group `(leaf, value, weight)` triples of one tree with `n_leaves` leaves.
    fn build(n_leaves: usize, mut items: Vec<(u32, f64, f64)>) -> Self {
        items.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut offsets = vec![0u32; n_leaves + 1];
        for &(leaf, _, _) in &items {
            offsets[leaf as usize + 1] += 1;
        }
        for l in 0..n_leaves {
            offsets[l + 1] += offsets[l];
        }
        Self {
            offsets,
            values: items.iter().map(|t| t.1).collect(),
            weights: items.iter().map(|t| t.2).collect(),
        }
    }

    fn leaf(&self, l: usize) -> (&[f64], &[f64]) {
        let (a, b) = (self.offsets[l] as usize, self.offsets[l + 1] as usize);
        (&self.values[a..b], &self.weights[a..b])
    }
}

/// Smallest value whose cumulative weight reaches `q` of the total (NaN if empty).
fn weighted_quantile(pool: &mut [(f64, f64)], q: f64) -> f64 {
    if pool.is_empty() {
        return f64::NAN;
    }
    pool.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pool.iter().map(|p| p.1).sum();
    let target = q * total;
    let mut cum = 0.0;
    for &(v, w) in pool.iter() {
        cum += w;
        if cum >= target - 1e-12 * total {
            return v;
        }
    }
    pool[pool.len() - 1].0
}

fn tree_rows(n: usize, cfg: &ForestConfig, rng: &mut Rng) -> Vec<u32> {
    sample_rows(n, cfg.bootstrap, cfg.max_samples, rng)
}

fn tree_rows_count(n: usize, cfg: &ForestConfig) -> usize {
    ((n as f64) * cfg.max_samples).round().max(1.0) as usize
}

fn sample_rows(n: usize, bootstrap: bool, max_samples: f64, rng: &mut Rng) -> Vec<u32> {
    let m = ((n as f64) * max_samples).round().max(1.0) as usize;
    if bootstrap {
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

/// How each tree drew its training rows, to recover out-of-bag rows after
/// fitting (stored when trees do not see every row).
#[derive(Debug, Clone, PartialEq)]
pub struct Bags {
    pub n_rows: usize,
    pub bootstrap: bool,
    pub max_samples: f64,
    /// Seed of each tree's generator (its first draws are the rows).
    pub seeds: Vec<u64>,
}

impl Bags {
    /// Out-of-bag mask of the training rows over the trees.
    pub(crate) fn oob_mask(&self) -> super::OobMask {
        let (n, t) = (self.n_rows, self.seeds.len());
        let words = t.div_ceil(64).max(1);
        let mut bits = vec![0u64; n * words];
        for (j, &seed) in self.seeds.iter().enumerate() {
            let mut in_bag = vec![false; n];
            let mut rng = Rng::new(seed);
            for r in sample_rows(n, self.bootstrap, self.max_samples, &mut rng) {
                in_bag[r as usize] = true;
            }
            for i in (0..n).filter(|&i| !in_bag[i]) {
                bits[i * words + j / 64] |= 1 << (j % 64);
            }
        }
        super::OobMask { bits, words }
    }
}

/// Validate the configuration of a forest.
fn validate_config(cfg: &ForestConfig) -> Result<()> {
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
    Ok(())
}

/// Validate forest targets: `n x n_targets` finite values, or class codes.
fn check_targets(y: &[f64], n: usize, task: ForestTask) -> Result<()> {
    ensure_data!(task.n_outputs() >= 1, "need at least one output");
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
    Ok(())
}

/// Forest gradients: `g = -w·y` (one-hot classes), `h = w`, row-major `n x k`.
fn forest_gradients(
    y: &[f64],
    sample_weight: Option<&[f64]>,
    task: ForestTask,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let k = task.n_outputs();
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
    (grad, hess)
}

/// Rows of tree `seed` on a worker's shard: Poisson(`max_samples`) copies of each
/// row with bootstrap, Bernoulli(`max_samples`) without, all rows otherwise. The
/// draws key on the rows' numbers, so they do not depend on the split of the
/// rows across workers.
fn shard_rows(n: usize, keys: &RowKeys, cfg: &ForestConfig, seed: u64) -> Vec<u32> {
    let seed = seed ^ 0xB007_5EED_B007_5EED;
    if cfg.bootstrap {
        let mut rows = Vec::with_capacity(n + n / 8);
        for (i, id) in keys.iter().enumerate().take(n) {
            let c = poisson_count(cfg.max_samples, uniform_at(seed, id));
            rows.extend(std::iter::repeat_n(i as u32, c as usize));
        }
        rows
    } else if cfg.max_samples < 1.0 {
        keys.iter()
            .take(n)
            .enumerate()
            .filter(|&(_, id)| uniform_at(seed, id) < cfg.max_samples)
            .map(|(i, _)| i as u32)
            .collect()
    } else {
        (0..n as u32).collect()
    }
}

impl RandomForest {
    /// Fit a forest on a worker's shard of binned rows (see
    /// [`crate::distributed`]): trees are spread over `lanes` lanes of `comm`,
    /// grown concurrently, and every statistic is reduced across workers, so
    /// every worker returns the same forest.
    pub(crate) fn fit_shard(
        shard: ShardData<'_>,
        task: ForestTask,
        cfg: &ForestConfig,
        comm: &dyn Communicator,
        failure: &Failure,
        lanes: usize,
    ) -> Result<Self> {
        validate_config(cfg)?;
        let ShardData {
            bins,
            feature_bins,
            specs,
            y,
            sample_weight,
            group: _,
            keys,
            total: _,
            forced,
        } = shard;
        ensure_param!(
            !matches!(cfg.tree.leaf_estimation, LeafEstimation::Honest(_)),
            "honest leaves are not available in distributed fits"
        );
        ensure_param!(
            cfg.tree.oblique.is_none(),
            "oblique splits are not available in distributed fits"
        );
        ensure_param!(
            !cfg.store_leaf_targets,
            "store_leaf_targets (quantile forests) is not available in distributed fits"
        );
        let n = bins.n_rows;
        check_targets(y, n, task)?;
        let k = task.n_outputs();
        let (grad, hess) = forest_gradients(y, sample_weight, task, n);
        let g = Gradients {
            k,
            grad: &grad,
            hess: &hess,
        };
        let tree_cfg = TreeConfig {
            l2: cfg.tree.l2.max(0.0),
            ..cfg.tree.clone()
        };
        tree_cfg.check_monotone(bins.n_features(), &bins.is_categorical, k)?;
        tree_cfg.check_interactions(bins.n_features())?;
        let threads = parallel::resolve_threads(cfg.n_jobs);
        // `lanes` is agreed by every worker (threads differ between machines).
        let lanes = lanes.min(cfg.n_trees).min(comm.lanes()).max(1);
        let ctx = GrowContext {
            bins,
            feature_bins,
            threads: (threads / lanes).max(1),
            oblique: None,
        };
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        // Lane `l` grows trees `l, l + lanes, ...` in order on every worker.
        let grow_lane = |lane: usize| -> Vec<(usize, TreeModel)> {
            let red = Lane {
                forced,
                ..Lane::new(comm, lane, failure)
            };
            (lane..cfg.n_trees)
                .step_by(lanes)
                .map(|t| {
                    let rows = shard_rows(n, keys, cfg, seeds[t]);
                    let mut rng = Rng::new(seeds[t]);
                    (
                        t,
                        grow_tree_reduced(&tree_cfg, &ctx, &g, rows, &mut rng, &red).0,
                    )
                })
                .collect()
        };
        let grown: Vec<(usize, TreeModel)> = if lanes == 1 {
            grow_lane(0)
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..lanes).map(|l| s.spawn(move || grow_lane(l))).collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("tree lane panicked"))
                    .collect()
            })
        };
        failure.check()?;
        let mut slots: Vec<Option<TreeModel>> = (0..cfg.n_trees).map(|_| None).collect();
        for (t, tree) in grown {
            slots[t] = Some(tree);
        }
        let trees: Vec<TreeModel> = slots
            .into_iter()
            .map(|t| t.expect("every tree is grown"))
            .collect();

        let red = Lane {
            forced,
            ..Lane::new(comm, 0, failure)
        };
        let oob_score = if cfg.oob_score {
            let mut acc = vec![0.0; n * k];
            let mut cnt = vec![0u32; n];
            for (t, tree) in trees.iter().enumerate() {
                let mut in_bag = vec![false; n];
                for r in shard_rows(n, keys, cfg, seeds[t]) {
                    in_bag[r as usize] = true;
                }
                for i in (0..n).filter(|&i| !in_bag[i]) {
                    let v = tree.leaf_value(tree.leaf_index_binned(bins, i));
                    for j in 0..k {
                        acc[i * k + j] += v[j];
                    }
                    cnt[i] += 1;
                }
            }
            let idx: Vec<usize> = (0..n).filter(|&i| cnt[i] > 0).collect();
            let pred = |i: usize, j: usize| acc[i * k + j] / f64::from(cnt[i]);
            match task {
                ForestTask::Classification { .. } => {
                    let hits = idx
                        .iter()
                        .filter(|&&i| {
                            let p: Vec<f64> = (0..k).map(|j| pred(i, j)).collect();
                            argmax(&p) == y[i] as usize
                        })
                        .count();
                    let mut s = [hits as f64, idx.len() as f64];
                    red.sum(&mut s);
                    (s[1] > 0.0).then(|| s[0] / s[1])
                }
                ForestTask::Regression { .. } => {
                    // Mean R² over targets, from reduced sums (two passes, as the
                    // standalone metric: means first, then squared deviations).
                    let mut s = vec![0.0; k + 1];
                    for &i in &idx {
                        for j in 0..k {
                            s[j] += y[i * k + j];
                        }
                    }
                    s[k] = idx.len() as f64;
                    red.sum(&mut s);
                    let count = s[k];
                    let means: Vec<f64> = s[..k].iter().map(|v| v / count).collect();
                    let mut d = vec![0.0; 2 * k];
                    for &i in &idx {
                        for j in 0..k {
                            d[j] += (y[i * k + j] - pred(i, j)).powi(2);
                            d[k + j] += (y[i * k + j] - means[j]).powi(2);
                        }
                    }
                    red.sum(&mut d);
                    (count > 0.0).then(|| {
                        (0..k)
                            .map(|j| {
                                if d[k + j] > 0.0 {
                                    1.0 - d[j] / d[k + j]
                                } else {
                                    0.0
                                }
                            })
                            .sum::<f64>()
                            / k as f64
                    })
                }
            }
        } else {
            None
        };
        failure.check()?;
        let feature_importances = super::gain_importances(&trees, bins.n_features());
        Ok(Self {
            task,
            specs: specs.to_vec(),
            trees,
            feature_importances,
            oob_score,
            leaf_targets: Vec::new(),
            bags: None,
        })
    }

    /// Fit a forest. `y` is row-major `n x n_targets` for regression, class codes
    /// for classification.
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        task: ForestTask,
        cfg: &ForestConfig,
    ) -> Result<Self> {
        validate_config(cfg)?;
        let n = ds.n_rows();
        ensure_data!(n > 0, "empty dataset");
        check_targets(y, n, task)?;
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let k = task.n_outputs();

        let binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let mut bins = binner.transform(ds, cfg.n_jobs)?;
        if cfg.tree.needs_raw() {
            bins.keep_raw(ds);
        }

        let (grad, hess) = forest_gradients(y, sample_weight, task, n);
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
        let oblique = ObliqueBasis::new(&tree_cfg, &binner.features, &bins)?;
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads: inner_threads,
            oblique: oblique.as_ref(),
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
                    // Mean of the per-target R² (scikit-learn's "uniform_average"):
                    // pooling the targets would let the largest-scale one dominate.
                    ForestTask::Regression { .. } => {
                        (0..k)
                            .map(|j| {
                                let col = |v: &[f64]| -> Vec<f64> {
                                    v.iter().skip(j).step_by(k).copied().collect()
                                };
                                Metric::R2.evaluate(&col(&yy), &col(&pp), 1, None)
                            })
                            .sum::<f64>()
                            / k as f64
                    }
                })
            }
        } else {
            None
        };

        let leaf_targets = if cfg.store_leaf_targets {
            ensure_param!(
                matches!(task, ForestTask::Regression { n_targets: 1 }),
                "store_leaf_targets needs single-output regression"
            );
            parallel::map_indexed(trees.len(), threads, |t| {
                // Out-of-bag rows: the tree did not choose its splits on them, so
                // its leaves hold an honest sample of the conditional distribution
                // (in-bag targets are too concentrated: intervals under-cover).
                // Without bootstrap every row is used (Meinshausen 2006).
                let tree = &trees[t];
                let rows: Vec<u32> = if cfg.bootstrap {
                    let mut rng = Rng::new(seeds[t]);
                    let mut in_bag = vec![false; n];
                    for r in tree_rows(n, cfg, &mut rng) {
                        in_bag[r as usize] = true;
                    }
                    (0..n as u32).filter(|&r| !in_bag[r as usize]).collect()
                } else {
                    (0..n as u32).collect()
                };
                let items = rows
                    .iter()
                    .map(|&r| {
                        let r = r as usize;
                        let leaf = tree.leaf_index_binned(&bins, r) as u32;
                        (leaf, y[r], sample_weight.map_or(1.0, |w| w[r]))
                    })
                    .filter(|it| it.2 > 0.0)
                    .collect();
                LeafTargets::build(tree.n_leaves(), items)
            })
        } else {
            Vec::new()
        };

        let feature_importances = super::gain_importances(&trees, ds.n_features());
        Ok(Self {
            task,
            specs: ds.specs(),
            trees,
            feature_importances,
            oob_score,
            leaf_targets,
            bags: (cfg.bootstrap || tree_rows_count(n, cfg) < n).then_some(Bags {
                n_rows: n,
                bootstrap: cfg.bootstrap,
                max_samples: cfg.max_samples,
                seeds,
            }),
        })
    }

    /// Conditional quantiles (quantile regression forest): row `i` gets the
    /// `levels[i]`-quantile of the training targets weighted by
    /// `w_j(x) = mean over trees of w_j / W(leaf of x)` for the rows `j` sharing
    /// the leaf of `x`.
    pub fn quantile(&self, ds: &Dataset<'_>, levels: &[f64], n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        ensure_param!(
            !self.leaf_targets.is_empty(),
            "quantiles need a forest fitted with store_leaf_targets"
        );
        let n = ds.n_rows();
        ensure_data!(levels.len() == n, "one quantile level per row expected");
        let threads = parallel::resolve_threads(n_jobs);
        Ok(parallel::map_indexed(n, threads, |i| {
            let q = levels[i];
            if !(0.0..=1.0).contains(&q) {
                return f64::NAN;
            }
            let mut pool: Vec<(f64, f64)> = Vec::new();
            for (tree, lt) in self.trees.iter().zip(&self.leaf_targets) {
                let (vals, ws) = lt.leaf(tree.leaf_index(ds, i));
                let total: f64 = ws.iter().sum();
                if total > 0.0 {
                    pool.extend(vals.iter().zip(ws).map(|(&v, &w)| (v, w / total)));
                }
            }
            weighted_quantile(&mut pool, q)
        }))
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
        self.shap(ds, n_jobs, false)
    }

    /// SHAP interaction values, `n x (n_features + 1) x (n_features + 1) x k`
    /// (see `models::shap_interactions`).
    pub fn shap_interaction_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        self.shap(ds, n_jobs, true)
    }

    /// Interventional SHAP values of [`Self::predict`] against `background`
    /// (see `models::shap_interventional`), laid out like [`Self::shap_values`].
    pub fn shap_values_interventional(
        &self,
        ds: &Dataset<'_>,
        background: &Dataset<'_>,
        n_jobs: i32,
    ) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        background.check_schema(&self.specs)?;
        super::check_axis_aligned(&self.trees)?;
        let k = self.n_outputs();
        Ok(super::shap_interventional(
            &self.trees,
            ds,
            background,
            k,
            &vec![0.0; k],
            1.0 / self.trees.len() as f64,
            self.specs.len(),
            None,
            n_jobs,
        ))
    }

    fn shap(&self, ds: &Dataset<'_>, n_jobs: i32, interactions: bool) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        super::check_axis_aligned(&self.trees)?;
        let k = self.n_outputs();
        let scale = 1.0 / self.trees.len() as f64;
        Ok(super::shap_fn(interactions)(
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

    /// Out-of-bag predictions of the training rows `ds` (`n x k`): the average
    /// over the trees that did not see each row, NaN for a row every tree saw.
    pub fn oob_predict(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let bags = self.bags.as_ref().ok_or_else(|| {
            crate::BambooForestError::InvalidParameter(
                "out-of-bag predictions need trees that do not see every row".into(),
            )
        })?;
        ensure_data!(
            ds.n_rows() == bags.n_rows,
            "out-of-bag predictions need the training rows"
        );
        let mask = bags.oob_mask();
        let k = self.n_outputs();
        let threads = parallel::resolve_threads(n_jobs);
        let rows: Vec<Vec<f64>> = parallel::map_indexed(ds.n_rows(), threads, |i| {
            let mut acc = vec![0.0; k];
            let mut count = 0usize;
            for (t, tree) in self.trees.iter().enumerate() {
                if mask.get(i, t) {
                    let v = tree.leaf_value(tree.leaf_index(ds, i));
                    acc.iter_mut().zip(v).for_each(|(a, b)| *a += b);
                    count += 1;
                }
            }
            acc.iter_mut().for_each(|a| {
                *a = if count > 0 {
                    *a / count as f64
                } else {
                    f64::NAN
                }
            });
            acc
        });
        Ok(rows.concat())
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
    fn quantile_forest_intervals_cover_heteroscedastic_noise() {
        // y = x + (0.1 + x) * u, u ~ U(-1, 1): conditional quantiles are known.
        let mut rng = Rng::new(2);
        let sample = |rng: &mut Rng, n: usize| -> (Vec<f64>, Vec<f64>) {
            let x: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let y = x
                .iter()
                .map(|&a| a + (0.1 + a) * (2.0 * rng.next_f64() - 1.0))
                .collect();
            (x, y)
        };
        let (x, y) = sample(&mut rng, 4000);
        let ds = Dataset::from_row_major_f64(&x, x.len(), 1).unwrap();
        let task = ForestTask::Regression { n_targets: 1 };
        let mut cfg = ForestConfig::default_for(task);
        cfg.n_trees = 50;
        cfg.tree.min_samples_leaf = 10;
        cfg.store_leaf_targets = true;
        let m = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        let (xt, yt) = sample(&mut rng, 2000);
        let dt = Dataset::from_row_major_f64(&xt, xt.len(), 1).unwrap();
        let lo = m.quantile(&dt, &vec![0.05; xt.len()], 1).unwrap();
        let hi = m.quantile(&dt, &vec![0.95; xt.len()], 4).unwrap();
        let inside = (0..xt.len())
            .filter(|&i| lo[i] <= yt[i] && yt[i] <= hi[i])
            .count();
        let coverage = inside as f64 / xt.len() as f64;
        assert!((0.85..0.95).contains(&coverage), "{coverage}");
        // The interval widens with x, as the noise does.
        let probe = Dataset::from_row_major_f64(&[0.1, 0.9], 2, 1).unwrap();
        let lo = m.quantile(&probe, &[0.05, 0.05], 1).unwrap();
        let hi = m.quantile(&probe, &[0.95, 0.95], 1).unwrap();
        assert!(hi[1] - lo[1] > 2.5 * (hi[0] - lo[0]), "{lo:?} {hi:?}");
        // Errors: no stored targets, classification.
        cfg.store_leaf_targets = false;
        let plain = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        assert!(plain.quantile(&probe, &[0.5, 0.5], 1).is_err());
        let ctask = ForestTask::Classification { n_classes: 2 };
        let mut ccfg = ForestConfig::default_for(ctask);
        ccfg.store_leaf_targets = true;
        let labels: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.5)).collect();
        assert!(RandomForest::fit(&ds, &labels, None, ctask, &ccfg).is_err());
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
    fn constant_features_do_not_stop_trees() {
        // One informative feature among 40 constant ones: with sqrt(41) = 6 candidate
        // features per node, most draws hold only constant columns. They must not
        // count, or most trees would stop at the root.
        let n = 1000;
        let mut rng = Rng::new(5);
        let p = 41;
        let mut x = vec![0.0; n * p];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let v = rng.next_f64();
            x[i * p + 17] = v;
            y[i] = f64::from(v > 0.5);
        }
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        let task = ForestTask::Classification { n_classes: 2 };
        let mut cfg = ForestConfig::default_for(task);
        cfg.n_trees = 20;
        let f = RandomForest::fit(&ds, &y, None, task, &cfg).unwrap();
        assert!(
            f.trees.iter().all(|t| t.n_leaves() > 1),
            "a tree stopped at its root"
        );
        let acc = Metric::Accuracy.evaluate(&y, &f.predict(&ds, 1).unwrap(), 2, None);
        assert!(acc > 0.99, "accuracy {acc}");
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
