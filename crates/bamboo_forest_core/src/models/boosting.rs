//! Gradient boosting: Newton gradient boosting of histogram trees.
//!
//! Defaults follow CatBoost: symmetric (oblivious) trees of depth 6, L2 leaf
//! regularisation 3, ~254 bins, row subsampling. Multiclass uses one multi-output
//! tree per iteration (like CatBoost's `MultiClass`).

use super::cat_encoding::{CatCombinations, CatEncoding, StatsConfig, TargetEncoding};
use super::ordered::OrderedState;
use crate::binning::{BinnedMatrix, Binner, BinningConfig, FeatureBins};
use crate::collective::{
    Communicator, Failure, Lane, Local, Reducer, RowIds, RowKeys, uniform_at, weighted_quantiles,
};
use crate::data::{ColumnData, Dataset, FeatureSpec};
use crate::distributed::ShardData;
use crate::error::{Result, ensure_data, ensure_param};
use crate::metrics::{Metric, Progress, StopHook, StopRule, Stopper, TrainingLog};
use crate::objective::rank::{Groups, missing_groups};
use crate::objective::{Loss, weighted_quantile};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::learner::GrowContext;
use crate::tree::{
    Gradients, GrowthPolicy, LeafEstimation, ObliqueBasis, TreeConfig, TreeModel,
    grow_tree_reduced, split,
};

/// Row sampling of each boosting iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// Bernoulli(`subsample`) per row.
    Uniform,
    /// Minimal variance sampling (Ibragimov & Gusev, NeurIPS 2019): row `i` is kept
    /// with probability `min(1, ĝ_i / μ)`, `ĝ_i = sqrt(|g_i|² + λ h_i²)`, and its
    /// gradient and hessian are reweighted by `1 / p_i` (unbiased split scores).
    Mvs,
}

impl Sampling {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "uniform" | "bernoulli" => Ok(Self::Uniform),
            "mvs" => Ok(Self::Mvs),
            _ => Err(crate::error::BambooForestError::InvalidParameter(format!(
                "unknown sampling '{s}' (expected 'uniform' or 'mvs')"
            ))),
        }
    }
}

/// How the gradients that choose the tree structure are computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoostingType {
    /// From the current model, fitted on every row (standard boosting).
    Plain,
    /// From supporting models that never saw the row (CatBoost's ordered
    /// boosting, see `models::ordered`).
    Ordered,
}

impl BoostingType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "plain" => Ok(Self::Plain),
            "ordered" => Ok(Self::Ordered),
            _ => Err(crate::error::BambooForestError::InvalidParameter(format!(
                "unknown boosting_type '{s}' (expected 'plain' or 'ordered')"
            ))),
        }
    }
}

/// MVS scores `sqrt(|g|² + λ |h|²)` of the rows, given `(Σ|g|, Σh)`.
fn mvs_scores(grad: &[f64], hess: &[f64], k: usize, sg: f64, sh: f64) -> Vec<f64> {
    // λ = (Σ|g| / Σh)²: the squared magnitude of a root Newton step, so that
    // the hessian term matters exactly where gradients are small.
    let lambda = if sh > 0.0 { (sg / sh).powi(2) } else { 0.0 };
    (0..grad.len() / k)
        .map(|i| {
            let (g, h) = (&grad[i * k..(i + 1) * k], &hess[i * k..(i + 1) * k]);
            (g.iter().map(|v| v * v).sum::<f64>() + lambda * h.iter().map(|v| v * v).sum::<f64>())
                .sqrt()
        })
        .collect()
}

/// `(Σ|g|, Σh)`.
fn mvs_sums(grad: &[f64], hess: &[f64]) -> (f64, f64) {
    grad.iter()
        .zip(hess)
        .fold((0.0, 0.0), |(a, b), (g, h)| (a + g.abs(), b + h))
}

/// MVS keep probabilities for `n` rows with `k` outputs; their sum is
/// `subsample · n` (up to rows capped at 1).
fn mvs_probabilities(grad: &[f64], hess: &[f64], k: usize, subsample: f64) -> Vec<f64> {
    let n = grad.len() / k;
    let (sg, sh) = mvs_sums(grad, hess);
    let score = mvs_scores(grad, hess, k, sg, sh);
    // μ with Σ min(1, ĝ/μ) = target: rows above μ are kept surely; the rest share
    // the remaining budget in proportion to ĝ. Solved on an evenly strided
    // subset of at most 16 384 scores (the 1 / p reweighting keeps split scores
    // unbiased whatever μ is; only the expected sample size is approximate).
    let stride = n.div_ceil(1 << 14).max(1);
    let sorted: Vec<f64> = score.iter().step_by(stride).copied().collect();
    mvs_keep(&score, sorted, subsample)
}

/// Seed of the rows that set the MVS threshold of a distributed fit.
const MVS_SUBSET_SEED: u64 = 0x4D56_535F_5355_4253;

/// [`mvs_probabilities`] of a worker's rows: the sums are reduced and μ is
/// solved on a subset of about 2^14 rows drawn from their numbers (so the same
/// rows whatever worker holds them), gathered from every worker.
fn mvs_probabilities_shard(
    grad: &[f64],
    hess: &[f64],
    k: usize,
    subsample: f64,
    red: &dyn Reducer,
    keys: &RowKeys,
    total: usize,
) -> Vec<f64> {
    let (sg, sh) = mvs_sums(grad, hess);
    let mut sums = [sg, sh];
    red.sum(&mut sums);
    let score = mvs_scores(grad, hess, k, sums[0], sums[1]);
    let share = ((1u64 << 14) as f64 / total.max(1) as f64).min(1.0);
    let mut mine = Vec::new();
    for (v, id) in score.iter().zip(keys.iter()) {
        if uniform_at(MVS_SUBSET_SEED, id) < share {
            mine.extend_from_slice(&v.to_le_bytes());
        }
    }
    let Some(all) = red.gather(&mine) else {
        return vec![1.0; score.len()];
    };
    let sorted: Vec<f64> = all
        .iter()
        .flat_map(|b| b.chunks_exact(8))
        .map(|c| f64::from_le_bytes(c.try_into().expect("8-byte chunk")))
        .collect();
    mvs_keep(&score, sorted, subsample)
}

/// Keep probabilities `min(1, score / μ)`, μ solved on `sorted` (any order).
fn mvs_keep(score: &[f64], mut sorted: Vec<f64>, subsample: f64) -> Vec<f64> {
    let n = score.len();
    let target = subsample * sorted.len() as f64;
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut tail: f64 = sorted.iter().sum();
    let mut mu = f64::INFINITY;
    for (top, &v) in sorted.iter().enumerate() {
        // `top` rows capped at 1, the others proportional: μ = tail / (target - top).
        let budget = target - top as f64;
        if budget <= 0.0 {
            break;
        }
        let m = tail / budget;
        if v <= m {
            mu = m;
            break;
        }
        tail -= v;
    }
    if !mu.is_finite() || mu <= 0.0 {
        return vec![1.0; n];
    }
    score.iter().map(|s| (s / mu).min(1.0)).collect()
}

/// Largest number of trees an [`BoostConfig::auto_iterations`] fit grows
/// before it stops early.
pub const AUTO_MAX_ITER: usize = 5000;
/// Number of trees of an [`BoostConfig::auto_iterations`] fit that has no
/// held-out rows to stop on (too few rows, or a distributed fit without an
/// eval set).
pub const AUTO_FALLBACK_ITER: usize = 500;
/// Fraction of the rows an [`BoostConfig::auto_iterations`] fit holds out.
pub const AUTO_VALIDATION_FRACTION: f64 = 0.1;
/// The refit on every row grows this many times the best number of trees
/// found on the other rows (it sees `1 / (1 - fraction)` times as many rows).
pub const AUTO_REFIT_FACTOR: f64 = 1.1;
/// Default patience of an [`BoostConfig::auto_iterations`] fit.
pub const AUTO_EARLY_STOPPING_ROUNDS: usize = 100;
/// Below this many rows an [`BoostConfig::auto_iterations`] fit holds no rows
/// out and grows [`AUTO_FALLBACK_ITER`] trees.
pub const AUTO_MIN_ROWS: usize = 200;

/// Boosting hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct BoostConfig {
    /// Number of trees (iterations), or the most trees when
    /// `auto_iterations` holds.
    pub n_iter: usize,
    /// Choose the number of trees from the data (`docs/algorithms/defaults.rst`):
    /// stop early on the eval set and keep the best iteration; without an eval
    /// set, stop early on [`AUTO_VALIDATION_FRACTION`] of the rows held out
    /// (stratified by class, or whole query groups), then refit on every row
    /// with [`AUTO_REFIT_FACTOR`] times the best number of trees. The patience
    /// is `early_stopping_rounds`, by default [`AUTO_EARLY_STOPPING_ROUNDS`].
    pub auto_iterations: bool,
    pub learning_rate: f64,
    pub loss: Loss,
    pub tree: TreeConfig,
    /// Fraction of rows sampled per iteration.
    pub subsample: f64,
    /// How rows are sampled: uniformly, or by minimal variance sampling.
    pub sampling: Sampling,
    pub binning: BinningConfig,
    /// Stop when the eval metrics have not improved for this many iterations
    /// (which metrics: `early_stopping_rule`).
    pub early_stopping_rounds: Option<usize>,
    /// Metrics on the eval set, the first one choosing the best iteration
    /// (empty = the loss's natural metric).
    pub eval_metrics: Vec<Metric>,
    /// Minimum improvement counted by early stopping: one for every metric,
    /// or one for all.
    pub tolerance: Vec<f64>,
    /// Which stale metrics stop training.
    pub early_stopping_rule: StopRule,
    /// A user's rule called after each iteration (not a parameter: the
    /// bindings set it).
    pub stop_hook: Option<StopHook>,
    /// Categorical features: native splits or ordered target statistics.
    pub cat_encoding: CatEncoding,
    /// Prior weight `a` of the target statistics.
    pub cat_prior_weight: f64,
    /// Priors of the target statistics (see `StatsConfig::priors`).
    pub cat_priors: Vec<f64>,
    /// Category frequency columns (see `StatsConfig::counter`).
    pub cat_counter: bool,
    /// Categorical features combined into one target-statistics feature:
    /// `UpTo(1)` (none) to `UpTo(4)` (every subset of 2 to 4 features), or
    /// `Auto` (the high-cardinality ones, see `CatCombinations`).
    pub cat_combinations: CatCombinations,
    /// Noise on oblivious split scores (CatBoost's `random_strength`): standard
    /// deviation `random_strength * (sum g^2 / sum h) * m / (1 + m)` with
    /// `m = n exp(-iteration * learning_rate)`, i.e. the scale of the gain of a
    /// pure-noise split, fading as the model grows. 0 = off.
    pub random_strength: f64,
    /// Absolute-error and quantile losses: replace each Newton leaf value by the
    /// (weighted) quantile of the residuals of its rows.
    pub leaf_refit: bool,
    pub boosting_type: BoostingType,
    /// Permutations of ordered boosting (one per iteration in turn).
    pub n_permutations: usize,
    pub seed: u64,
    pub n_jobs: i32,
}

impl BoostConfig {
    /// CatBoost-like defaults for a loss.
    pub fn default_for(loss: Loss) -> Self {
        Self {
            n_iter: AUTO_FALLBACK_ITER,
            auto_iterations: false,
            learning_rate: 0.08,
            loss,
            tree: TreeConfig {
                growth: GrowthPolicy::Oblivious,
                max_depth: Some(6),
                l2: 3.0,
                min_samples_leaf: 1,
                ..TreeConfig::default()
            },
            subsample: 0.8,
            sampling: Sampling::Uniform,
            random_strength: 0.0,
            leaf_refit: true,
            boosting_type: BoostingType::Plain,
            n_permutations: 4,
            binning: BinningConfig {
                max_bins: 254,
                ..BinningConfig::default()
            },
            early_stopping_rounds: None,
            eval_metrics: Vec::new(),
            tolerance: vec![0.0],
            early_stopping_rule: StopRule::First,
            stop_hook: None,
            cat_encoding: CatEncoding::Auto,
            cat_prior_weight: 1.0,
            cat_priors: Vec::new(),
            cat_counter: false,
            cat_combinations: CatCombinations::UpTo(1),
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// Held-out data for monitoring / early stopping.
#[derive(Debug, Clone, Copy)]
pub struct EvalSet<'a, 'b> {
    pub data: &'b Dataset<'a>,
    pub y: &'b [f64],
    pub sample_weight: Option<&'b [f64]>,
    /// Query group of every row (ranking losses).
    pub group: Option<&'b [u64]>,
}

/// A fitted boosting model.
#[derive(Debug, Clone, PartialEq)]
pub struct Booster {
    pub loss: Loss,
    pub specs: Vec<FeatureSpec>,
    pub base_score: Vec<f64>,
    pub trees: Vec<TreeModel>,
    /// Iteration with the best eval score (when an eval set was given).
    pub best_iteration: Option<usize>,
    /// Eval metric after each iteration.
    pub eval_history: Vec<f64>,
    /// Loss on the training rows and the eval set after each iteration, and
    /// the names of the loss and eval metric.
    pub log: TrainingLog,
    pub feature_importances: Vec<f64>,
    /// Target statistics replacing some categorical features (empty = none).
    pub cat_encoding: TargetEncoding,
}

fn add_tree_binned(
    tree: &TreeModel,
    bins: &BinnedMatrix,
    raw: &mut [f64],
    k: usize,
    threads: usize,
) {
    parallel::for_each_chunk_mut(raw, 4096 * k, threads, |ci, chunk| {
        let start = ci * 4096;
        tree.add_binned(bins, |j| start + j, chunk);
    });
}

impl BoostConfig {
    /// The configuration of an [`Self::auto_iterations`] fit that holds no rows
    /// out: early stopping on the eval set when there is one (`has_eval`),
    /// else [`AUTO_FALLBACK_ITER`] trees. Other configurations are unchanged.
    pub fn without_holdout(&self, has_eval: bool) -> Self {
        let mut cfg = self.clone();
        if cfg.auto_iterations {
            cfg.auto_iterations = false;
            if has_eval {
                cfg.early_stopping_rounds = Some(
                    cfg.early_stopping_rounds
                        .unwrap_or(AUTO_EARLY_STOPPING_ROUNDS),
                );
            } else {
                cfg.n_iter = cfg.n_iter.min(AUTO_FALLBACK_ITER);
                cfg.early_stopping_rounds = None;
            }
        }
        cfg
    }
}

/// Rows held out by an `auto_iterations` fit (sorted), the others training:
/// [`AUTO_VALIDATION_FRACTION`] of every class for classification losses
/// (none of a class with one row), of the query groups for ranking losses,
/// else of the rows. `None` when there are too few rows to hold any out.
fn holdout_rows(
    y: &[f64],
    group: Option<&[u64]>,
    loss: Loss,
    n: usize,
    seed: u64,
) -> Option<(Vec<usize>, Vec<usize>)> {
    if n < AUTO_MIN_ROWS {
        return None;
    }
    let mut rng = Rng::new(seed ^ 0x5851_F42D_4C95_7F2D);
    let take = |count: usize| (count as f64 * AUTO_VALIDATION_FRACTION).round() as usize;
    let mut held = vec![false; n];
    if let (true, Some(ids)) = (loss.is_ranking(), group) {
        let mut groups: Vec<u64> = ids.to_vec();
        groups.sort_unstable();
        groups.dedup();
        rng.shuffle(&mut groups);
        let k = take(groups.len()).min(groups.len().saturating_sub(1));
        let chosen: std::collections::HashSet<u64> = groups[..k].iter().copied().collect();
        for (i, g) in ids.iter().enumerate() {
            held[i] = chosen.contains(g);
        }
    } else if loss.is_classification() {
        let mut by_class: std::collections::BTreeMap<u64, Vec<usize>> = Default::default();
        for (i, &v) in y.iter().enumerate() {
            by_class.entry(v.to_bits()).or_default().push(i);
        }
        for rows in by_class.values_mut() {
            rng.shuffle(rows);
            let k = take(rows.len()).min(rows.len() - 1);
            for &i in &rows[..k] {
                held[i] = true;
            }
        }
    } else {
        let mut rows: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut rows);
        for &i in &rows[..take(n)] {
            held[i] = true;
        }
    }
    let (val, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| held[i]);
    (!val.is_empty() && !train.is_empty()).then_some((train, val))
}

/// Values of `rows` of a row-major matrix with `width` values per row.
fn take_rows<T: Copy>(values: &[T], rows: &[usize], width: usize) -> Vec<T> {
    rows.iter()
        .flat_map(|&i| values[i * width..(i + 1) * width].iter().copied())
        .collect()
}

/// Validate the parameters every fit checks first.
fn validate_config(cfg: &BoostConfig) -> Result<()> {
    cfg.tree.validate()?;
    ensure_param!(cfg.n_iter >= 1, "n_iter must be >= 1");
    ensure_param!(cfg.learning_rate > 0.0, "learning_rate must be > 0");
    ensure_param!(
        cfg.subsample > 0.0 && cfg.subsample <= 1.0,
        "subsample must be in (0, 1]"
    );
    Ok(())
}

/// Held-out rows, binned with the training bins.
#[derive(Debug)]
pub(crate) struct EvalBinned<'a> {
    pub bins: BinnedMatrix,
    pub y: &'a [f64],
    pub sample_weight: Option<&'a [f64]>,
    pub groups: Option<Groups>,
}

impl<'a> EvalBinned<'a> {
    /// Bin held-out rows, grouping them for a ranking loss.
    fn new(
        cfg: &BoostConfig,
        binner: &Binner,
        data: &Dataset<'_>,
        e: &EvalSet<'_, 'a>,
    ) -> Result<Self> {
        let groups = match (cfg.loss.is_ranking(), e.group) {
            (true, Some(ids)) => {
                ensure_data!(
                    ids.len() == data.n_rows(),
                    "eval group has {} values for {} rows",
                    ids.len(),
                    data.n_rows()
                );
                Some(Groups::new(ids, None, e.sample_weight)?)
            }
            (true, None) => {
                return Err(crate::error::BambooForestError::InvalidData(
                    "a ranking eval set needs the query group of every row".into(),
                ));
            }
            (false, Some(_)) => {
                return Err(crate::error::BambooForestError::InvalidData(
                    "eval groups are only used by ranking losses".into(),
                ));
            }
            (false, None) => None,
        };
        let mut bins = binner.transform(data, cfg.n_jobs)?;
        if cfg.tree.needs_raw() {
            bins.keep_raw(data);
        }
        Ok(Self {
            bins,
            y: e.y,
            sample_weight: e.sample_weight,
            groups,
        })
    }
}

/// Seed of the random draws of ranking losses at iteration `it`.
fn rank_seed(seed: u64, it: usize) -> u64 {
    (seed ^ 0x5241_4E4B_5345_4544) ^ (it as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407)
}

/// What the boosting loop learns.
#[derive(Debug)]
pub(crate) struct Trained {
    pub base_score: Vec<f64>,
    pub trees: Vec<TreeModel>,
    pub history: Vec<f64>,
    pub log: TrainingLog,
    pub best_iteration: Option<usize>,
}

/// The boosting loop on binned rows: the whole data set (`ids` = `Local`, `red`
/// = `Local`) or a worker's shard of it (statistics reduced with `red`).
pub(crate) fn train(
    cfg: &BoostConfig,
    mut tree_cfg: TreeConfig,
    bins: &BinnedMatrix,
    feature_bins: &[FeatureBins],
    y: &[f64],
    sample_weight: Option<&[f64]>,
    eval: Option<&EvalBinned<'_>>,
    groups: Option<&Groups>,
    ids: RowIds,
    red: &dyn Reducer,
) -> Result<Trained> {
    let n = bins.n_rows;
    let k = cfg.loss.n_outputs();
    let tw = cfg.loss.target_width();
    let threads = parallel::resolve_threads(cfg.n_jobs);
    let dist = red.is_distributed();
    let oblique = ObliqueBasis::new(&tree_cfg, feature_bins, bins)?;
    let ctx = GrowContext {
        bins,
        feature_bins,
        threads,
        oblique: oblique.as_ref(),
    };

    let base_score = if dist {
        cfg.loss.init_score_reduced(y, sample_weight, red)
    } else {
        cfg.loss.init_score(y, sample_weight)
    };
    let mut raw: Vec<f64> = (0..n).flat_map(|_| base_score.iter().copied()).collect();

    let loss_metric = cfg.loss.default_metric();
    let metrics: Vec<Metric> = if cfg.eval_metrics.is_empty() {
        vec![loss_metric]
    } else {
        cfg.eval_metrics.clone()
    };
    let rank_loss = match cfg.loss {
        Loss::Rank(r) => Some(r),
        _ => None,
    };
    if rank_loss.is_some() {
        ensure_data!(groups.is_some(), "{}", missing_groups());
    }
    for metric in &metrics {
        if rank_loss.is_some() {
            ensure_param!(
                metric.is_ranking(),
                "ranking losses are evaluated by ranking metrics (ndcg, map, mrr, err, \
                 precision@k, recall@k, query_auc), not '{}'",
                metric.name()
            );
        } else {
            ensure_param!(
                !metric.is_ranking(),
                "metric '{}' ranks the rows of query groups: it needs a ranking loss",
                metric.name()
            );
        }
        ensure_param!(
            tw == 1 || matches!(metric, Metric::Rmse | Metric::Mae | Metric::R2),
            "metric '{}' is not available for multi-output regression (rmse, mae, r2)",
            metric.name()
        );
    }
    crate::metrics::ensure_tolerances(&cfg.tolerance, metrics.len())?;
    let mut eval_state = match eval {
        Some(e) => {
            ensure_data!(
                e.y.len() == e.bins.n_rows * tw,
                "eval target length mismatch"
            );
            let er: Vec<f64> = (0..e.bins.n_rows)
                .flat_map(|_| base_score.iter().copied())
                .collect();
            Some((&e.bins, er))
        }
        None => None,
    };
    // Trackers run whenever there is an eval set (the best iteration is
    // reported to a stop hook); they stop training only with
    // `early_stopping_rounds`.
    let mut stopper = match eval_state {
        Some(_) => Some(Stopper::new(
            cfg.early_stopping_rounds.unwrap_or(usize::MAX / 2),
            &cfg.tolerance,
            &metrics,
            cfg.early_stopping_rule,
        )?),
        None => None,
    };

    // Leaf refitting: absolute error and quantile losses without monotone
    // constraints (refitted values would ignore the constraints' bounds).
    let refit_alpha = match cfg.loss {
        Loss::AbsoluteError if cfg.leaf_refit && !tree_cfg.has_monotone() => Some(0.5),
        Loss::Quantile { alpha } if cfg.leaf_refit && !tree_cfg.has_monotone() => Some(alpha),
        _ => None,
    };
    let mut grad = vec![0.0; n * k];
    let mut hess = vec![0.0; n * k];
    let mut rng = Rng::new(cfg.seed);
    let mut ordered = if cfg.boosting_type == BoostingType::Ordered {
        ensure_param!(cfg.n_permutations >= 1, "n_permutations must be >= 1");
        ensure_param!(
            !matches!(tree_cfg.leaf_estimation, LeafEstimation::Honest(_)),
            "boosting_type='ordered' does not support honest trees"
        );
        ensure_param!(
            !tree_cfg.has_monotone(),
            "boosting_type='ordered' does not support monotone constraints"
        );
        ensure_param!(
            cfg.sampling != Sampling::Mvs || cfg.subsample >= 1.0,
            "boosting_type='ordered' supports uniform sampling only"
        );
        ensure_param!(
            rank_loss.is_none(),
            "boosting_type='ordered' is not available for ranking losses"
        );
        let mut perm_rng = Rng::new(cfg.seed ^ 0x0BDE_5EED_0BDE_5EED);
        Some(OrderedState::new(
            y,
            sample_weight,
            &base_score,
            tw,
            cfg.n_permutations,
            &mut perm_rng,
        ))
    } else {
        None
    };
    let (mut ograd, mut ohess) = match ordered {
        Some(_) => (vec![0.0; n * k], vec![0.0; n * k]),
        None => (Vec::new(), Vec::new()),
    };
    let mut trees = Vec::with_capacity(cfg.n_iter);
    let mut log = TrainingLog::for_metrics(loss_metric, &metrics);
    let mut best_iteration = None;

    for it in 0..cfg.n_iter {
        // Element-wise, so chunking cannot change the result.
        const CHUNK: usize = 8192;
        if let (Some(r), Some(groups)) = (rank_loss, groups) {
            // Group by group (a group lives on one worker).
            r.gradients(
                groups,
                y,
                &raw,
                rank_seed(cfg.seed, it),
                &mut grad,
                &mut hess,
                threads,
            );
        } else {
            parallel::for_each_chunk_pair_mut(
                &mut grad,
                &mut hess,
                CHUNK * k,
                CHUNK * k,
                if n >= 4 * CHUNK { threads } else { 1 },
                |ci, gc, hc| {
                    let (st, en) = (ci * CHUNK, (ci * CHUNK + gc.len() / k).min(n));
                    cfg.loss.gradients(
                        &y[st * tw..en * tw],
                        &raw[st * k..en * k],
                        sample_weight.map(|w| &w[st..en]),
                        gc,
                        hc,
                    );
                },
            );
        }
        // Sampled rows grow the tree; the others (`unsampled`) are scored by
        // traversal, the sampled ones from the leaf partition of the growth.
        let mut unsampled: Vec<u32> = Vec::new();
        let keep = match cfg.sampling {
            Sampling::Mvs if cfg.subsample < 1.0 => Some(match ids {
                RowIds::Local => mvs_probabilities(&grad, &hess, k, cfg.subsample),
                RowIds::Shard { keys, total } => {
                    mvs_probabilities_shard(&grad, &hess, k, cfg.subsample, red, keys, total)
                }
            }),
            _ => None,
        };
        let rows: Vec<u32> = if cfg.subsample < 1.0 {
            let mut r = Vec::with_capacity(n);
            // Standalone rows draw in sequence; a shard's rows draw from
            // their global numbers, whatever worker holds them.
            let mut shard_ids = match ids {
                RowIds::Local => None,
                RowIds::Shard { keys, .. } => Some((rng.next_u64(), keys.iter())),
            };
            for i in 0..n as u32 {
                let p = keep.as_ref().map_or(cfg.subsample, |q| q[i as usize]);
                let u = match &mut shard_ids {
                    None => rng.next_f64(),
                    Some((seed, ids)) => uniform_at(*seed, ids.next().expect("one key per row")),
                };
                if u < p {
                    r.push(i);
                } else {
                    unsampled.push(i);
                }
            }
            let mut sampled = [r.len() as f64];
            red.sum(&mut sampled);
            if sampled[0] < 2.0 {
                unsampled.clear();
                (0..n as u32).collect()
            } else {
                r
            }
        } else {
            (0..n as u32).collect()
        };
        if let Some(q) = &keep
            && !unsampled.is_empty()
        {
            for &r in &rows {
                let (r, inv) = (r as usize, 1.0 / q[r as usize]);
                grad[r * k..(r + 1) * k].iter_mut().for_each(|v| *v *= inv);
                hess[r * k..(r + 1) * k].iter_mut().for_each(|v| *v *= inv);
            }
        }
        if let Some(st) = &ordered {
            st.gradients(it % st.len(), cfg.loss, &mut ograd, &mut ohess);
        }
        let g = match ordered {
            Some(_) => Gradients {
                k,
                grad: &ograd,
                hess: &ohess,
            },
            None => Gradients {
                k,
                grad: &grad,
                hess: &hess,
            },
        };
        if cfg.random_strength > 0.0 {
            let (g2, h): (f64, f64) = grad
                .iter()
                .zip(&hess)
                .fold((0.0, 0.0), |(a, b), (g, h)| (a + g * g, b + h));
            let mut sums = [g2, h];
            red.sum(&mut sums);
            let [g2, h] = sums;
            let m = (ids.total(n) as f64).ln() - it as f64 * cfg.learning_rate;
            let fade = 1.0 / (1.0 + (-m).exp());
            tree_cfg.score_noise = cfg.random_strength * g2 / h.max(f64::MIN_POSITIVE) * fade;
        }
        let mut tree_rng = rng.fork(it as u64);
        let (mut tree, partition) =
            grow_tree_reduced(&tree_cfg, &ctx, &g, rows, &mut tree_rng, red);
        if red.failed() {
            break;
        }
        let honest = matches!(tree_cfg.leaf_estimation, LeafEstimation::Honest(_));
        if ordered.is_some() {
            // The structure came from ordered gradients; the leaf values are
            // Newton steps over the ordinary gradients of the rows in each leaf.
            let values = tree.leaf_values_mut();
            let mut e = vec![0.0; 2 * k + 1];
            for &(leaf, st, en) in &partition.leaves {
                e.iter_mut().for_each(|v| *v = 0.0);
                for &r in &partition.rows[st..en] {
                    let r = r as usize;
                    for c in 0..k {
                        e[c] += grad[r * k + c];
                        e[k + c] += hess[r * k + c];
                    }
                    e[2 * k] += 1.0;
                }
                let leaf = leaf as usize;
                split::leaf_values(
                    &e,
                    k,
                    tree_cfg.l1,
                    tree_cfg.l2,
                    &mut values[leaf * k..(leaf + 1) * k],
                );
            }
        }
        if let Some(alpha) = refit_alpha
            && !honest
        {
            // Residual quantile of the rows that grew each leaf (MVS rows keep
            // their inverse-probability weights).
            let n_leaves = tree.n_leaves();
            let values = tree.leaf_values_mut();
            // Distributed, every leaf's residuals are collected for one exact
            // reduced quantile search over all leaves.
            let mut groups: Vec<Vec<(f64, f64)>> =
                vec![Vec::new(); if dist { n_leaves } else { 0 }];
            for &(leaf, st, en) in &partition.leaves {
                let rows = &partition.rows[st..en];
                let res: Vec<f64> = rows
                    .iter()
                    .map(|&r| y[r as usize] - raw[r as usize])
                    .collect();
                let w: Option<Vec<f64>> = (sample_weight.is_some() || keep.is_some()).then(|| {
                    rows.iter()
                        .map(|&r| {
                            let r = r as usize;
                            let inv = match &keep {
                                Some(q) if !unsampled.is_empty() => 1.0 / q[r],
                                _ => 1.0,
                            };
                            sample_weight.map_or(1.0, |w| w[r]) * inv
                        })
                        .collect()
                });
                if dist {
                    let ws = w.as_deref();
                    groups[leaf as usize].extend(
                        res.iter()
                            .enumerate()
                            .map(|(j, &v)| (v, ws.map_or(1.0, |w| w[j]))),
                    );
                } else {
                    values[leaf as usize] = weighted_quantile(&res, w.as_deref(), alpha);
                }
            }
            if dist {
                let q = weighted_quantiles(red, &mut groups, alpha);
                values.copy_from_slice(&q);
            }
        }
        tree.scale(cfg.learning_rate);
        if !honest && partition.len() + unsampled.len() == n {
            for &(leaf, st, en) in &partition.leaves {
                let v = tree.leaf_value(leaf as usize);
                for &r in &partition.rows[st..en] {
                    let r = r as usize;
                    for (a, b) in raw[r * k..(r + 1) * k].iter_mut().zip(v) {
                        *a += b;
                    }
                }
            }
            let mut leaves = vec![0u32; unsampled.len()];
            tree.leaf_indices_binned(bins, |j| unsampled[j] as usize, &mut leaves);
            for (&r, &leaf) in unsampled.iter().zip(&leaves) {
                let r = r as usize;
                let v = tree.leaf_value(leaf as usize);
                for (a, b) in raw[r * k..(r + 1) * k].iter_mut().zip(v) {
                    *a += b;
                }
            }
        } else {
            add_tree_binned(&tree, bins, &mut raw, k, threads);
        }
        if let Some(st) = ordered.as_mut() {
            let mut leaf_of = vec![0u32; n];
            tree.leaf_indices_binned(bins, |j| j, &mut leaf_of);
            st.update(
                cfg.loss,
                &leaf_of,
                tree.n_leaves(),
                tree_cfg.l1,
                tree_cfg.l2,
                cfg.learning_rate,
            );
        }
        // The loss on every training row (shards' parts summed across workers).
        let mut parts = train_parts(
            cfg.loss,
            loss_metric,
            y,
            &raw,
            (k, tw),
            sample_weight,
            groups,
            threads,
        );
        red.sum(&mut parts);
        log.train_loss.push(loss_metric.finish(parts));
        let mut scores = Vec::new();
        if let Some((eb, er)) = eval_state.as_mut() {
            add_tree_binned(&tree, eb, er, k, threads);
            let e = eval.expect("eval state implies eval set");
            let mut pred = er.clone();
            cfg.loss.transform(&mut pred);
            let evaluate = |m: Metric| {
                if let Some(eg) = &e.groups {
                    m.evaluate_ranking(e.y, &pred, eg)
                } else if tw > 1 {
                    // Multi-output regression: the metric pools every target.
                    let w: Option<Vec<f64>> = e
                        .sample_weight
                        .map(|w| w.iter().flat_map(|&v| std::iter::repeat_n(v, tw)).collect());
                    m.evaluate(e.y, &pred, 1, w.as_deref())
                } else {
                    m.evaluate(e.y, &pred, k, e.sample_weight)
                }
            };
            scores = metrics.iter().map(|&m| evaluate(m)).collect();
            let loss_score = match metrics.iter().position(|&m| m == loss_metric) {
                Some(i) => scores[i],
                None => evaluate(loss_metric),
            };
            log.eval_loss.push(loss_score);
            for (l, &s) in log.metrics.iter_mut().zip(&scores) {
                l.values.push(s);
            }
        }
        trees.push(tree);
        let mut stop = false;
        let mut tracked_best = None;
        if let Some(s) = stopper.as_mut() {
            stop = s.update(it, &scores);
            tracked_best = Some(s.best_iteration());
            if cfg.early_stopping_rounds.is_some() {
                best_iteration = tracked_best;
            }
        }
        if let Some(hook) = &cfg.stop_hook {
            let progress = Progress {
                iteration: it,
                train_loss: *log.train_loss.last().expect("pushed above"),
                eval_loss: log
                    .eval_loss
                    .last()
                    .copied()
                    .filter(|_| eval_state.is_some()),
                eval_metrics: &scores,
                best_iteration: tracked_best,
                log: &log,
            };
            if let Some(b) = call_stop_hook(hook, &progress, red)? {
                best_iteration = Some(b);
                break;
            }
        }
        if stop {
            break;
        }
    }
    if let Some(b) = best_iteration {
        trees.truncate(b + 1);
    }
    let history = log
        .metrics
        .first()
        .map(|m| m.values.clone())
        .unwrap_or_default();
    Ok(Trained {
        base_score,
        trees,
        history,
        log,
        best_iteration,
    })
}

/// Call a user's stop hook. Distributed, only the first worker calls it and
/// every worker gets its decision, so that all stop at the same iteration
/// even when the rule depends on time or state.
pub(crate) fn call_stop_hook(
    hook: &StopHook,
    progress: &Progress<'_>,
    red: &dyn Reducer,
) -> Result<Option<usize>> {
    if !red.is_distributed() {
        return hook.call(progress);
    }
    let first = red.rank() == 0;
    let local = first.then(|| hook.call(progress));
    // -1: continue, -2: the hook failed, b >= 0: stop at b; other workers add 0.
    let mut code = [match &local {
        None => 0.0,
        Some(Ok(None)) => -1.0,
        Some(Ok(Some(b))) => *b as f64,
        Some(Err(_)) => -2.0,
    }];
    red.sum(&mut code);
    if let Some(Err(e)) = local {
        return Err(e);
    }
    let c = code[0];
    if c == -1.0 {
        Ok(None)
    } else if c == -2.0 {
        Err(crate::error::BambooForestError::InvalidParameter(
            "the early_stopping function failed on the first worker".into(),
        ))
    } else {
        Ok(Some(c as usize))
    }
}

/// [`Metric::parts`] of `metric` on the training rows for raw scores `raw`
/// (`n x k`, targets `n x tw`), by chunks of rows summed in a fixed order.
#[allow(clippy::too_many_arguments)]
fn train_parts(
    loss: Loss,
    metric: Metric,
    y: &[f64],
    raw: &[f64],
    (k, tw): (usize, usize),
    w: Option<&[f64]>,
    groups: Option<&Groups>,
    threads: usize,
) -> [f64; 2] {
    if let Some(g) = groups {
        let mut pred = raw.to_vec();
        loss.transform(&mut pred);
        return metric.parts(y, &pred, k, w, Some(g)).unwrap_or([0.0; 2]);
    }
    const CHUNK: usize = 8192;
    let n = raw.len() / k.max(1);
    let threads = if n >= 4 * CHUNK { threads } else { 1 };
    let parts = parallel::map_indexed(n.div_ceil(CHUNK), threads, |c| {
        let (st, en) = (c * CHUNK, ((c + 1) * CHUNK).min(n));
        let mut pred = raw[st * k..en * k].to_vec();
        loss.transform(&mut pred);
        let (ys, ws) = (&y[st * tw..en * tw], w.map(|w| &w[st..en]));
        let p = if tw > 1 {
            // Multi-output regression: the metric pools every target.
            let rep: Option<Vec<f64>> =
                ws.map(|w| w.iter().flat_map(|&v| std::iter::repeat_n(v, tw)).collect());
            metric.parts(ys, &pred, 1, rep.as_deref(), None)
        } else {
            metric.parts(ys, &pred, k, ws, None)
        };
        p.unwrap_or([0.0; 2])
    });
    parts
        .iter()
        .fold([0.0; 2], |a, p| [a[0] + p[0], a[1] + p[1]])
}

impl Booster {
    /// Fit on a worker's shard of binned rows (see [`crate::distributed`]):
    /// statistics are reduced across the workers of `comm`, so every worker
    /// returns the same model. `eval` is the same held-out data on every worker
    /// (every worker scores it, so they all stop at the same iteration).
    pub(crate) fn fit_shard(
        shard: ShardData<'_>,
        eval: Option<EvalSet<'_, '_>>,
        binner: &Binner,
        cfg: &BoostConfig,
        comm: &dyn Communicator,
        failure: &Failure,
    ) -> Result<Self> {
        validate_config(cfg)?;
        ensure_param!(
            cfg.boosting_type == BoostingType::Plain,
            "boosting_type='ordered' is not available in distributed fits"
        );
        ensure_param!(
            !matches!(cfg.tree.leaf_estimation, LeafEstimation::Honest(_)),
            "honest leaves are not available in distributed fits"
        );
        ensure_param!(
            cfg.tree.oblique.is_none(),
            "oblique splits are not available in distributed fits"
        );
        let ShardData {
            bins,
            feature_bins,
            specs,
            y,
            sample_weight,
            group,
            keys,
            total,
            forced,
        } = shard;
        let n = bins.n_rows;
        let tw = cfg.loss.target_width();
        ensure_data!(
            y.len() == n * tw,
            "target length {} != {} rows x {} outputs",
            y.len(),
            n,
            tw
        );
        cfg.loss.validate(y)?;
        let k = cfg.loss.n_outputs();
        let tree_cfg = cfg.tree.clone();
        tree_cfg.check_monotone(bins.n_features(), &bins.is_categorical, k)?;
        tree_cfg.check_interactions(bins.n_features())?;
        let eval_binned = match &eval {
            Some(e) => {
                e.data.check_schema(specs)?;
                crate::data::check_sample_weight(
                    e.sample_weight,
                    e.data.n_rows(),
                    "eval sample_weight",
                )?;
                Some(EvalBinned::new(cfg, binner, e.data, e)?)
            }
            None => None,
        };
        // Rows of a group are ordered by their numbers, which do not depend on
        // where the rows live.
        let groups = match group {
            Some(ids) if cfg.loss.is_ranking() => {
                let numbers: Vec<u64> = keys.iter().collect();
                Some(Groups::new(ids, Some(&numbers), sample_weight)?)
            }
            Some(_) => {
                return Err(crate::error::BambooForestError::InvalidData(
                    "groups are only used by ranking losses".into(),
                ));
            }
            None => None,
        };
        let red = Lane {
            forced,
            ..Lane::new(comm, 0, failure)
        };
        let Trained {
            base_score,
            trees,
            history,
            log,
            best_iteration,
        } = train(
            cfg,
            tree_cfg,
            bins,
            feature_bins,
            y,
            sample_weight,
            eval_binned.as_ref(),
            groups.as_ref(),
            RowIds::Shard { keys, total },
            &red,
        )?;
        failure.check()?;
        let feature_importances = super::gain_importances(&trees, bins.n_features());
        Ok(Self {
            loss: cfg.loss,
            specs: specs.to_vec(),
            base_score,
            trees,
            best_iteration,
            eval_history: history,
            log,
            feature_importances,
            cat_encoding: TargetEncoding::default(),
        })
    }

    /// Fit the model.
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        eval: Option<EvalSet<'_, '_>>,
        cfg: &BoostConfig,
    ) -> Result<Self> {
        Self::fit_grouped(ds, y, None, sample_weight, eval, cfg)
    }

    /// Fit the model; `group` holds the query group of every row, which
    /// ranking losses need (rows of a group in any order, weights per group).
    pub fn fit_grouped(
        ds: &Dataset<'_>,
        y: &[f64],
        group: Option<&[u64]>,
        sample_weight: Option<&[f64]>,
        eval: Option<EvalSet<'_, '_>>,
        cfg: &BoostConfig,
    ) -> Result<Self> {
        if !cfg.auto_iterations {
            return Self::fit_fixed(ds, y, group, sample_weight, eval, cfg);
        }
        validate_config(cfg)?;
        let n = ds.n_rows();
        let tw = cfg.loss.target_width();
        // Weights are checked on every row, so that a problem is not reported
        // as one of the held-out rows.
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let positive =
            |rows: &[usize]| sample_weight.is_none_or(|w| rows.iter().any(|&i| w[i] > 0.0));
        let split = match (&eval, group) {
            (None, Some(ids)) if ids.len() != n => None, // reported by the fit
            (None, _) if y.len() == n * tw => holdout_rows(y, group, cfg.loss, n, cfg.seed)
                .filter(|(train, val)| positive(train) && positive(val)),
            _ => None,
        };
        let Some((train, val)) = split else {
            let fixed = cfg.without_holdout(eval.is_some());
            return Self::fit_fixed(ds, y, group, sample_weight, eval, &fixed);
        };
        // Choose the number of trees on the held-out rows ...
        let search = cfg.without_holdout(true);
        let (train_x, val_x) = (ds.take_rows(&train), ds.take_rows(&val));
        let (train_ds, val_ds) = (train_x.dataset(), val_x.dataset());
        let (y_train, y_val) = (take_rows(y, &train, tw), take_rows(y, &val, tw));
        let (w_train, w_val) = match sample_weight {
            Some(w) => (Some(take_rows(w, &train, 1)), Some(take_rows(w, &val, 1))),
            None => (None, None),
        };
        let (g_train, g_val) = match group {
            Some(g) => (Some(take_rows(g, &train, 1)), Some(take_rows(g, &val, 1))),
            None => (None, None),
        };
        let held_out = Self::fit_fixed(
            &train_ds,
            &y_train,
            g_train.as_deref(),
            w_train.as_deref(),
            Some(EvalSet {
                data: &val_ds,
                y: &y_val,
                sample_weight: w_val.as_deref(),
                group: g_val.as_deref(),
            }),
            &search,
        )?;
        drop((train_x, val_x));
        // ... then grow a little more of them on every row.
        let best = held_out.best_iteration.unwrap_or(held_out.trees.len() - 1) + 1;
        let mut refit = cfg.clone();
        refit.auto_iterations = false;
        refit.early_stopping_rounds = None;
        refit.stop_hook = None;
        refit.n_iter = ((best as f64 * AUTO_REFIT_FACTOR).ceil() as usize).clamp(1, cfg.n_iter);
        Self::fit_fixed(ds, y, group, sample_weight, None, &refit)
    }

    /// [`Self::fit_grouped`] with a fixed number of trees (`auto_iterations`
    /// is ignored).
    fn fit_fixed(
        ds: &Dataset<'_>,
        y: &[f64],
        group: Option<&[u64]>,
        sample_weight: Option<&[f64]>,
        eval: Option<EvalSet<'_, '_>>,
        cfg: &BoostConfig,
    ) -> Result<Self> {
        validate_config(cfg)?;
        let n = ds.n_rows();
        ensure_data!(n > 0, "empty dataset");
        let groups = match group {
            Some(ids) if cfg.loss.is_ranking() => {
                ensure_data!(
                    ids.len() == n,
                    "group has {} values for {n} rows",
                    ids.len()
                );
                Some(Groups::new(ids, None, sample_weight)?)
            }
            Some(_) => {
                return Err(crate::error::BambooForestError::InvalidData(
                    "groups are only used by ranking losses".into(),
                ));
            }
            None if cfg.loss.is_ranking() => return Err(missing_groups()),
            None => None,
        };
        // Multi-output regression targets are row-major `n x target_width`.
        let tw = cfg.loss.target_width();
        ensure_data!(
            y.len() == n * tw,
            "target length {} != {} rows x {} outputs",
            y.len(),
            n,
            tw
        );
        cfg.loss.validate(y)?;
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let k = cfg.loss.n_outputs();
        ensure_param!(cfg.cat_prior_weight > 0.0, "cat_prior_weight must be > 0");
        ensure_param!(
            cfg.cat_priors.iter().all(|p| p.is_finite()),
            "cat_priors must be finite"
        );
        ensure_param!(
            !matches!(cfg.cat_combinations, CatCombinations::UpTo(m) if !(1..=4).contains(&m)),
            "cat_combinations must be between 1 and 4, or auto"
        );
        if let Some(e) = &eval {
            e.data.check_schema(&ds.specs())?;
            crate::data::check_sample_weight(
                e.sample_weight,
                e.data.n_rows(),
                "eval sample_weight",
            )?;
        }
        let is_categorical: Vec<bool> = (0..ds.n_features())
            .map(|j| matches!(ds.column(j), ColumnData::Categorical(_)))
            .collect();
        cfg.tree
            .check_monotone(ds.n_features(), &is_categorical, k)?;
        cfg.tree.check_interactions(ds.n_features())?;

        // Replace high-cardinality categorical features by target statistics.
        let (encoding, train_cols) = TargetEncoding::fit(
            ds,
            y,
            cfg.loss,
            cfg.cat_encoding,
            &StatsConfig {
                prior_weight: cfg.cat_prior_weight,
                priors: cfg.cat_priors.clone(),
                counter: cfg.cat_counter,
            },
            cfg.cat_combinations,
            &|f| cfg.tree.may_interact(f),
            cfg.seed ^ 0x9E37_79B9_7F4A_7C15,
        )?;
        let input_ds = ds;
        let encoded_ds;
        let ds: &Dataset<'_> = if encoding.is_empty() {
            input_ds
        } else {
            encoded_ds = encoding.dataset(input_ds, &train_cols)?;
            &encoded_ds
        };
        // Constraints follow their features into the encoded column order.
        let mut tree_cfg = cfg.tree.clone();
        if !encoding.is_empty() {
            let sources = encoding.column_sources(input_ds.n_features());
            if !tree_cfg.monotone.is_empty() {
                // Combinations are categorical, hence unconstrained.
                tree_cfg.monotone = sources
                    .iter()
                    .map(|s| {
                        if s.len() == 1 {
                            cfg.tree.monotone[s[0]]
                        } else {
                            0
                        }
                    })
                    .collect();
            }
            tree_cfg.interactions = cfg.tree.interactions_on(&sources);
        }
        let eval_cols = eval.as_ref().map(|e| encoding.transform(e.data));
        let encoded_eval = match (&eval, &eval_cols) {
            (Some(e), Some(c)) if !encoding.is_empty() => Some(encoding.dataset(e.data, c)?),
            _ => None,
        };
        let eval_data: Option<&Dataset<'_>> = encoded_eval
            .as_ref()
            .or_else(|| eval.as_ref().map(|e| e.data));

        let mut binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        if !encoding.is_empty() && !binning.feature_max_bins.is_empty() {
            ensure_param!(
                binning.feature_max_bins.len() == input_ds.n_features(),
                "feature_max_bins has {} values, expected one per feature ({})",
                binning.feature_max_bins.len(),
                input_ds.n_features()
            );
            let sources = encoding.column_sources(input_ds.n_features());
            binning.feature_max_bins = sources
                .iter()
                .map(|s| {
                    if s.len() == 1 {
                        cfg.binning.feature_max_bins[s[0]]
                    } else {
                        0
                    }
                })
                .collect();
        }
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let mut bins = binner.transform(ds, cfg.n_jobs)?;
        if cfg.tree.needs_raw() {
            bins.keep_raw(ds);
        }
        let eval_binned = match (&eval, eval_data) {
            (Some(e), Some(edata)) => Some(EvalBinned::new(cfg, &binner, edata, e)?),
            _ => None,
        };
        let Trained {
            base_score,
            trees,
            history,
            log,
            best_iteration,
        } = train(
            cfg,
            tree_cfg,
            &bins,
            &binner.features,
            y,
            sample_weight,
            eval_binned.as_ref(),
            groups.as_ref(),
            RowIds::Local,
            &Local,
        )?;
        // Importances of encoded columns go back to their categorical feature.
        let encoded_importances = super::gain_importances(&trees, ds.n_features());
        let mut feature_importances = vec![0.0; input_ds.n_features()];
        // A combination's importance is shared equally by its features.
        let sources = encoding.column_sources(input_ds.n_features());
        for (imp, src) in encoded_importances.iter().zip(&sources) {
            for &f in src {
                feature_importances[f] += imp / src.len() as f64;
            }
        }
        Ok(Self {
            loss: cfg.loss,
            specs: input_ds.specs(),
            base_score,
            trees,
            best_iteration,
            eval_history: history,
            log,
            feature_importances,
            cat_encoding: encoding,
        })
    }

    /// Number of raw outputs per row.
    pub fn n_outputs(&self) -> usize {
        self.base_score.len()
    }

    /// Leaf index of every row in every tree, row-major `n x n_trees`.
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        if self.cat_encoding.is_empty() {
            return Ok(super::leaf_indices(&self.trees, ds, n_jobs));
        }
        let cols = self.cat_encoding.transform(ds);
        let encoded = self.cat_encoding.dataset(ds, &cols)?;
        Ok(super::leaf_indices(&self.trees, &encoded, n_jobs))
    }

    /// Raw scores (`n x k`) using the first `n_iter` trees (all when `None`).
    pub fn predict_raw(
        &self,
        ds: &Dataset<'_>,
        n_iter: Option<usize>,
        n_jobs: i32,
    ) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let m = n_iter.unwrap_or(self.trees.len()).min(self.trees.len());
        let cols;
        let encoded;
        let ds: &Dataset<'_> = if self.cat_encoding.is_empty() {
            ds
        } else {
            cols = self.cat_encoding.transform(ds);
            encoded = self.cat_encoding.dataset(ds, &cols)?;
            &encoded
        };
        Ok(super::sum_trees(
            &self.trees[..m],
            ds,
            self.n_outputs(),
            &self.base_score,
            n_jobs,
        ))
    }

    /// SHAP values of the raw score ([`Self::predict_raw`]),
    /// `n x (n_features + 1) x n_outputs` (last column: expected raw score).
    /// Target-statistics columns credit their source categorical feature.
    pub fn shap_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        self.shap(ds, n_jobs, false)
    }

    /// SHAP interaction values, `n x (n_features + 1) x (n_features + 1) x k`
    /// (see `models::shap_interactions`).
    pub fn shap_interaction_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        self.shap(ds, n_jobs, true)
    }

    /// Interventional SHAP values of the raw score against `background` (see
    /// `models::shap_interventional`), laid out like [`Self::shap_values`].
    /// Target-encoded categorical features credit their source column.
    pub fn shap_values_interventional(
        &self,
        ds: &Dataset<'_>,
        background: &Dataset<'_>,
        n_jobs: i32,
    ) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        background.check_schema(&self.specs)?;
        super::check_axis_aligned(&self.trees)?;
        let run = |x: &Dataset<'_>, z: &Dataset<'_>, map: Option<&[usize]>| {
            super::shap_interventional(
                &self.trees,
                x,
                z,
                self.n_outputs(),
                &self.base_score,
                1.0,
                self.specs.len(),
                map,
                n_jobs,
            )
        };
        if self.cat_encoding.is_empty() {
            return Ok(run(ds, background, None));
        }
        let (cx, cz) = (
            self.cat_encoding.transform(ds),
            self.cat_encoding.transform(background),
        );
        let x = self.cat_encoding.dataset(ds, &cx)?;
        let z = self.cat_encoding.dataset(background, &cz)?;
        let (map, n_ext) = self.cat_encoding.explain_map(self.specs.len());
        let out = super::shap_interventional(
            &self.trees,
            &x,
            &z,
            self.n_outputs(),
            &self.base_score,
            1.0,
            n_ext,
            Some(&map),
            n_jobs,
        );
        Ok(self.fold_explanations(out, n_ext, false))
    }

    /// Share the explanation columns of combinations (beyond the input features)
    /// equally among their features; `interactions` folds both axes of the
    /// interaction matrices. Linear, so every row still sums to the raw output.
    fn fold_explanations(&self, out: Vec<f64>, n_ext: usize, interactions: bool) -> Vec<f64> {
        let n_f = self.specs.len();
        if n_ext == n_f {
            return out;
        }
        let k = self.n_outputs();
        // Explanation column -> (output column, share); the bias column stays last.
        let mut fold = self.cat_encoding.fold_columns(n_f);
        fold.push(vec![(n_f, 1.0)]);
        let (me, mf) = (n_ext + 1, n_f + 1);
        if !interactions {
            let rows = out.len() / (me * k);
            let mut res = vec![0.0; rows * mf * k];
            for r in 0..rows {
                for (i, to) in fold.iter().enumerate() {
                    for &(f, w) in to {
                        for o in 0..k {
                            res[(r * mf + f) * k + o] += w * out[(r * me + i) * k + o];
                        }
                    }
                }
            }
            return res;
        }
        let rows = out.len() / (me * me * k);
        let mut res = vec![0.0; rows * mf * mf * k];
        for r in 0..rows {
            for (i, ti) in fold.iter().enumerate() {
                for (j, tj) in fold.iter().enumerate() {
                    for &(a, wa) in ti {
                        for &(b, wb) in tj {
                            for o in 0..k {
                                res[((r * mf + a) * mf + b) * k + o] +=
                                    wa * wb * out[((r * me + i) * me + j) * k + o];
                            }
                        }
                    }
                }
            }
        }
        res
    }

    fn shap(&self, ds: &Dataset<'_>, n_jobs: i32, interactions: bool) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        super::check_axis_aligned(&self.trees)?;
        let cols;
        let encoded;
        let map;
        let mut n_ext = self.specs.len();
        let (data, feature_map): (&Dataset<'_>, Option<&[usize]>) = if self.cat_encoding.is_empty()
        {
            (ds, None)
        } else {
            cols = self.cat_encoding.transform(ds);
            encoded = self.cat_encoding.dataset(ds, &cols)?;
            (map, n_ext) = self.cat_encoding.explain_map(self.specs.len());
            (&encoded, Some(&map))
        };
        let out = super::shap_fn(interactions)(
            &self.trees,
            data,
            self.n_outputs(),
            &self.base_score,
            1.0,
            n_ext,
            feature_map,
            n_jobs,
        );
        Ok(self.fold_explanations(out, n_ext, interactions))
    }

    /// Predictions on the response scale (means / probabilities), `n x k`.
    pub fn predict(
        &self,
        ds: &Dataset<'_>,
        n_iter: Option<usize>,
        n_jobs: i32,
    ) -> Result<Vec<f64>> {
        let mut raw = self.predict_raw(ds, n_iter, n_jobs)?;
        self.loss.transform(&mut raw);
        Ok(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objective::rank::RankLoss;

    #[test]
    fn holdout_rows_stratify_classes_and_keep_query_groups_whole() {
        // 900 rows of class 0, 100 of class 1, one of class 2.
        let y: Vec<f64> = (0..1001)
            .map(|i| match i {
                1000 => 2.0,
                i if i % 10 == 0 => 1.0,
                _ => 0.0,
            })
            .collect();
        let (train, val) =
            holdout_rows(&y, None, Loss::MultiLogLoss { n_classes: 3 }, 1001, 3).unwrap();
        assert_eq!(train.len() + val.len(), 1001);
        let count = |rows: &[usize], c: f64| rows.iter().filter(|&&i| y[i] == c).count();
        assert_eq!(
            (count(&val, 0.0), count(&val, 1.0), count(&val, 2.0)),
            (90, 10, 0)
        );
        assert!(val.windows(2).all(|w| w[0] < w[1]));
        // The same seed holds out the same rows.
        assert_eq!(
            holdout_rows(&y, None, Loss::MultiLogLoss { n_classes: 3 }, 1001, 3)
                .unwrap()
                .1,
            val
        );
        // Ranking: whole groups of 7 rows.
        let ids: Vec<u64> = (0..700).map(|i| (i / 7) as u64).collect();
        let r = Loss::Rank(RankLoss::parse("yetirank").unwrap());
        let (_, val) = holdout_rows(&vec![0.0; 700], Some(&ids), r, 700, 1).unwrap();
        assert_eq!(val.len(), 70);
        assert!(
            val.chunks(7)
                .all(|g| g.iter().all(|&i| ids[i] == ids[g[0]]))
        );
        // Too few rows: none held out.
        assert!(holdout_rows(&y[..100], None, Loss::BinaryLogLoss, 100, 0).is_none());
    }

    #[test]
    fn auto_iterations_stop_on_held_out_rows_then_refit() {
        let mut rng = Rng::new(4);
        let n = 1500;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let row: Vec<f64> = (0..4).map(|_| rng.next_f64()).collect();
            // Mostly noise: few trees are worth growing.
            y.push(row[0] + 2.0 * rng.normal());
            x.extend(row);
        }
        let ds = Dataset::from_row_major_f64(&x, n, 4).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.auto_iterations = true;
        cfg.n_iter = AUTO_MAX_ITER;
        cfg.early_stopping_rounds = Some(30);
        let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        // The refit has no eval set; its size is 1.1 times the best size of a
        // fit on the 90% kept rows, stopped on the other 10%.
        assert_eq!(m.best_iteration, None);
        let (train, val) = holdout_rows(&y, None, cfg.loss, n, cfg.seed).unwrap();
        let (tx, vx) = (ds.take_rows(&train), ds.take_rows(&val));
        let mut search = cfg.clone();
        search.auto_iterations = false;
        let held_out = Booster::fit(
            &tx.dataset(),
            &take_rows(&y, &train, 1),
            None,
            Some(EvalSet {
                data: &vx.dataset(),
                y: &take_rows(&y, &val, 1),
                sample_weight: None,
                group: None,
            }),
            &search,
        )
        .unwrap();
        let best = held_out.best_iteration.unwrap() + 1;
        assert!(best < 300, "{best}");
        assert_eq!(
            m.trees.len(),
            (best as f64 * AUTO_REFIT_FACTOR).ceil() as usize
        );
        // Deterministic and independent of the number of threads.
        cfg.n_jobs = 1;
        assert_eq!(Booster::fit(&ds, &y, None, None, &cfg).unwrap(), m);
        // With an eval set: early stopping on it, no refit.
        let ev = EvalSet {
            data: &ds,
            y: &y,
            sample_weight: None,
            group: None,
        };
        let e = Booster::fit(&ds, &y, None, Some(ev), &cfg).unwrap();
        assert_eq!(e.trees.len(), e.best_iteration.unwrap() + 1);
        // Too few rows: a fixed number of trees.
        let small = Dataset::from_row_major_f64(&x[..4 * 150], 150, 4).unwrap();
        let s = Booster::fit(&small, &y[..150], None, None, &cfg).unwrap();
        assert_eq!(s.trees.len(), AUTO_FALLBACK_ITER);
        // So do held-out rows of zero weight; bad weights name every row.
        let mut w = vec![1.0; n];
        for &i in &val {
            w[i] = 0.0;
        }
        let z = Booster::fit(&ds, &y, Some(&w), None, &cfg).unwrap();
        assert_eq!(z.trees.len(), AUTO_FALLBACK_ITER);
        w[val[0]] = -1.0;
        let err = Booster::fit(&ds, &y, Some(&w), None, &cfg).unwrap_err();
        assert!(
            err.to_string().starts_with("invalid data: sample_weight"),
            "{err}"
        );
    }

    #[test]
    fn random_strength_is_deterministic_and_changes_splits() {
        let mut rng = Rng::new(8);
        let n = 2000;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let row: Vec<f64> = (0..6).map(|_| rng.next_f64()).collect();
            y.push(row[0] + 0.5 * row[1] + 0.3 * rng.normal());
            x.extend(row);
        }
        let ds = Dataset::from_row_major_f64(&x, n, 6).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.n_iter = 40;
        let plain = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        cfg.random_strength = 16.0;
        cfg.n_jobs = 1;
        let one = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        cfg.n_jobs = 4;
        let four = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        assert_eq!(one, four);
        assert_ne!(one.trees, plain.trees);
    }

    #[test]
    fn multi_output_regression_shares_trees_across_targets() {
        // Two targets driven by the same features: one model with k = 2 outputs
        // fits both, and matches separate single-output models closely.
        let mut rng = Rng::new(5);
        let n = 3000;
        let (mut x, mut y, mut y0, mut y1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let (a, b) = (rng.next_f64(), rng.next_f64());
            x.extend([a, b]);
            let (t0, t1) = (3.0 * a + b, (6.0 * a).sin() - 2.0 * b);
            y.extend([t0, t1]);
            y0.push(t0);
            y1.push(t1);
        }
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::MultiSquaredError { n_outputs: 2 });
        cfg.n_iter = 300;
        let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        assert_eq!(m.n_outputs(), 2);
        let pred = m.predict(&ds, None, 1).unwrap();
        let rmse = |j: usize, t: &[f64]| {
            ((0..n)
                .map(|i| (pred[2 * i + j] - t[i]).powi(2))
                .sum::<f64>()
                / n as f64)
                .sqrt()
        };
        assert!(
            rmse(0, &y0) < 0.05 && rmse(1, &y1) < 0.08,
            "{} {}",
            rmse(0, &y0),
            rmse(1, &y1)
        );
        // Bad shapes and losses are rejected.
        assert!(Booster::fit(&ds, &y0, None, None, &cfg).is_err());
        assert!(Loss::parse("poisson", 2, 2, None).is_err());
        let mut auc = cfg.clone();
        auc.eval_metrics = vec![Metric::Auc];
        let ev = EvalSet {
            data: &ds,
            y: &y,
            sample_weight: None,
            group: None,
        };
        assert!(Booster::fit(&ds, &y, None, Some(ev), &auc).is_err());
    }

    #[test]
    fn mvs_probabilities_meet_the_budget_and_favour_large_gradients() {
        let mut rng = Rng::new(4);
        let n = 50_000;
        let grad: Vec<f64> = (0..n).map(|_| rng.normal().powi(3)).collect();
        let hess = vec![1.0; n];
        for sub in [0.1, 0.5, 0.8] {
            let p = mvs_probabilities(&grad, &hess, 1, sub);
            assert!(p.iter().all(|&v| v > 0.0 && v <= 1.0));
            let mean = p.iter().sum::<f64>() / n as f64;
            assert!((mean - sub).abs() < 0.02 * sub.max(0.1), "{sub}: {mean}");
            let (lo, hi) = (
                grad[0].abs().min(grad[1].abs()),
                grad[0].abs().max(grad[1].abs()),
            );
            let (plo, phi) = if grad[0].abs() < grad[1].abs() {
                (p[0], p[1])
            } else {
                (p[1], p[0])
            };
            assert!(lo == hi || plo <= phi);
        }
        // Constant gradients: uniform probabilities.
        let p = mvs_probabilities(&[1.0; 100], &[1.0; 100], 1, 0.3);
        assert!(p.iter().all(|&v| (v - 0.3).abs() < 1e-12), "{p:?}");
    }

    fn friedman(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let v: Vec<f64> = (0..5).map(|_| rng.next_f64()).collect();
            let t = 10.0 * (std::f64::consts::PI * v[0] * v[1]).sin()
                + 20.0 * (v[2] - 0.5).powi(2)
                + 10.0 * v[3]
                + 5.0 * v[4];
            x.extend(v);
            y.push(t + 0.1 * rng.normal());
        }
        (x, y)
    }

    #[test]
    fn regression_policies_fit_friedman() {
        let (x, y) = friedman(2000, 0);
        let (xt, yt) = friedman(500, 1);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 5).unwrap();
        let dt = Dataset::from_row_major_f64(&xt, yt.len(), 5).unwrap();
        for growth in [
            GrowthPolicy::Oblivious,
            GrowthPolicy::DepthWise,
            GrowthPolicy::LeafWise,
        ] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 300;
            cfg.tree.growth = growth;
            cfg.tree.max_leaves = Some(31);
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            let p = m.predict(&dt, None, 1).unwrap();
            let r2 = Metric::R2.evaluate(&yt, &p, 1, None);
            assert!(r2 > 0.9, "{growth:?}: r2 {r2}");
        }
    }

    #[test]
    fn early_stopping_truncates() {
        let (x, y) = friedman(500, 0);
        let (xt, yt) = friedman(200, 1);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 5).unwrap();
        let dt = Dataset::from_row_major_f64(&xt, yt.len(), 5).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.n_iter = 2000;
        cfg.learning_rate = 0.3;
        cfg.early_stopping_rounds = Some(20);
        let eval = EvalSet {
            data: &dt,
            y: &yt,
            sample_weight: None,
            group: None,
        };
        let m = Booster::fit(&ds, &y, None, Some(eval), &cfg).unwrap();
        assert!(m.trees.len() < 2000);
        assert_eq!(m.trees.len(), m.best_iteration.unwrap() + 1);
    }

    #[test]
    fn multiclass() {
        let mut rng = Rng::new(5);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..1500 {
            let (a, b) = (rng.next_f64(), rng.next_f64());
            x.extend([a, b]);
            y.push(if a < 0.33 {
                0.0
            } else if b < 0.5 {
                1.0
            } else {
                2.0
            });
        }
        let ds = Dataset::from_row_major_f64(&x, y.len(), 2).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::MultiLogLoss { n_classes: 3 });
        cfg.n_iter = 100;
        let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        let p = m.predict(&ds, None, 1).unwrap();
        assert!(Metric::Accuracy.evaluate(&y, &p, 3, None) > 0.97);
    }

    /// Predictions along a grid of feature `f`, other features fixed at row `r`.
    fn profile(m: &Booster, x: &[f64], p: usize, r: usize, f: usize) -> Vec<f64> {
        let grid: Vec<f64> = (0..=60).map(|i| -3.0 + 0.1 * i as f64).collect();
        let mut rows = Vec::new();
        for &v in &grid {
            let mut row = x[r * p..(r + 1) * p].to_vec();
            row[f] = v;
            rows.extend(row);
        }
        let ds = Dataset::from_row_major_f64(&rows, grid.len(), p).unwrap();
        m.predict_raw(&ds, None, 1).unwrap()
    }

    #[test]
    fn monotone_constraints_hold_for_every_growth_policy() {
        let mut rng = Rng::new(9);
        let (n, p) = (2000, 3);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let v: Vec<f64> = (0..p).map(|_| rng.normal()).collect();
            // Increasing in x0 on average but locally wiggly; decreasing in x1.
            y.push(v[0] + 0.8 * (3.0 * v[0]).sin() - v[1] + 0.5 * v[2] + 0.5 * rng.normal());
            x.extend(v);
        }
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        for (growth, honest) in [
            (GrowthPolicy::DepthWise, false),
            (GrowthPolicy::LeafWise, false),
            (GrowthPolicy::Oblivious, false),
            (GrowthPolicy::DepthWise, true),
        ] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 100;
            cfg.learning_rate = 0.2;
            cfg.tree.growth = growth;
            cfg.tree.max_leaves = Some(31);
            if honest {
                cfg.tree.leaf_estimation = crate::tree::LeafEstimation::Honest(0.5);
            }
            cfg.tree.monotone = vec![1, -1, 0];
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            for r in 0..20 {
                let up = profile(&m, &x, p, r, 0);
                assert!(
                    up.windows(2).all(|w| w[1] >= w[0] - 1e-12),
                    "{growth:?} x0 {up:?}"
                );
                let down = profile(&m, &x, p, r, 1);
                assert!(
                    down.windows(2).all(|w| w[1] <= w[0] + 1e-12),
                    "{growth:?} x1"
                );
            }
            // Without the constraint the wiggle is learned (the profile is not monotone).
            cfg.tree.monotone.clear();
            let free = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            let up = profile(&free, &x, p, 0, 0);
            assert!(up.windows(2).any(|w| w[1] < w[0] - 1e-6), "{growth:?}");
        }
    }

    /// Feature sets of every root-to-leaf path of a tree.
    fn path_features(t: &TreeModel) -> Vec<Vec<u32>> {
        match t {
            TreeModel::Oblivious(o) => vec![o.splits.iter().map(|s| s.feature).collect()],
            TreeModel::Standard(tree) => {
                let mut out = Vec::new();
                let mut stack = vec![(0usize, Vec::new())];
                while let Some((i, path)) = stack.pop() {
                    let node = &tree.nodes[i];
                    match &node.split {
                        None => out.push(path),
                        Some(s) => {
                            let mut p2 = path.clone();
                            p2.push(s.feature);
                            stack.push((node.left as usize, p2.clone()));
                            stack.push((node.right as usize, p2));
                        }
                    }
                }
                out
            }
        }
    }

    #[test]
    fn interaction_constraints_hold_for_every_growth_policy() {
        let mut rng = Rng::new(4);
        let (n, p) = (2000, 4);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let v: Vec<f64> = (0..p).map(|_| rng.normal()).collect();
            y.push(v[0] * v[1] + v[2] * v[0] + v[3] + 0.1 * rng.normal());
            x.extend(v);
        }
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        let groups: [&[u32]; 2] = [&[0, 1], &[2, 3]];
        for growth in [
            GrowthPolicy::DepthWise,
            GrowthPolicy::LeafWise,
            GrowthPolicy::Oblivious,
        ] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 30;
            cfg.tree.growth = growth;
            cfg.tree.max_leaves = Some(31);
            cfg.tree.max_features = crate::tree::MaxFeatures::Fraction(0.75);
            cfg.tree.interactions = vec![vec![0, 1], vec![2, 3]];
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            let mut used = [false; 4];
            for t in &m.trees {
                for path in path_features(t) {
                    path.iter().for_each(|&f| used[f as usize] = true);
                    assert!(
                        groups.iter().any(|g| path.iter().all(|f| g.contains(f))),
                        "{growth:?}: path {path:?} crosses groups"
                    );
                }
            }
            assert!(used.iter().all(|&u| u), "{growth:?}: {used:?}");
        }
        // A feature in no group is used alone; out-of-range indices are rejected.
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.n_iter = 10;
        cfg.tree.interactions = vec![vec![0, 1]];
        let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        for t in &m.trees {
            for path in path_features(t) {
                assert!(path.iter().all(|&f| f < 2) || path.iter().all(|&f| f == path[0]));
            }
        }
        cfg.tree.interactions = vec![vec![0, 7]];
        assert!(Booster::fit(&ds, &y, None, None, &cfg).is_err());
    }

    /// Groups of 20 rows whose relevance (0 to 4) grows with `x0 + x1 / 2`.
    fn ltr_data(groups: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<u64>) {
        let mut rng = Rng::new(seed);
        let (mut x, mut y, mut g) = (Vec::new(), Vec::new(), Vec::new());
        for q in 0..groups {
            let shift = rng.normal();
            for _ in 0..20 {
                let v: Vec<f64> = (0..5).map(|_| rng.normal()).collect();
                let s = v[0] + 0.5 * v[1] * v[2] + 0.3 * rng.normal();
                y.push((s + 1.5).clamp(0.0, 4.0).floor());
                // A per-group offset no model should rely on.
                x.extend(
                    v.iter()
                        .enumerate()
                        .map(|(j, a)| if j == 4 { a + shift } else { *a }),
                );
                g.push(1000 + q as u64);
            }
        }
        (x, y, g)
    }

    #[test]
    fn rankers_order_rows_within_groups() {
        let (x, y, g) = ltr_data(300, 3);
        let (xt, yt, gt) = ltr_data(100, 4);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 5).unwrap();
        let dt = Dataset::from_row_major_f64(&xt, yt.len(), 5).unwrap();
        let groups_t = Groups::new(&gt, None, None).unwrap();
        let ndcg10 = Metric::Ndcg {
            top: Some(10),
            exp_gain: true,
        };
        let random = ndcg10.evaluate_ranking(&yt, &vec![0.0; yt.len()], &groups_t);
        let oracle: Vec<f64> = (0..yt.len())
            .map(|i| xt[5 * i] + 0.5 * xt[5 * i + 1] * xt[5 * i + 2])
            .collect();
        let best = ndcg10.evaluate_ranking(&yt, &oracle, &groups_t);
        type Tweak = fn(&mut RankLoss);
        let variants: Vec<(&str, Tweak)> = vec![
            ("yetirank", |_| {}),
            ("yetirank", |r| {
                r.metric = crate::objective::rank::PairMetric::Ndcg
            }),
            ("yetirank", |r| {
                r.metric = crate::objective::rank::PairMetric::Map
            }),
            ("lambdarank", |_| {}),
            ("lambdarank", |r| r.top_k = Some(5)),
            ("lambdarank", |r| r.pairs_per_sample = Some(2)),
            ("rank:map", |_| {}),
            ("pairwise", |_| {}),
            ("xendcg", |_| {}),
            ("query_rmse", |_| {}),
            ("query_softmax", |_| {}),
        ];
        for (name, tweak) in &variants {
            let mut r = RankLoss::parse(name).unwrap();
            tweak(&mut r);
            let mut cfg = BoostConfig::default_for(Loss::Rank(r));
            cfg.n_iter = 150;
            let ev = EvalSet {
                data: &dt,
                y: &yt,
                sample_weight: None,
                group: Some(&gt),
            };
            let m = Booster::fit_grouped(&ds, &y, Some(&g), None, Some(ev), &cfg).unwrap();
            let p = m.predict(&dt, None, 1).unwrap();
            let v = ndcg10.evaluate_ranking(&yt, &p, &groups_t);
            assert!(
                v > random + 0.75 * (best - random),
                "{name} {r:?}: ndcg@10 {v:.4} (random {random:.4}, oracle {best:.4})"
            );
            assert_eq!(m.eval_history.len(), 150);
            if *name == "yetirank" {
                cfg.n_jobs = 1;
                let one = Booster::fit_grouped(&ds, &y, Some(&g), None, None, &cfg).unwrap();
                cfg.n_jobs = 4;
                let four = Booster::fit_grouped(&ds, &y, Some(&g), None, None, &cfg).unwrap();
                assert_eq!(one, four);
            }
        }
        let cfg = BoostConfig::default_for(Loss::Rank(RankLoss::parse("lambdarank").unwrap()));
        assert!(Booster::fit(&ds, &y, None, None, &cfg).is_err());
        // Ranking metrics need a ranking loss, and the other way round.
        let mut reg = BoostConfig::default_for(Loss::SquaredError);
        reg.eval_metrics = vec![ndcg10];
        let ev = EvalSet {
            data: &dt,
            y: &yt,
            sample_weight: None,
            group: None,
        };
        assert!(Booster::fit(&ds, &y, None, Some(ev), &reg).is_err());
    }

    #[test]
    fn monotone_constraints_are_validated() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let ds = Dataset::from_row_major_f64(&x, 4, 1).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.tree.monotone = vec![1, 0];
        assert!(Booster::fit(&ds, &[0.0, 1.0, 2.0, 3.0], None, None, &cfg).is_err());
        let mut cfg = BoostConfig::default_for(Loss::MultiLogLoss { n_classes: 3 });
        cfg.tree.monotone = vec![1];
        assert!(Booster::fit(&ds, &[0.0, 1.0, 2.0, 1.0], None, None, &cfg).is_err());
    }

    #[test]
    fn the_training_log_records_the_loss_on_both_sets() {
        let mut rng = Rng::new(11);
        let n = 600;
        let x: Vec<f64> = (0..n * 3).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(x[i * 3] + 0.4 * rng.next_f64() > 0.7)))
            .collect();
        let ds = Dataset::from_row_major_f64(&x[..400 * 3], 400, 3).unwrap();
        let dt = Dataset::from_row_major_f64(&x[400 * 3..], 200, 3).unwrap();
        let (yd, yt) = y.split_at(400);
        let eval = || EvalSet {
            data: &dt,
            y: yt,
            sample_weight: None,
            group: None,
        };
        let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
        cfg.n_iter = 30;
        cfg.eval_metrics = vec![Metric::Auc];
        let m = Booster::fit(&ds, yd, None, Some(eval()), &cfg).unwrap();
        let log = &m.log;
        assert_eq!(
            (log.loss.as_str(), log.metrics[0].name.as_str()),
            ("log_loss", "auc")
        );
        assert!(!log.loss_higher_is_better && log.metrics[0].higher_is_better);
        assert_eq!(log.metrics[0].values, m.eval_history);
        assert_eq!((log.train_loss.len(), log.eval_loss.len()), (30, 30));
        assert!(log.train_loss[29] < log.train_loss[0]);
        // The losses are those of the final model's predictions.
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9 * b.abs().max(1.0);
        let p = m.predict(&ds, None, 1).unwrap();
        assert!(close(
            log.train_loss[29],
            Metric::LogLoss.evaluate(yd, &p, 1, None)
        ));
        let pt = m.predict(&dt, None, 1).unwrap();
        assert!(close(
            log.eval_loss[29],
            Metric::LogLoss.evaluate(yt, &pt, 1, None)
        ));
        assert!(close(
            m.eval_history[29],
            Metric::Auc.evaluate(yt, &pt, 1, None)
        ));
        // With the default metric, the eval loss is the eval history.
        cfg.eval_metrics = Vec::new();
        let d = Booster::fit(&ds, yd, None, Some(eval()), &cfg).unwrap();
        assert_eq!(d.log.eval_loss, d.eval_history);
        assert_eq!(d.log.metrics[0].name, "log_loss");
        // Without an eval set, the training loss only.
        let alone = Booster::fit(&ds, yd, None, None, &cfg).unwrap();
        assert!(alone.log.eval_loss.is_empty() && alone.eval_history.is_empty());
        assert_eq!(alone.log.train_loss.len(), 30);

        // Rankers log NDCG on their training groups.
        let (x, y, g) = ltr_data(40, 5);
        let ds = Dataset::from_row_major_f64(&x, y.len(), 5).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::Rank(RankLoss::parse("lambdarank").unwrap()));
        cfg.n_iter = 5;
        let m = Booster::fit_grouped(&ds, &y, Some(&g), None, None, &cfg).unwrap();
        assert_eq!(m.log.loss, "ndcg");
        assert!(m.log.loss_higher_is_better);
        let p = m.predict(&ds, None, 1).unwrap();
        let groups = Groups::new(&g, None, None).unwrap();
        let ndcg = cfg.loss.default_metric().evaluate_ranking(&y, &p, &groups);
        assert!(close(m.log.train_loss[4], ndcg));
    }

    /// Binary labels of `d` uniform features, noisy so that early stopping has
    /// something to stop.
    fn noisy_binary(n: usize, d: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let x: Vec<f64> = (0..n * d).map(|_| rng.next_f64()).collect();
        let y = (0..n)
            .map(|i| f64::from(u8::from(x[i * d] + 0.8 * rng.next_f64() > 0.9)))
            .collect();
        (x, y)
    }

    #[test]
    fn several_eval_metrics_and_stopping_rules() {
        let (x, y) = noisy_binary(900, 3, 41);
        let ds = Dataset::from_row_major_f64(&x[..600 * 3], 600, 3).unwrap();
        let dt = Dataset::from_row_major_f64(&x[600 * 3..], 300, 3).unwrap();
        let (yd, yt) = y.split_at(600);
        let eval = || EvalSet {
            data: &dt,
            y: yt,
            sample_weight: None,
            group: None,
        };
        let fit = |metrics: Vec<Metric>, rule: StopRule| {
            let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
            cfg.n_iter = 400;
            cfg.learning_rate = 0.1;
            cfg.early_stopping_rounds = Some(15);
            cfg.eval_metrics = metrics;
            cfg.early_stopping_rule = rule;
            Booster::fit(&ds, yd, None, Some(eval()), &cfg).unwrap()
        };
        let both = vec![Metric::LogLoss, Metric::Auc];
        let alone = fit(vec![Metric::LogLoss], StopRule::First);
        let first = fit(both.clone(), StopRule::First);
        // Recording a second metric changes nothing under "first".
        assert_eq!(first.trees, alone.trees);
        assert_eq!(first.eval_history, alone.eval_history);
        let names: Vec<&str> = first.log.metrics.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["log_loss", "auc"]);
        let n = first.log.train_loss.len();
        assert!(first.log.metrics.iter().all(|m| m.values.len() == n));
        // The loss is the first metric: its values are the eval loss.
        assert_eq!(first.log.eval_loss, first.log.metrics[0].values);
        let any = fit(both.clone(), StopRule::Any);
        let all = fit(both, StopRule::All);
        let len = |m: &Booster| m.log.train_loss.len();
        assert!(len(&any) <= len(&first) && len(&first) <= len(&all));
        assert!(len(&any) < len(&all), "{} {}", len(&any), len(&all));
        // Each rule truncates at the first metric's best iteration so far.
        for m in [&any, &all] {
            let v = &m.log.metrics[0].values;
            let best = m.best_iteration.unwrap();
            assert_eq!(m.trees.len(), best + 1);
            assert!(v[..=best].iter().all(|&s| s >= v[best]));
        }
        // "all": stops only once neither metric improved for 15 rounds.
        let stale = |values: &[f64], higher: bool, end: usize| {
            let best = (0..=end)
                .reduce(|a, b| {
                    let better = if higher {
                        values[b] > values[a]
                    } else {
                        values[b] < values[a]
                    };
                    if better { b } else { a }
                })
                .unwrap();
            end >= best + 15
        };
        let end = len(&all) - 1;
        assert!(stale(&all.log.metrics[0].values, false, end));
        assert!(stale(&all.log.metrics[1].values, true, end));
        assert!(
            !(stale(&all.log.metrics[0].values, false, end - 1)
                && stale(&all.log.metrics[1].values, true, end - 1))
        );
    }

    #[test]
    fn tolerances_are_checked_per_metric() {
        let (x, y) = noisy_binary(200, 2, 5);
        let ds = Dataset::from_row_major_f64(&x, 200, 2).unwrap();
        let eval = EvalSet {
            data: &ds,
            y: &y,
            sample_weight: None,
            group: None,
        };
        let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
        cfg.n_iter = 5;
        cfg.eval_metrics = vec![Metric::LogLoss, Metric::Auc];
        for (tol, ok) in [
            (vec![0.0], true),
            (vec![1e-3, 1e-4], true),
            (vec![1e-3, 1e-4, 0.0], false),
            (vec![-1.0], false),
            (vec![f64::NAN], false),
        ] {
            cfg.tolerance = tol.clone();
            let out = Booster::fit(&ds, &y, None, Some(eval), &cfg);
            assert_eq!(out.is_ok(), ok, "{tol:?}");
        }
    }

    #[test]
    fn a_stop_hook_stops_where_it_says() {
        use std::sync::{Arc, Mutex};
        let (x, y) = noisy_binary(600, 3, 9);
        let ds = Dataset::from_row_major_f64(&x[..400 * 3], 400, 3).unwrap();
        let dt = Dataset::from_row_major_f64(&x[400 * 3..], 200, 3).unwrap();
        let (yd, yt) = y.split_at(400);
        let eval = EvalSet {
            data: &dt,
            y: yt,
            sample_weight: None,
            group: None,
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = seen.clone();
        let mut cfg = BoostConfig::default_for(Loss::BinaryLogLoss);
        cfg.n_iter = 50;
        cfg.eval_metrics = vec![Metric::Auc, Metric::LogLoss];
        cfg.stop_hook = Some(StopHook(Arc::new(move |p: &Progress<'_>| {
            record.lock().unwrap().push((
                p.iteration,
                p.train_loss,
                p.eval_loss,
                p.eval_metrics.to_vec(),
                p.best_iteration,
            ));
            Ok((p.iteration == 12).then_some(7))
        })));
        let m = Booster::fit(&ds, yd, None, Some(eval), &cfg).unwrap();
        assert_eq!(m.best_iteration, Some(7));
        assert_eq!(m.trees.len(), 8);
        assert_eq!(m.log.train_loss.len(), 13);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 13);
        for (it, train, eval_loss, metrics, best) in seen.iter() {
            assert_eq!(*train, m.log.train_loss[*it]);
            assert_eq!(*eval_loss, Some(m.log.eval_loss[*it]));
            assert_eq!(
                metrics,
                &vec![m.log.metrics[0].values[*it], m.log.metrics[1].values[*it]]
            );
            // The best AUC so far, without early stopping.
            let auc = &m.log.metrics[0].values[..=*it];
            assert_eq!(
                auc[best.unwrap()],
                auc.iter().copied().fold(f64::MIN, f64::max)
            );
        }
        // Without early stopping, a hook that never stops keeps every tree.
        cfg.stop_hook = Some(StopHook(Arc::new(|_: &Progress<'_>| Ok(None))));
        let all = Booster::fit(&ds, yd, None, Some(eval), &cfg).unwrap();
        assert_eq!((all.trees.len(), all.best_iteration), (50, None));
        // Without an eval set, the hook sees the training loss only.
        cfg.stop_hook = Some(StopHook(Arc::new(|p: &Progress<'_>| {
            assert!(p.eval_loss.is_none() && p.eval_metrics.is_empty());
            assert!(p.best_iteration.is_none());
            Ok((p.iteration == 3).then_some(3))
        })));
        let short = Booster::fit(&ds, yd, None, None, &cfg).unwrap();
        assert_eq!((short.trees.len(), short.best_iteration), (4, Some(3)));
        // Errors and iterations not yet grown end the fit.
        cfg.stop_hook = Some(StopHook(Arc::new(|_: &Progress<'_>| {
            Err(crate::error::BambooForestError::InvalidParameter(
                "user".into(),
            ))
        })));
        let err = Booster::fit(&ds, yd, None, None, &cfg).unwrap_err();
        assert!(err.to_string().contains("user"));
        cfg.stop_hook = Some(StopHook(Arc::new(|p: &Progress<'_>| {
            Ok(Some(p.iteration + 1))
        })));
        assert!(Booster::fit(&ds, yd, None, None, &cfg).is_err());
    }

    #[test]
    fn the_training_loss_does_not_depend_on_n_jobs() {
        // Enough rows for the loss to be summed by chunks in parallel.
        let mut rng = Rng::new(12);
        let n = 40_000;
        let x: Vec<f64> = (0..n * 2).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| x[i * 2] * 3.0 + rng.normal() * 0.1)
            .collect();
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let mut cfg = BoostConfig::default_for(Loss::SquaredError);
        cfg.n_iter = 3;
        let fit = |n_jobs| {
            let cfg = BoostConfig {
                n_jobs,
                ..cfg.clone()
            };
            Booster::fit(&ds, &y, None, None, &cfg)
                .unwrap()
                .log
                .train_loss
        };
        let one = fit(1);
        assert_eq!(one, fit(4));
        assert!(one[2] < one[0]);
        cfg.n_iter = 1;
        let first = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
        let p = first.predict(&ds, None, 1).unwrap();
        let rmse = Metric::Rmse.evaluate(&y, &p, 1, None);
        assert!((first.log.train_loss[0] - rmse).abs() < 1e-9);
    }
}
