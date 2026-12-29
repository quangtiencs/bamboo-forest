//! Probabilistic regression: natural gradient boosting (Duan et al. 2020,
//! NGBoost) of a parametric conditional distribution `y | x ~ D(θ(x))`.
//!
//! Each iteration fits one multi-output tree (shared structure, one leaf value per
//! parameter) to the natural gradients, then scales the step with a line search
//! on the training NLL.

use crate::binning::{Binner, BinningConfig};
use crate::data::{Dataset, FeatureSpec};
use crate::distribution::Distribution;
use crate::error::{Result, ensure_data, ensure_param};
use crate::metrics::{EarlyStopping, MetricLog, Progress, StopHook, TrainingLog};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::learner::GrowContext;
use crate::tree::{
    Gradients, LeafEstimation, ObliqueBasis, Splitter, TreeConfig, TreeModel, grow_tree_partitioned,
};

/// Probabilistic regression hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbRegConfig {
    pub distribution: Distribution,
    pub n_iter: usize,
    pub learning_rate: f64,
    pub tree: TreeConfig,
    /// Use natural gradients (`false` = ordinary gradients).
    pub natural_gradient: bool,
    pub subsample: f64,
    pub binning: BinningConfig,
    pub early_stopping_rounds: Option<usize>,
    /// A user's rule called after each kept tree (not a parameter: the
    /// bindings set it).
    pub stop_hook: Option<StopHook>,
    pub seed: u64,
    pub n_jobs: i32,
}

impl ProbRegConfig {
    /// NGBoost-like defaults: depth-3 trees, 500 iterations and a learning rate
    /// of 0.05 (NGBoost: 0.01) with a line search. The Python estimator raises
    /// the iterations to 1000 because it stops early on held-out rows by
    /// default; callers of the core without an eval set get these values.
    pub fn default_for(distribution: Distribution) -> Self {
        Self {
            distribution,
            n_iter: 500,
            learning_rate: 0.05,
            tree: TreeConfig {
                max_depth: Some(3),
                min_samples_leaf: 1,
                ..TreeConfig::default()
            },
            natural_gradient: true,
            subsample: 1.0,
            binning: BinningConfig::default(),
            early_stopping_rounds: None,
            stop_hook: None,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted probabilistic regressor.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilisticRegressor {
    pub distribution: Distribution,
    pub specs: Vec<FeatureSpec>,
    pub base_params: Vec<f64>,
    /// Trees already scaled by learning rate and line-search factor.
    pub trees: Vec<TreeModel>,
    pub best_iteration: Option<usize>,
    /// Mean eval NLL per iteration (when an eval set was given).
    pub eval_history: Vec<f64>,
    pub feature_importances: Vec<f64>,
    /// Mean NLL on the training rows and the eval set after each kept tree.
    pub log: TrainingLog,
}

/// Rows per parallel chunk. Chunks are fixed-size and reduced in order, so the
/// result does not depend on the number of threads.
const CHUNK: usize = 8192;

/// Threads for `n` rows: chunking is fixed, so this only decides whether the
/// chunks run in parallel (some likelihoods, e.g. the Tweedie series, are
/// costly enough to benefit from two chunks).
fn chunk_threads(n: usize, threads: usize) -> usize {
    if n > CHUNK { threads } else { 1 }
}

/// Upper bound of row `i` when its target is censored (`y[i] < upper[i]`):
/// the outcome is only known to lie in `(y[i], upper[i]]`.
#[inline]
fn censored_upper(upper: Option<&[f64]>, y: &[f64], i: usize) -> Option<f64> {
    upper.and_then(|u| (u[i] != y[i]).then_some(u[i]))
}

/// Check targets and optional censoring bounds (see [`ProbabilisticRegressor::fit`]).
fn validate_targets(d: &Distribution, y: &[f64], upper: Option<&[f64]>) -> Result<()> {
    let Some(u) = upper else {
        return d.validate(y);
    };
    ensure_data!(
        !d.is_multivariate(),
        "censored targets need a univariate distribution"
    );
    ensure_data!(u.len() == y.len(), "censoring bound length mismatch");
    let exact: Vec<f64> = (0..y.len())
        .filter(|&i| u[i] == y[i])
        .map(|i| y[i])
        .collect();
    d.validate(&exact)?;
    for i in 0..y.len() {
        if let Some(hi) = censored_upper(upper, y, i) {
            d.validate_interval(y[i], hi)?;
        }
    }
    Ok(())
}

/// Root mean square of each column of a row-major `n x p` matrix (1 for a
/// column of zeros or a non-finite one), summed in row order.
fn column_rms(m: &[f64], p: usize) -> Vec<f64> {
    let mut sq = vec![0.0; p];
    for row in m.chunks(p) {
        sq.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
    }
    let n = (m.len() / p).max(1) as f64;
    sq.iter()
        .map(|s| {
            let r = (s / n).sqrt();
            if r.is_finite() && r > 0.0 { r } else { 1.0 }
        })
        .collect()
}

/// Constant parameters maximising the censored likelihood, from a moment
/// estimate `t0` on representative points (biased for censored rows):
/// natural-gradient steps with step halving, so the NLL never increases.
fn censored_init(
    d: &Distribution,
    y: &[f64],
    upper: &[f64],
    w: Option<&[f64]>,
    t0: Vec<f64>,
    threads: usize,
) -> Vec<f64> {
    let (n, p) = (y.len(), d.n_params());
    let mut t = t0;
    let nll = |t: &[f64]| {
        let theta: Vec<f64> = (0..n).flat_map(|_| t.iter().copied()).collect();
        mean_nll(d, y, Some(upper), &theta, None, w, threads)
    };
    let mut current = nll(&t);
    for _ in 0..100 {
        let mut step = vec![0.0; p];
        let mut gi = vec![0.0; p];
        let mut sw = 0.0;
        for i in 0..n {
            match censored_upper(Some(upper), y, i) {
                Some(hi) => d.natural_grad_interval(y[i], hi, &t, &mut gi),
                None => d.natural_grad(y[i], &t, &mut gi),
            }
            let wi = w.map_or(1.0, |w| w[i]);
            step.iter_mut().zip(&gi).for_each(|(s, g)| *s -= wi * g);
            sw += wi;
        }
        step.iter_mut()
            .for_each(|s| *s /= sw.max(f64::MIN_POSITIVE));
        let mut scale = 1.0;
        let mut accepted = false;
        while scale >= 1.0 / 1024.0 {
            let cand: Vec<f64> = t.iter().zip(&step).map(|(a, b)| a + scale * b).collect();
            let l = nll(&cand);
            if l.is_finite() && l < current {
                t = cand;
                accepted = current - l > 1e-12 * current.abs().max(1.0);
                current = l;
                break;
            }
            scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    t
}

/// Early-stopping data: `(dataset, y, upper, sample_weight)` (censoring bounds
/// as in [`ProbabilisticRegressor::fit`]; the weights weigh the eval NLL).
pub type EvalData<'a, 'b> = (
    &'b Dataset<'a>,
    &'b [f64],
    Option<&'b [f64]>,
    Option<&'b [f64]>,
);

/// NLL of row `i` (`dim` target values; censored rows are univariate).
#[inline]
fn nll_at(d: &Distribution, y: &[f64], upper: Option<&[f64]>, i: usize, t: &[f64]) -> f64 {
    let k = d.target_dim();
    match censored_upper(upper, y, i) {
        Some(hi) => d.nll_interval(y[i], hi, t),
        None => d.nll_row(&y[i * k..(i + 1) * k], t),
    }
}

/// Weighted mean NLL at `theta + scale * step` (`shift = Some((step, scale))`)
/// or at `theta`; censored rows contribute `-log P(y < Y <= upper)`.
fn mean_nll(
    d: &Distribution,
    y: &[f64],
    upper: Option<&[f64]>,
    theta: &[f64],
    shift: Option<(&[f64], f64)>,
    w: Option<&[f64]>,
    threads: usize,
) -> f64 {
    let p = d.n_params();
    let n = y.len() / d.target_dim();
    let parts = parallel::map_indexed(n.div_ceil(CHUNK), chunk_threads(n, threads), |c| {
        let mut s = 0.0;
        let mut sw = 0.0;
        let mut t = vec![0.0; p];
        for i in c * CHUNK..((c + 1) * CHUNK).min(n) {
            let wi = w.map_or(1.0, |w| w[i]);
            let ti = &theta[i * p..(i + 1) * p];
            let nll = match shift {
                Some((step, scale)) => {
                    let si = &step[i * p..(i + 1) * p];
                    for ((a, b), c) in t.iter_mut().zip(ti).zip(si) {
                        *a = b + scale * c;
                    }
                    nll_at(d, y, upper, i, &t)
                }
                None => nll_at(d, y, upper, i, ti),
            };
            s += wi * nll;
            sw += wi;
        }
        (s, sw)
    });
    let (s, sw) = parts
        .iter()
        .fold((0.0, 0.0), |(a, b), (s, sw)| (a + s, b + sw));
    s / sw.max(f64::MIN_POSITIVE)
}

impl ProbabilisticRegressor {
    /// Fit. `upper` holds optional censoring bounds: where `upper[i] != y[i]`
    /// the outcome is only known to lie in `(y[i], upper[i]]` (continuous
    /// distributions only). `upper[i] = +inf` is right censoring (a policy or
    /// patient still active), `y[i] = -inf` (or the support's lower bound) left
    /// censoring, both finite an interval (an event between two visits).
    /// `eval` is an optional `(data, y, upper)` triple for early stopping.
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        upper: Option<&[f64]>,
        eval: Option<EvalData<'_, '_>>,
        cfg: &ProbRegConfig,
    ) -> Result<Self> {
        cfg.tree.validate()?;
        ensure_param!(
            cfg.n_iter >= 1 && cfg.learning_rate > 0.0,
            "n_iter >= 1 and learning_rate > 0 required"
        );
        ensure_param!(
            cfg.subsample > 0.0 && cfg.subsample <= 1.0,
            "subsample must be in (0, 1]"
        );
        let n = ds.n_rows();
        let d = cfg.distribution;
        let dim = d.target_dim();
        ensure_data!(
            n > 0 && y.len() == n * dim,
            "target length {} != {} rows x {} outputs",
            y.len(),
            n,
            dim
        );
        validate_targets(&d, y, upper)?;
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let p = d.n_params();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let mut bins = binner.transform(ds, cfg.n_jobs)?;
        if cfg.tree.needs_raw() {
            bins.keep_raw(ds);
        }
        cfg.tree
            .check_monotone(ds.n_features(), &bins.is_categorical, p)?;
        cfg.tree.check_interactions(ds.n_features())?;
        let oblique = ObliqueBasis::new(&cfg.tree, &binner.features, &bins)?;
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads,
            oblique: oblique.as_ref(),
        };

        let any_censored = (0..n).any(|i| censored_upper(upper, y, i).is_some());
        let base_params = match upper {
            Some(u) if any_censored => {
                let rep: Vec<f64> = (0..n)
                    .map(|i| d.interval_representative(y[i], u[i]))
                    .map(|v| if v.is_finite() { v } else { 0.0 })
                    .collect();
                let rep: Vec<f64> = (0..n)
                    .map(|i| if u[i] == y[i] { y[i] } else { rep[i] })
                    .collect();
                censored_init(&d, y, u, sample_weight, d.init(&rep), threads)
            }
            _ => d.init(y),
        };
        let mut theta: Vec<f64> = (0..n).flat_map(|_| base_params.iter().copied()).collect();
        let mut eval_state = match eval {
            Some((ed, ey, ec, ew)) => {
                ed.check_schema(&ds.specs())?;
                ensure_data!(ey.len() == ed.n_rows() * dim, "eval target length mismatch");
                validate_targets(&d, ey, ec)?;
                crate::data::check_sample_weight(ew, ed.n_rows(), "eval sample_weight")?;
                let mut eb = binner.transform(ed, cfg.n_jobs)?;
                if cfg.tree.needs_raw() {
                    eb.keep_raw(ed);
                }
                let et: Vec<f64> = (0..ed.n_rows())
                    .flat_map(|_| base_params.iter().copied())
                    .collect();
                Some((eb, et, ey, ec, ew))
            }
            None => None,
        };
        // Tracks the best tree whenever there is an eval set (a stop hook sees
        // it); stops training only with `early_stopping_rounds`.
        let mut stopper = eval_state.as_ref().map(|_| {
            EarlyStopping::new(
                cfg.early_stopping_rounds.unwrap_or(usize::MAX / 2),
                0.0,
                false,
            )
        });
        let mut grad = vec![0.0; n * p];
        let hess: Vec<f64> = (0..n * p)
            .map(|i| sample_weight.map_or(1.0, |w| w[i / p]))
            .collect();
        let mut rng = Rng::new(cfg.seed);
        let mut trees = Vec::new();
        let mut log = TrainingLog {
            loss: "nll".into(),
            loss_higher_is_better: false,
            metrics: vec![MetricLog {
                name: "nll".into(),
                higher_is_better: false,
                values: Vec::new(),
            }],
            ..TrainingLog::default()
        };
        let mut best_iteration = None;
        let mut step = vec![0.0; n * p];

        // Whether an iteration that leaves `theta` unchanged would grow the
        // same tree again.
        let same_tree_again = cfg.subsample >= 1.0
            && cfg.tree.splitter == Splitter::Best
            && cfg.tree.max_features.resolve(ds.n_features()) >= ds.n_features()
            && !matches!(cfg.tree.leaf_estimation, LeafEstimation::Honest(_));
        for it in 0..cfg.n_iter {
            // Element-wise, so chunking cannot change the result.
            parallel::for_each_chunk_mut(
                &mut grad,
                CHUNK * p,
                chunk_threads(n, threads),
                |ci, gc| {
                    for (j, gi) in gc.chunks_mut(p).enumerate() {
                        let i = ci * CHUNK + j;
                        let t = &theta[i * p..(i + 1) * p];
                        let yi = &y[i * dim..(i + 1) * dim];
                        match (censored_upper(upper, y, i), cfg.natural_gradient) {
                            (None, true) => d.natural_grad_row(yi, t, gi),
                            (None, false) => d.grad_row(yi, t, gi),
                            (Some(hi), true) => d.natural_grad_interval(y[i], hi, t, gi),
                            (Some(hi), false) => d.grad_interval(y[i], hi, t, gi),
                        }
                        let wi = sample_weight.map_or(1.0, |w| w[i]);
                        gi.iter_mut().for_each(|v| *v *= wi);
                    }
                },
            );
            let mut unsampled: Vec<u32> = Vec::new();
            let rows: Vec<u32> = if cfg.subsample < 1.0 {
                let mut r = Vec::with_capacity(n);
                for i in 0..n as u32 {
                    if rng.next_f64() < cfg.subsample {
                        r.push(i);
                    } else {
                        unsampled.push(i);
                    }
                }
                if r.len() < 2 {
                    // Too few rows to split: grow this tree on all of them.
                    unsampled.clear();
                    (0..n as u32).collect()
                } else {
                    r
                }
            } else {
                (0..n as u32).collect()
            };
            // The split search sees every parameter at the same scale: each
            // gradient column is divided by its root mean square, and the leaf
            // values are scaled back below. Otherwise the units of y would set
            // the weight of the location against the other parameters (a
            // location gradient is in the units of y, a log-scale one has none).
            let col_scale = column_rms(&grad, p);
            for gi in grad.chunks_mut(p) {
                gi.iter_mut().zip(&col_scale).for_each(|(v, c)| *v /= c);
            }
            // Least-squares fit to the (natural) gradient: g = grad, h = w gives
            // leaf value = -mean(grad), i.e. a descent direction.
            let g = Gradients {
                k: p,
                grad: &grad,
                hess: &hess,
            };
            let mut tree_rng = rng.fork(it as u64);
            let (mut tree, partition) =
                grow_tree_partitioned(&cfg.tree, &ctx, &g, rows, &mut tree_rng);
            tree.scale_outputs(&col_scale);
            // Sampled rows take their step from the growth's leaf partition, the
            // others (and every row of honest trees) by traversal.
            let honest = matches!(cfg.tree.leaf_estimation, LeafEstimation::Honest(_));
            if !honest && partition.len() + unsampled.len() == n {
                for &(leaf, st, en) in &partition.leaves {
                    let v = tree.leaf_value(leaf as usize);
                    for &r in &partition.rows[st..en] {
                        let r = r as usize;
                        step[r * p..(r + 1) * p].copy_from_slice(v);
                    }
                }
                for &r in &unsampled {
                    let r = r as usize;
                    let v = tree.leaf_value(tree.leaf_index_binned(&bins, r));
                    step[r * p..(r + 1) * p].copy_from_slice(v);
                }
            } else {
                for i in 0..n {
                    let v = tree.leaf_value(tree.leaf_index_binned(&bins, i));
                    step[i * p..(i + 1) * p].copy_from_slice(v);
                }
            }
            // Line search: halve the scale until the training NLL does not
            // increase. When even 1/2048 of the step raises it (or makes it
            // non-finite), the tree is not a descent direction for the full
            // data: it is dropped. Training stops if the next tree would be the
            // same one (no row or feature sampling, no random splits).
            let base = mean_nll(&d, y, upper, &theta, None, sample_weight, threads);
            let mut scale = 1.0;
            let accepted = loop {
                let shift = Some((step.as_slice(), scale));
                let l = mean_nll(&d, y, upper, &theta, shift, sample_weight, threads);
                if l.is_finite() && l <= base {
                    break true;
                }
                if scale < 1.0 / 1024.0 {
                    break false;
                }
                scale *= 0.5;
            };
            if !accepted {
                if same_tree_again {
                    break;
                }
                continue;
            }
            let factor = scale * cfg.learning_rate;
            tree.scale(factor);
            for i in 0..n * p {
                theta[i] += factor * step[i];
            }
            log.train_loss
                .push(mean_nll(&d, y, upper, &theta, None, sample_weight, threads));
            let mut score = None;
            if let Some((eb, et, ey, ec, ew)) = eval_state.as_mut() {
                for i in 0..ey.len() / dim {
                    let v = tree.leaf_value(tree.leaf_index_binned(eb, i));
                    for j in 0..p {
                        et[i * p + j] += v[j];
                    }
                }
                let s = mean_nll(&d, ey, *ec, et, None, *ew, threads);
                log.eval_loss.push(s);
                log.metrics[0].values.push(s);
                score = Some(s);
            }
            trees.push(tree);
            // Index of the tree just added (equal to `it` unless iterations
            // were skipped).
            let index = trees.len() - 1;
            let (mut stop, mut tracked_best) = (false, None);
            if let (Some(s), Some(v)) = (stopper.as_mut(), score) {
                stop = s.update(index, v);
                tracked_best = Some(s.best_iteration);
                if cfg.early_stopping_rounds.is_some() {
                    best_iteration = tracked_best;
                }
            }
            if let Some(hook) = &cfg.stop_hook {
                let metrics: Vec<f64> = score.into_iter().collect();
                let progress = Progress {
                    iteration: index,
                    train_loss: *log.train_loss.last().expect("pushed above"),
                    eval_loss: score,
                    eval_metrics: &metrics,
                    best_iteration: tracked_best,
                    log: &log,
                };
                if let Some(b) = hook.call(&progress)? {
                    best_iteration = Some(b);
                    break;
                }
            }
            if stop {
                break;
            }
        }
        if let Some(b) = best_iteration {
            trees.truncate((b + 1).min(trees.len()));
        }
        let feature_importances = super::gain_importances(&trees, ds.n_features());
        Ok(Self {
            distribution: d,
            specs: ds.specs(),
            base_params,
            trees,
            best_iteration,
            eval_history: log.metrics[0].values.clone(),
            log,
            feature_importances,
        })
    }

    /// Unconstrained parameters `θ(x)`, row-major `n x n_params`.
    pub fn predict_raw(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        Ok(super::sum_trees(
            &self.trees,
            ds,
            self.distribution.n_params(),
            &self.base_params,
            n_jobs,
        ))
    }

    /// SHAP values of the raw parameters ([`Self::predict_raw`]),
    /// `n x (n_features + 1) x n_params` (last column: expected raw parameters).
    pub fn shap_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        self.shap(ds, n_jobs, false)
    }

    /// SHAP interaction values, `n x (n_features + 1) x (n_features + 1) x k`
    /// (see `models::shap_interactions`).
    pub fn shap_interaction_values(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        self.shap(ds, n_jobs, true)
    }

    /// Interventional SHAP values of the raw parameters against `background`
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
        Ok(super::shap_interventional(
            &self.trees,
            ds,
            background,
            self.distribution.n_params(),
            &self.base_params,
            1.0,
            self.specs.len(),
            None,
            n_jobs,
        ))
    }

    fn shap(&self, ds: &Dataset<'_>, n_jobs: i32, interactions: bool) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        super::check_axis_aligned(&self.trees)?;
        Ok(super::shap_fn(interactions)(
            &self.trees,
            ds,
            self.distribution.n_params(),
            &self.base_params,
            1.0,
            self.specs.len(),
            None,
            n_jobs,
        ))
    }

    /// Leaf index of every row in every tree, row-major `n x n_trees`.
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        Ok(super::leaf_indices(&self.trees, ds, n_jobs))
    }

    /// Natural parameters, row-major `n x n_params` (see `Distribution::param_names`).
    pub fn predict_params(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .flat_map(|t| self.distribution.natural_params(t))
            .collect())
    }

    /// Conditional means, row-major `n x target_dim`.
    pub fn predict_mean(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .flat_map(|t| self.distribution.mean_row(t))
            .collect())
    }

    /// Conditional (marginal) variances, row-major `n x target_dim`.
    pub fn predict_variance(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let k = self.distribution.target_dim();
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .flat_map(|t| {
                let c = self.distribution.covariance_row(t);
                (0..k).map(move |a| c[a * k + a])
            })
            .collect())
    }

    /// Conditional covariance matrices, row-major `n x target_dim x target_dim`.
    pub fn predict_covariance(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .flat_map(|t| self.distribution.covariance_row(t))
            .collect())
    }

    fn univariate(&self, what: &str) -> Result<()> {
        ensure_data!(
            !self.distribution.is_multivariate(),
            "{what} is only available for univariate distributions"
        );
        Ok(())
    }

    /// Per-row `P(Y <= y_i | x_i)`.
    pub fn cdf(&self, ds: &Dataset<'_>, y: &[f64], n_jobs: i32) -> Result<Vec<f64>> {
        self.univariate("the CDF")?;
        ensure_data!(y.len() == ds.n_rows(), "y length mismatch");
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .zip(y)
            .map(|(t, &yi)| self.distribution.cdf(yi, t))
            .collect())
    }

    /// Per-row quantile of level `levels[i]` (in `[0, 1]`).
    pub fn quantile(&self, ds: &Dataset<'_>, levels: &[f64], n_jobs: i32) -> Result<Vec<f64>> {
        self.univariate("the quantile function")?;
        ensure_data!(levels.len() == ds.n_rows(), "levels length mismatch");
        ensure_data!(
            levels.iter().all(|q| (0.0..=1.0).contains(q)),
            "quantile levels must be in [0, 1]"
        );
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .zip(levels)
            .map(|(t, &q)| self.distribution.quantile(q, t))
            .collect())
    }

    /// Per-row negative log-likelihood of `y` (row-major `n x target_dim`).
    pub fn nll(&self, ds: &Dataset<'_>, y: &[f64], n_jobs: i32) -> Result<Vec<f64>> {
        let k = self.distribution.target_dim();
        ensure_data!(y.len() == ds.n_rows() * k, "target length mismatch");
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        Ok(raw
            .chunks(p)
            .zip(y.chunks(k))
            .map(|(t, yi)| self.distribution.nll_row(yi, t))
            .collect())
    }

    /// Per-row continuous ranked probability score (lower is better).
    pub fn crps(&self, ds: &Dataset<'_>, y: &[f64], n_jobs: i32) -> Result<Vec<f64>> {
        self.univariate("the CRPS")?;
        ensure_data!(y.len() == ds.n_rows(), "target length mismatch");
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "y contains NaN or infinite values"
        );
        let p = self.distribution.n_params();
        let raw = self.predict_raw(ds, n_jobs)?;
        const CHUNK: usize = 1024;
        let threads = parallel::resolve_threads(n_jobs);
        let parts = parallel::map_indexed(y.len().div_ceil(CHUNK), threads, |c| {
            let (st, en) = (c * CHUNK, ((c + 1) * CHUNK).min(y.len()));
            (st..en)
                .map(|i| self.distribution.crps(y[i], &raw[i * p..(i + 1) * p]))
                .collect::<Vec<f64>>()
        });
        Ok(parts.concat())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn censored_initialisation_is_the_maximum_likelihood_constant() {
        // Exponential(mean 2) censored by an independent exponential(mean 2): the
        // censored MLE of the mean is sum(y) / #events, the naive one about 1.
        let mut rng = Rng::new(3);
        let n = 4000;
        let (mut y, mut c) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let event = -2.0 * (1.0 - rng.next_f64()).ln();
            let end = -2.0 * (1.0 - rng.next_f64()).ln();
            y.push(event.min(end));
            c.push(if event > end { f64::INFINITY } else { event });
        }
        let events = c.iter().filter(|&&u| u.is_finite()).count() as f64;
        let mle = y.iter().sum::<f64>() / events;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Exponential);
        cfg.n_iter = 1;
        let m = ProbabilisticRegressor::fit(&ds, &y, None, Some(&c), None, &cfg).unwrap();
        assert!(
            (m.base_params[0].exp() / mle - 1.0).abs() < 1e-6,
            "{:?} {mle}",
            m.base_params
        );
        assert!((mle - 2.0).abs() < 0.15);
    }

    #[test]
    fn interval_and_left_censoring_recover_the_distribution() {
        // LogNormal(1, 0.5) event times seen only at visits every 1.0: the event
        // lies in (k, k + 1], left-censored ((0, 1]) before the first visit, and
        // right-censored after the last one (t > 6). The censored MLE recovers
        // (mu, log sigma); midpoints (6 for the right-censored) bias mu down.
        let mut rng = Rng::new(11);
        let n = 6000;
        let (mut lo, mut hi, mut mid) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let t = (1.0 + 0.5 * rng.normal()).exp();
            let k = t.floor();
            if k >= 6.0 {
                lo.push(6.0);
                hi.push(f64::INFINITY);
                mid.push(6.0);
            } else {
                lo.push(k);
                hi.push(k + 1.0);
                mid.push(k + 0.5);
            }
        }
        let x = vec![0.0; n];
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::LogNormal);
        cfg.n_iter = 1;
        let m = ProbabilisticRegressor::fit(&ds, &lo, None, Some(&hi), None, &cfg).unwrap();
        let (mu, sigma) = (m.base_params[0], m.base_params[1].exp());
        assert!((mu - 1.0).abs() < 0.03, "mu {mu}");
        assert!((sigma - 0.5).abs() < 0.03, "sigma {sigma}");
        let naive = ProbabilisticRegressor::fit(&ds, &mid, None, None, None, &cfg).unwrap();
        assert!(
            (naive.base_params[0] - 1.0).abs() > 2.0 * (mu - 1.0).abs(),
            "{:?}",
            naive.base_params
        );
        // Every interval must lie in the support and be non-empty.
        let bad = [(2.0, 1.0), (-3.0, -1.0), (f64::NAN, 1.0)];
        for (l, h) in bad {
            let r =
                ProbabilisticRegressor::fit(&ds, &vec![l; n], None, Some(&vec![h; n]), None, &cfg);
            assert!(r.is_err(), "({l}, {h})");
        }
        let mut cp = ProbRegConfig::default_for(Distribution::Poisson);
        cp.n_iter = 1;
        let r =
            ProbabilisticRegressor::fit(&ds, &vec![1.0; n], None, Some(&vec![2.0; n]), None, &cp);
        assert!(r.is_err());
    }

    #[test]
    fn heteroscedastic_normal() {
        // y ~ N(2x, (0.1 + x)^2): the model must learn both mean and scale.
        let mut rng = Rng::new(0);
        let n = 3000;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let a = rng.next_f64();
            x.push(a);
            y.push(2.0 * a + (0.1 + a) * rng.normal());
        }
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Normal);
        cfg.n_iter = 300;
        let m = ProbabilisticRegressor::fit(&ds, &y, None, None, None, &cfg).unwrap();
        let probe = [0.1, 0.9];
        let dp = Dataset::from_row_major_f64(&probe, 2, 1).unwrap();
        let params = m.predict_params(&dp, 1).unwrap();
        assert!((params[0] - 0.2).abs() < 0.15, "loc {}", params[0]);
        assert!((params[2] - 1.8).abs() < 0.25, "loc {}", params[2]);
        assert!(params[1] < params[3], "scale must grow with x: {params:?}");
        assert!((params[3] - 1.0).abs() < 0.3, "scale {}", params[3]);
    }

    #[test]
    fn units_of_y_do_not_change_the_fit() {
        // Rescaling y rescales the location and the scale, nothing else: no
        // absolute ridge in the natural gradient (which froze the location for
        // y in the thousands), no weight of the location set by the units of
        // y in the split search (which let the scale pick the splits for
        // small y).
        let mut rng = Rng::new(3);
        let n = 1000;
        let x: Vec<f64> = (0..2 * n).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (x[2 * i] * 6.0).sin() + (0.1 + x[2 * i + 1]) * rng.normal())
            .collect();
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Normal);
        cfg.n_iter = 100;
        let fit = |s: f64| {
            let ys: Vec<f64> = y.iter().map(|v| v * s).collect();
            let m = ProbabilisticRegressor::fit(&ds, &ys, None, None, None, &cfg).unwrap();
            m.predict_params(&ds, 1).unwrap()
        };
        let unit = fit(1.0);
        for s in [1e-4, 1e5] {
            let scaled = fit(s);
            for (a, b) in unit.iter().zip(&scaled) {
                assert!(
                    (a * s - b).abs() <= 1e-6 * (a * s).abs().max(s),
                    "{s}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn line_search_never_raises_the_training_nll() {
        // Trees grown on ~2% of the rows often point uphill for the full data
        // once the fit has converged: such steps must not be taken.
        let mut rng = Rng::new(9);
        let n = 300;
        let x: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = x.iter().map(|&a| a + 0.3 * rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Normal);
        cfg.n_iter = 400;
        cfg.subsample = 0.02;
        cfg.learning_rate = 1.0;
        let m = ProbabilisticRegressor::fit(&ds, &y, None, None, None, &cfg).unwrap();
        let mut prev = f64::INFINITY;
        for t in 0..=m.trees.len() {
            let mut part = m.clone();
            part.trees.truncate(t);
            let theta = part.predict_raw(&ds, 1).unwrap();
            let nll = mean_nll(&m.distribution, &y, None, &theta, None, None, 1);
            assert!(
                nll.is_finite() && nll <= prev + 1e-9,
                "tree {t}: {nll} > {prev}"
            );
            prev = nll;
        }
        // Rejected trees are skipped, not the end of training: other samples
        // still give descent directions.
        assert!(m.trees.len() > 100, "{} trees", m.trees.len());
    }

    #[test]
    fn eval_weights_weigh_the_eval_nll() {
        let mut rng = Rng::new(3);
        let n = 400;
        let x: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = x.iter().map(|&a| a + 0.2 * rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Normal);
        cfg.n_iter = 20;
        // Zero weight on the second half == evaluating on the first half only.
        let w: Vec<f64> = (0..n).map(|i| f64::from(i < n / 2)).collect();
        let weighted =
            ProbabilisticRegressor::fit(&ds, &y, None, None, Some((&ds, &y, None, Some(&w))), &cfg)
                .unwrap();
        let half = Dataset::from_row_major_f64(&x[..n / 2], n / 2, 1).unwrap();
        let first = ProbabilisticRegressor::fit(
            &ds,
            &y,
            None,
            None,
            Some((&half, &y[..n / 2], None, None)),
            &cfg,
        )
        .unwrap();
        for (a, b) in weighted.eval_history.iter().zip(&first.eval_history) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        // One training and eval NLL per kept tree; the line search keeps the
        // training NLL from rising.
        let log = &first.log;
        assert_eq!(
            (log.loss.as_str(), log.metrics[0].name.as_str()),
            ("nll", "nll")
        );
        assert_eq!(log.metrics[0].values, first.eval_history);
        assert_eq!(log.train_loss.len(), first.trees.len());
        assert_eq!(log.eval_loss, first.eval_history);
        assert!(log.train_loss.windows(2).all(|w| w[1] <= w[0] + 1e-12));
        // Bad weights are errors, not panics.
        for bad in [vec![1.0; 3], vec![-1.0; n]] {
            assert!(ProbabilisticRegressor::fit(&ds, &y, Some(&bad), None, None, &cfg).is_err());
            let ev = Some((&ds, &y[..], None, Some(&bad[..])));
            assert!(ProbabilisticRegressor::fit(&ds, &y, None, None, ev, &cfg).is_err());
        }
    }

    #[test]
    fn poisson_counts() {
        let mut rng = Rng::new(1);
        let n = 2000;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let a = rng.next_f64();
            let lam: f64 = if a > 0.5 { 6.0 } else { 1.0 };
            // Knuth sampler.
            let (l, mut k, mut p) = ((-lam).exp(), 0.0, 1.0);
            loop {
                p *= rng.next_f64();
                if p <= l {
                    break;
                }
                k += 1.0;
            }
            x.push(a);
            y.push(k);
        }
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let mut cfg = ProbRegConfig::default_for(Distribution::Poisson);
        cfg.n_iter = 200;
        let m = ProbabilisticRegressor::fit(&ds, &y, None, None, None, &cfg).unwrap();
        let dp = Dataset::from_row_major_f64(&[0.2, 0.8], 2, 1).unwrap();
        let mean = m.predict_mean(&dp, 1).unwrap();
        assert!(
            (mean[0] - 1.0).abs() < 0.3 && (mean[1] - 6.0).abs() < 0.6,
            "{mean:?}"
        );
    }
}
