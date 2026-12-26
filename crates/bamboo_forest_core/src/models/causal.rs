//! Causal forests (Wager & Athey, JASA 2018; Athey, Tibshirani & Wager, Annals
//! of Statistics 2019): heterogeneous treatment effects
//! `τ(x) = E[Y(1) - Y(0) | X = x]` from an outcome `Y`, a treatment `W` (binary
//! or continuous) and features `X`.
//!
//! * Orthogonalization (Robinson 1988): the outcome and the treatment are
//!   centred on their conditional means `m(x) = E[Y | X]` and
//!   `e(x) = E[W | X]`, estimated out of bag by regression forests unless given.
//!   With `Ỹ = Y - m̂`, `W̃ = W - ê`, the effect at `x` is the slope of the local
//!   regression of `Ỹ` on `W̃` with the forest weights `α_i(x)` ([`super::grf`]):
//!   `τ̂(x) = Cov_α(W̃, Ỹ) / Var_α(W̃)`.
//! * Splits (the gradient criterion of generalized random forests): the rows of
//!   a node `P` are relabeled with
//!   `ρ_i = (W̃_i - W̄_P)(Ỹ_i - Ȳ_P - τ̂_P (W̃_i - W̄_P)) / Var_P(W̃)`, and the
//!   split maximizes `Σ_children (Σ_c ρ_i)^2 / |c|`. The sums only need five
//!   moments per bin (`Σ1, ΣW̃, ΣỸ, ΣW̃², ΣW̃Ỹ`), so the search is a histogram scan.
//!   Each child keeps at least `min_samples_leaf` rows with a treatment above
//!   the node's mean and as many below it (treated and control rows for a
//!   binary treatment), and at least `alpha` of the node's `Σ(W̃ - W̄_P)^2`.
//! * Leaves store the means of `W̃, Ỹ, W̃², W̃Ỹ` over their estimation rows, so a
//!   prediction averages four numbers per tree. Its variance comes from the
//!   little bags: with `ψ_b` the tree's mean of the influence
//!   `(W̃ - W̄)(Ỹ - Ȳ - τ̂ (W̃ - W̄))`, `Var(τ̂) = Var_bags(ψ) / Var_α(W̃)^2`.
//! * Average effects (binary treatments) are means of doubly robust scores
//!   built from the out-of-bag effects and the nuisance estimates.

use super::grf::{self, Criterion, Growth, Sampling};
use crate::binning::{Binner, BinningConfig};
use crate::data::{Dataset, FeatureSpec};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::models::forest::{ForestConfig, ForestTask, RandomForest};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::{MaxFeatures, TreeModel};

/// Causal forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CausalConfig {
    /// Number of trees (rounded up to a multiple of `ci_group_size`).
    pub n_trees: usize,
    /// Minimum number of rows above and below the node's mean treatment in a
    /// child (treated and control rows for a binary treatment).
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
    /// Share of the rows drawn (without replacement) for each tree.
    pub sample_fraction: f64,
    /// Honest trees: one part of the subsample chooses the splits, the other
    /// fills the leaves.
    pub honest: bool,
    /// Share of the subsample that chooses the splits.
    pub honest_fraction: f64,
    /// Each child keeps at least this share of the node's treatment variation.
    pub alpha: f64,
    /// Penalty on unbalanced splits: `imbalance_penalty (1/size_L + 1/size_R)`
    /// is subtracted from the gain (sizes in treatment variation).
    pub imbalance_penalty: f64,
    /// Trees per half-sample group (variance estimates need at least 2).
    pub ci_group_size: usize,
    pub binning: BinningConfig,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for CausalConfig {
    fn default() -> Self {
        Self {
            n_trees: 2000,
            min_samples_leaf: 5,
            max_features: MaxFeatures::All,
            sample_fraction: 0.5,
            honest: true,
            honest_fraction: 0.5,
            alpha: 0.05,
            imbalance_penalty: 0.0,
            ci_group_size: 2,
            binning: BinningConfig::default(),
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// Training values kept with the model, for average effects.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CausalFitted {
    pub outcome: Vec<f64>,
    pub treatment: Vec<f64>,
    /// Estimates of `E[Y | X]` (out of bag unless given).
    pub outcome_hat: Vec<f64>,
    /// Estimates of `E[W | X]` (out of bag unless given).
    pub treatment_hat: Vec<f64>,
    /// Out-of-bag effects (NaN for a row every tree used).
    pub oob_effect: Vec<f64>,
    /// Sample weights (empty: all one).
    pub weight: Vec<f64>,
}

/// A fitted causal forest.
#[derive(Debug, Clone, PartialEq)]
pub struct CausalForest {
    pub specs: Vec<FeatureSpec>,
    /// Trees whose leaves hold the means of `W̃, Ỹ, W̃², W̃Ỹ`.
    pub trees: Vec<TreeModel>,
    pub ci_group_size: usize,
    pub feature_importances: Vec<f64>,
    pub fitted: CausalFitted,
}

/// Target population of an average effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectTarget {
    All,
    Treated,
    Control,
    /// Weights `e(x)(1 - e(x))`: rows whose treatment is least predictable.
    Overlap,
}

impl EffectTarget {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "all" => Ok(Self::All),
            "treated" => Ok(Self::Treated),
            "control" => Ok(Self::Control),
            "overlap" => Ok(Self::Overlap),
            _ => Err(BambooForestError::InvalidParameter(format!(
                "unknown target '{s}' (expected 'all', 'treated', 'control' or 'overlap')"
            ))),
        }
    }
}

fn validate(cfg: &CausalConfig) -> Result<()> {
    ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
    ensure_param!(cfg.min_samples_leaf >= 1, "min_samples_leaf must be >= 1");
    ensure_param!(cfg.ci_group_size >= 1, "ci_group_size must be >= 1");
    ensure_param!(
        cfg.sample_fraction > 0.0 && cfg.sample_fraction <= 1.0,
        "sample_fraction must be in (0, 1]"
    );
    ensure_param!(
        cfg.ci_group_size == 1 || cfg.sample_fraction <= 0.5,
        "sample_fraction must be at most 0.5 when ci_group_size > 1 (each group \
         draws its trees from a half-sample)"
    );
    ensure_param!(
        cfg.honest_fraction > 0.0 && cfg.honest_fraction < 1.0,
        "honest_fraction must be in (0, 1)"
    );
    ensure_param!(
        (0.0..0.25).contains(&cfg.alpha),
        "alpha must be in [0, 0.25)"
    );
    ensure_param!(
        cfg.imbalance_penalty.is_finite() && cfg.imbalance_penalty >= 0.0,
        "imbalance_penalty must be finite and >= 0"
    );
    Ok(())
}

/// The gradient split criterion of a causal forest (module docs).
struct Relabel<'a> {
    y: &'a [f64],
    w: &'a [f64],
    raw: &'a [f64],
    weight: Option<&'a [f64]>,
    min_leaf: f64,
    alpha: f64,
    penalty: f64,
}

/// Node statistics of [`Relabel`].
struct NodeState {
    w_mean: f64,
    y_mean: f64,
    tau: f64,
    /// `Var_P(W̃)` (weighted).
    var: f64,
    /// `Σ ω (W̃ - W̄)^2`.
    size: f64,
    raw_mean: f64,
}

impl Relabel<'_> {
    #[inline]
    fn omega(&self, r: usize) -> f64 {
        self.weight.map_or(1.0, |w| w[r])
    }

    /// `(Σ ω ρ, Σ ω (W̃ - W̄_P)^2)` of a statistics vector, `ρ` without the
    /// division by `Var_P(W̃)`.
    fn rho_sum(s: &NodeState, slot: &[f64]) -> (f64, f64) {
        let (n, sw, sy, sww, swy) = (slot[2], slot[3], slot[4], slot[5], slot[6]);
        let (a, b) = (s.w_mean, s.y_mean);
        let size = sww - 2.0 * a * sw + a * a * n;
        let cov = swy - a * sy - b * sw + a * b * n;
        (cov - s.tau * size, size)
    }
}

impl Criterion for Relabel<'_> {
    type State = NodeState;

    fn width(&self) -> usize {
        // count, rows above the mean treatment, Σω, ΣωW̃, ΣωỸ, ΣωW̃², ΣωW̃Ỹ
        7
    }

    fn state(&self, rows: &[u32]) -> Option<NodeState> {
        let (mut n, mut sw, mut sy, mut sraw) = (0.0, 0.0, 0.0, 0.0);
        for &r in rows {
            let (r, o) = (r as usize, self.omega(r as usize));
            n += o;
            sw += o * self.w[r];
            sy += o * self.y[r];
            sraw += o * self.raw[r];
        }
        if n <= 0.0 {
            return None;
        }
        let (a, b) = (sw / n, sy / n);
        let (mut size, mut cov) = (0.0, 0.0);
        for &r in rows {
            let (r, o) = (r as usize, self.omega(r as usize));
            size += o * (self.w[r] - a).powi(2);
            cov += o * (self.w[r] - a) * (self.y[r] - b);
        }
        if size <= 1e-12 * n {
            return None; // no treatment variation left
        }
        Some(NodeState {
            w_mean: a,
            y_mean: b,
            tau: cov / size,
            var: size / n,
            size,
            raw_mean: sraw / n,
        })
    }

    #[inline]
    fn add(&self, s: &NodeState, r: usize, slot: &mut [f64]) {
        let o = self.omega(r);
        let (w, y) = (self.w[r], self.y[r]);
        slot[0] += 1.0;
        if self.raw[r] > s.raw_mean {
            slot[1] += 1.0;
        }
        slot[2] += o;
        slot[3] += o * w;
        slot[4] += o * y;
        slot[5] += o * w * w;
        slot[6] += o * w * y;
    }

    fn gain(&self, s: &NodeState, left: &[f64], right: &[f64]) -> Option<f64> {
        let mut gain = 0.0;
        let mut inv_sizes = 0.0;
        for c in [left, right] {
            let above = c[1];
            let below = c[0] - above;
            if above < self.min_leaf || below < self.min_leaf || c[2] <= 0.0 {
                return None;
            }
            let (rho, size) = Self::rho_sum(s, c);
            if size < self.alpha * s.size || size <= 0.0 {
                return None;
            }
            let rho = rho / s.var;
            gain += rho * rho / c[2];
            inv_sizes += 1.0 / size;
        }
        Some(gain - self.penalty * inv_sizes)
    }

    fn key(&self, s: &NodeState, slot: &[f64]) -> f64 {
        let (rho, _) = Self::rho_sum(s, slot);
        if slot[2] > 0.0 { rho / slot[2] } else { 0.0 }
    }
}

/// `τ̂` from averaged leaf moments `[W̃, Ỹ, W̃², W̃Ỹ]`.
#[inline]
fn effect_of(m: &[f64]) -> f64 {
    (m[3] - m[0] * m[1]) / (m[2] - m[0] * m[0])
}

/// Out-of-bag predictions of a regression forest on one target.
fn nuisance(
    ds: &Dataset<'_>,
    target: &[f64],
    sample_weight: Option<&[f64]>,
    cfg: &CausalConfig,
    seed: u64,
) -> Result<Vec<f64>> {
    let task = ForestTask::Regression { n_targets: 1 };
    let mut fc = ForestConfig::default_for(task);
    fc.n_trees = (cfg.n_trees / 4).max(50);
    // Half-samples without replacement, as for the causal trees: every row is
    // out of bag in about half the trees, and leaves hold 5 distinct rows.
    fc.tree.min_samples_leaf = 5;
    fc.bootstrap = false;
    fc.max_samples = 0.5;
    fc.seed = seed;
    fc.n_jobs = cfg.n_jobs;
    fc.binning = cfg.binning.clone();
    let forest = RandomForest::fit(ds, target, sample_weight, task, &fc)?;
    let mut oob = forest.oob_predict(ds, cfg.n_jobs)?;
    // A row every tree saw (rare with 50+ trees) gets the forest's prediction.
    if oob.iter().any(|v| v.is_nan()) {
        let full = forest.predict(ds, cfg.n_jobs)?;
        for (o, f) in oob.iter_mut().zip(full) {
            if o.is_nan() {
                *o = f;
            }
        }
    }
    Ok(oob)
}

impl CausalForest {
    /// Fit on `y`, row-major `n x 2` (outcome, treatment) or `n x 4` (outcome,
    /// treatment, estimate of `E[Y | X]`, estimate of `E[W | X]`; an estimate
    /// column of NaN is estimated by an out-of-bag regression forest).
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        cfg: &CausalConfig,
    ) -> Result<Self> {
        validate(cfg)?;
        let n = ds.n_rows();
        ensure_data!(n >= 4, "a causal forest needs at least 4 samples, got {n}");
        ensure_data!(
            y.len() == 2 * n || y.len() == 4 * n,
            "a causal forest takes 2 values per row (outcome, treatment) or 4 \
             (outcome, treatment and their estimates), got {} values for {n} rows",
            y.len()
        );
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let k = y.len() / n;
        let column = |j: usize| -> Vec<f64> { (0..n).map(|i| y[i * k + j]).collect() };
        let (outcome, treatment) = (column(0), column(1));
        ensure_data!(
            outcome.iter().chain(&treatment).all(|v| v.is_finite()),
            "outcomes and treatments must be finite"
        );
        let mut seeds = Rng::new(cfg.seed);
        let (y_seed, w_seed, tree_seed) = (seeds.next_u64(), seeds.next_u64(), seeds.next_u64());
        // A given estimate is used as is; a column of NaN asks for one.
        let estimate = |j: usize, target: &[f64], seed: u64| -> Result<Vec<f64>> {
            if k == 4 {
                let given = column(j);
                if !given.iter().all(|v| v.is_nan()) {
                    ensure_data!(
                        given.iter().all(|v| v.is_finite()),
                        "given estimates must be finite (or all NaN to estimate them)"
                    );
                    return Ok(given);
                }
            }
            nuisance(ds, target, sample_weight, cfg, seed)
        };
        let outcome_hat = estimate(2, &outcome, y_seed)?;
        let treatment_hat = estimate(3, &treatment, w_seed)?;
        let yt: Vec<f64> = outcome
            .iter()
            .zip(&outcome_hat)
            .map(|(a, b)| a - b)
            .collect();
        let wt: Vec<f64> = treatment
            .iter()
            .zip(&treatment_hat)
            .map(|(a, b)| a - b)
            .collect();
        // Without treatment variation left after centring, no slope exists:
        // every effect would be NaN.
        let omega = |i: usize| sample_weight.map_or(1.0, |w| w[i]);
        let total: f64 = (0..n).map(omega).sum();
        let spread: f64 = (0..n).map(|i| omega(i) * wt[i] * wt[i]).sum();
        ensure_data!(
            spread > 1e-12 * total,
            "the treatment does not vary once centred on its estimate (a constant \
             treatment, or treatment_hat equal to it): no effect can be estimated"
        );

        let binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let bins = binner.transform(ds, cfg.n_jobs)?;
        let group = cfg.ci_group_size;
        let n_trees = cfg.n_trees.div_ceil(group) * group;
        let sampling = Sampling {
            sample_fraction: cfg.sample_fraction,
            ci_group_size: group,
            honest_fraction: cfg.honest.then_some(cfg.honest_fraction),
        };
        let (group_seeds, tree_seeds) = grf::seeds(tree_seed, n_trees, group);
        let crit = Relabel {
            y: &yt,
            w: &wt,
            raw: &treatment,
            weight: sample_weight,
            min_leaf: cfg.min_samples_leaf as f64,
            alpha: cfg.alpha,
            penalty: cfg.imbalance_penalty,
        };
        let growth = Growth {
            bins: &bins,
            features: &binner.features,
            min_samples_leaf: cfg.min_samples_leaf,
            max_features: cfg.max_features.resolve(ds.n_features()),
        };
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let rows_of = |b: usize| sampling.tree_rows(n, group_seeds[b / group], tree_seeds[b]);
        let trees: Vec<TreeModel> = parallel::map_indexed(n_trees, threads, |b| {
            let (split, est) = rows_of(b);
            let mut rng = Rng::new(tree_seeds[b] ^ 0x9e37_79b9_7f4a_7c15);
            let (mut tree, members) = match grf::grow(&growth, &crit, split, &est, &mut rng) {
                Some(t) => t,
                None => grf::grow(&growth, &crit, Vec::new(), &est, &mut rng)
                    .unwrap_or_else(|| (empty_tree(), grf::LeafRows::new(1, &[]))),
            };
            tree.n_outputs = 4;
            tree.leaf_values = (0..members.n_leaves())
                .flat_map(|l| {
                    let mut s = [0.0; 5];
                    for &r in members.leaf(l) {
                        let (r, o) = (r as usize, sample_weight.map_or(1.0, |w| w[r as usize]));
                        s[0] += o;
                        s[1] += o * wt[r];
                        s[2] += o * yt[r];
                        s[3] += o * wt[r] * wt[r];
                        s[4] += o * wt[r] * yt[r];
                    }
                    let inv = if s[0] > 0.0 { 1.0 / s[0] } else { f64::NAN };
                    [s[1] * inv, s[2] * inv, s[3] * inv, s[4] * inv]
                })
                .collect();
            TreeModel::Standard(tree)
        });

        // Out-of-bag effects: the trees whose subsample left the row out.
        let in_sample = grf::InSample::new(n, n_trees, |b| {
            let (mut s, e) = rows_of(b);
            if cfg.honest {
                s.extend(e);
            }
            s
        });
        let oob_effect = parallel::map_indexed(n, threads, |i| {
            let mut m = [0.0; 4];
            let mut count = 0usize;
            for (b, tree) in trees.iter().enumerate() {
                if in_sample.contains(i, b) {
                    continue;
                }
                let v = tree.leaf_value(tree.leaf_index_binned(&bins, i));
                if v.iter().all(|x| x.is_finite()) {
                    m.iter_mut().zip(v).for_each(|(a, b)| *a += b);
                    count += 1;
                }
            }
            if count == 0 {
                return f64::NAN;
            }
            m.iter_mut().for_each(|a| *a /= count as f64);
            effect_of(&m)
        });
        let feature_importances = super::gain_importances(&trees, ds.n_features());
        Ok(Self {
            specs: ds.specs(),
            trees,
            ci_group_size: group,
            feature_importances,
            fitted: CausalFitted {
                outcome,
                treatment,
                outcome_hat,
                treatment_hat,
                oob_effect,
                weight: sample_weight.map(<[f64]>::to_vec).unwrap_or_default(),
            },
        })
    }

    /// Per-tree leaf moments of row `row`: `B x 4`, NaN for a tree whose leaf
    /// has no estimation weight.
    fn moments(&self, ds: &Dataset<'_>, row: usize, out: &mut Vec<f64>) {
        out.clear();
        for tree in &self.trees {
            out.extend_from_slice(tree.leaf_value(tree.leaf_index(ds, row)));
        }
    }

    /// Mean of the finite per-tree moments.
    fn average(moments: &[f64]) -> [f64; 4] {
        let mut m = [0.0; 4];
        let mut count = 0usize;
        for v in moments.chunks(4) {
            if v.iter().all(|x| x.is_finite()) {
                m.iter_mut().zip(v).for_each(|(a, b)| *a += b);
                count += 1;
            }
        }
        let inv = if count > 0 {
            1.0 / count as f64
        } else {
            f64::NAN
        };
        m.map(|a| a * inv)
    }

    /// Conditional average treatment effects `τ̂(x)`.
    pub fn predict(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        Ok(self.predict_with_variance(ds, false, n_jobs)?.0)
    }

    /// Effects and, when `variance`, their variance estimates (NaN without).
    pub fn predict_with_variance(
        &self,
        ds: &Dataset<'_>,
        variance: bool,
        n_jobs: i32,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        ds.check_schema(&self.specs)?;
        if variance {
            ensure_param!(
                self.ci_group_size >= 2,
                "variance estimates need ci_group_size >= 2"
            );
        }
        let threads = parallel::resolve_threads(n_jobs);
        let group = self.ci_group_size;
        let pairs = parallel::map_indexed(ds.n_rows(), threads, |i| {
            let mut buf = Vec::with_capacity(self.trees.len() * 4);
            self.moments(ds, i, &mut buf);
            let m = Self::average(&buf);
            let tau = effect_of(&m);
            if !variance {
                return (tau, f64::NAN);
            }
            let (a, b) = (m[0], m[1]);
            // ψ_b per tree; a group with a missing tree is left out.
            let mut psi = Vec::with_capacity(self.trees.len());
            for chunk in buf.chunks(4 * group) {
                if chunk.iter().all(|x| x.is_finite()) {
                    psi.extend(chunk.chunks(4).map(|v| {
                        v[3] - a * v[1] - b * v[0] + a * b - tau * (v[2] - 2.0 * a * v[0] + a * a)
                    }));
                }
            }
            let var_w = m[2] - a * a;
            (
                tau,
                grf::little_bags_variance(&psi, group) / (var_w * var_w),
            )
        });
        Ok(pairs.into_iter().unzip())
    }

    /// Doubly robust average treatment effect over `target`: `(estimate,
    /// standard error)`. Needs a binary (0/1) treatment.
    pub fn average_effect(&self, target: EffectTarget) -> Result<(f64, f64)> {
        let f = &self.fitted;
        let n = f.outcome.len();
        ensure_data!(
            f.treatment.iter().all(|&w| w == 0.0 || w == 1.0),
            "average treatment effects need a binary (0/1) treatment"
        );
        ensure_data!(
            f.oob_effect.iter().all(|v| v.is_finite()),
            "average treatment effects need an out-of-bag effect for every row \
             (sample_fraction < 1)"
        );
        if target != EffectTarget::Overlap {
            ensure_data!(
                f.treatment_hat.iter().all(|&e| e > 0.0 && e < 1.0),
                "estimated propensities of 0 or 1 make inverse-propensity weights \
                 infinite (poor overlap): use target='overlap'"
            );
        }
        let omega = |i: usize| {
            if f.weight.is_empty() {
                1.0
            } else {
                f.weight[i]
            }
        };
        // Score s_i and normalizer h_i: estimate Σωs / Σωh.
        let terms: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let (y, w, m, e, tau) = (
                    f.outcome[i],
                    f.treatment[i],
                    f.outcome_hat[i],
                    f.treatment_hat[i],
                    f.oob_effect[i],
                );
                let mu0 = m - e * tau;
                let mu1 = m + (1.0 - e) * tau;
                match target {
                    EffectTarget::All => (
                        tau + w * (y - mu1) / e - (1.0 - w) * (y - mu0) / (1.0 - e),
                        1.0,
                    ),
                    EffectTarget::Treated => {
                        (w * (y - mu0) - (1.0 - w) * e / (1.0 - e) * (y - mu0), w)
                    }
                    EffectTarget::Control => (
                        (1.0 - w) * (mu1 - y) + w * (1.0 - e) / e * (y - mu1),
                        1.0 - w,
                    ),
                    EffectTarget::Overlap => (
                        e * (1.0 - e) * tau + (w - e) * (y - m - (w - e) * tau),
                        e * (1.0 - e),
                    ),
                }
            })
            .collect();
        let (mut num, mut den) = (0.0, 0.0);
        for (i, &(s, h)) in terms.iter().enumerate() {
            num += omega(i) * s;
            den += omega(i) * h;
        }
        ensure_data!(den > 0.0, "no row of the target population");
        let estimate = num / den;
        let ss: f64 = terms
            .iter()
            .enumerate()
            .map(|(i, &(s, h))| (omega(i) * (s - h * estimate)).powi(2))
            .sum();
        let correction = if n > 1 {
            n as f64 / (n as f64 - 1.0)
        } else {
            f64::NAN
        };
        Ok((estimate, (ss * correction).sqrt() / den))
    }

    /// Leaf index of every row in every tree (`n x n_trees`).
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        Ok(super::leaf_indices(&self.trees, ds, n_jobs))
    }

    /// Rebuild a model from its parts (deserialization).
    pub fn from_parts(
        specs: Vec<FeatureSpec>,
        trees: Vec<TreeModel>,
        ci_group_size: usize,
        fitted: CausalFitted,
    ) -> Result<Self> {
        let bad = |what: &str| BambooForestError::Format(format!("causal forest: {what}"));
        if trees.is_empty() || ci_group_size == 0 {
            return Err(bad("no trees"));
        }
        if trees.iter().any(|t| t.n_outputs() != 4) {
            return Err(bad("leaf values"));
        }
        let n = fitted.outcome.len();
        let lens = [
            fitted.treatment.len(),
            fitted.outcome_hat.len(),
            fitted.treatment_hat.len(),
            fitted.oob_effect.len(),
        ];
        if lens.iter().any(|&l| l != n) || !(fitted.weight.is_empty() || fitted.weight.len() == n) {
            return Err(bad("training values"));
        }
        let feature_importances = super::gain_importances(&trees, specs.len());
        Ok(Self {
            specs,
            trees,
            ci_group_size,
            feature_importances,
            fitted,
        })
    }
}

fn empty_tree() -> crate::tree::Tree {
    crate::tree::Tree {
        nodes: vec![crate::tree::Node {
            split: None,
            left: 0,
            right: 0,
            leaf: 0,
            n_samples: 0,
            weight: 0.0,
            gain: 0.0,
        }],
        leaf_values: Vec::new(),
        n_outputs: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{ColumnData, NumericView};

    fn dataset(cols: &[Vec<f64>]) -> Dataset<'_> {
        let mut ds = Dataset::new();
        for (j, c) in cols.iter().enumerate() {
            ds.push(
                format!("x{j}"),
                ColumnData::Numerical(NumericView::from_f64(c)),
            )
            .unwrap();
        }
        ds
    }

    /// Randomized binary treatment with a confounded propensity; effect
    /// `τ(x) = 1 + x0` and a prognostic term on x1.
    fn simulate(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let x0: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut y = Vec::with_capacity(2 * n);
        for i in 0..n {
            let e = 0.3 + 0.4 * f64::from(u8::from(x1[i] > 0.0));
            let w = f64::from(u8::from(rng.next_f64() < e));
            let tau = 1.0 + x0[i];
            y.push(2.0 * x1[i] + w * tau + 0.5 * rng.normal());
            y.push(w);
        }
        (vec![x0, x1], y)
    }

    fn small() -> CausalConfig {
        CausalConfig {
            n_trees: 200,
            ..CausalConfig::default()
        }
    }

    #[test]
    fn recovers_heterogeneous_effects_and_their_average() {
        let (cols, y) = simulate(2000, 1);
        let ds = dataset(&cols);
        let m = CausalForest::fit(&ds, &y, None, &small()).unwrap();
        let grid_x0: Vec<f64> = vec![-0.8, 0.0, 0.8];
        let grid_x1 = vec![0.0; 3];
        let grid_cols = [grid_x0.clone(), grid_x1];
        let grid = dataset(&grid_cols);
        let (tau, var) = m.predict_with_variance(&grid, true, -1).unwrap();
        for ((t, v), x) in tau.iter().zip(&var).zip(&grid_x0) {
            assert!((t - (1.0 + x)).abs() < 0.35, "tau({x}) = {t}");
            assert!(*v > 0.0 && v.sqrt() < 0.5, "variance {v}");
        }
        let (ate, se) = m.average_effect(EffectTarget::All).unwrap();
        assert!((ate - 1.0).abs() < 4.0 * se + 0.05, "ATE {ate} ± {se}");
        assert!(se > 0.0 && se < 0.1);
        for target in [
            EffectTarget::Treated,
            EffectTarget::Control,
            EffectTarget::Overlap,
        ] {
            let (est, se) = m.average_effect(target).unwrap();
            assert!(
                (est - 1.0).abs() < 0.3 && se > 0.0,
                "{target:?}: {est} ± {se}"
            );
        }
        assert!(m.feature_importances[0] > m.feature_importances[1]);
    }

    #[test]
    fn results_do_not_depend_on_threads_and_given_nuisances_are_used() {
        let (cols, y) = simulate(400, 2);
        let ds = dataset(&cols);
        let one = CausalForest::fit(
            &ds,
            &y,
            None,
            &CausalConfig {
                n_jobs: 1,
                ..small()
            },
        )
        .unwrap();
        let many = CausalForest::fit(
            &ds,
            &y,
            None,
            &CausalConfig {
                n_jobs: 4,
                ..small()
            },
        )
        .unwrap();
        assert_eq!(one, many);
        // Given nuisances: the constant ones make W̃, Ỹ plain centred values.
        let n = 400;
        let mut y4 = Vec::with_capacity(4 * n);
        for i in 0..n {
            y4.extend([y[2 * i], y[2 * i + 1], 0.0, 0.5]);
        }
        let given = CausalForest::fit(&ds, &y4, None, &small()).unwrap();
        assert!(given.fitted.treatment_hat.iter().all(|&e| e == 0.5));
        assert!(given.fitted.outcome_hat.iter().all(|&m| m == 0.0));
        // A column of NaN is estimated.
        for i in 0..n {
            y4[4 * i + 2] = f64::NAN;
        }
        let half = CausalForest::fit(&ds, &y4, None, &small()).unwrap();
        assert!(half.fitted.treatment_hat.iter().all(|&e| e == 0.5));
        assert_eq!(half.fitted.outcome_hat, one.fitted.outcome_hat);
        y4[2] = 0.0;
        assert!(CausalForest::fit(&ds, &y4, None, &small()).is_err());
    }

    #[test]
    fn validates_inputs() {
        let (cols, y) = simulate(100, 3);
        let ds = dataset(&cols);
        let bad = |cfg: CausalConfig| CausalForest::fit(&ds, &y, None, &cfg).is_err();
        assert!(bad(CausalConfig {
            sample_fraction: 0.8,
            ..small()
        }));
        assert!(bad(CausalConfig {
            alpha: 0.3,
            ..small()
        }));
        assert!(bad(CausalConfig {
            honest_fraction: 1.0,
            ..small()
        }));
        assert!(CausalForest::fit(&ds, &y[..150], None, &small()).is_err());
        let mut nan = y.clone();
        nan[0] = f64::NAN;
        assert!(CausalForest::fit(&ds, &nan, None, &small()).is_err());
        // Continuous treatments fit, but have no average effect here.
        let cont: Vec<f64> = y
            .chunks(2)
            .enumerate()
            .flat_map(|(i, c)| [c[0], c[1] + 0.01 * i as f64])
            .collect();
        let m = CausalForest::fit(&ds, &cont, None, &small()).unwrap();
        assert!(m.average_effect(EffectTarget::All).is_err());
        let one_group = CausalForest::fit(
            &ds,
            &y,
            None,
            &CausalConfig {
                ci_group_size: 1,
                ..small()
            },
        )
        .unwrap();
        assert!(one_group.predict_with_variance(&ds, true, 1).is_err());
        // A constant treatment, or a treatment estimate equal to it, leaves no
        // variation to estimate a slope from.
        let constant: Vec<f64> = y.chunks(2).flat_map(|c| [c[0], 1.0]).collect();
        let err = CausalForest::fit(&ds, &constant, None, &small()).unwrap_err();
        assert!(err.to_string().contains("does not vary"), "{err}");
        let exact: Vec<f64> = y
            .chunks(2)
            .flat_map(|c| [c[0], c[1], f64::NAN, c[1]])
            .collect();
        assert!(CausalForest::fit(&ds, &exact, None, &small()).is_err());
    }
}
