//! Survival forests: conditional survival curves `S(t | x) = P(T > t | X = x)`
//! from right-censored durations, with the trees of generalized random forests
//! ([`super::grf`]: subsamples without replacement, honest leaves, forest
//! weights).
//!
//! * Splits maximize the log-rank statistic between the two children
//!   (random survival forests, Ishwaran, Kogalur, Blackstone & Lauer, Annals of
//!   Applied Statistics 2008). The statistic is computed on the event times of
//!   the node, grouped into at most [`SPLIT_TIMES`] intervals of equal event
//!   counts when there are more, so that a bin of the histogram holds the events
//!   and the exits of each interval. Each child keeps at least
//!   `min_samples_leaf` rows, `alpha` of the node's rows and `alpha` of its
//!   events (and at least one event).
//! * A curve is the Kaplan–Meier (or Nelson–Aalen) estimate of the training
//!   rows weighted by the forest weights `α_i(x)` of the leaves `x` reaches:
//!   `S(t) = Π_{t_k ≤ t} (1 - d_k / Y_k)` with `d_k = Σ α_i` over the events at
//!   `t_k` and `Y_k = Σ α_i` over the rows still at risk.
//! * The model keeps the training durations, events and weights, and the
//!   estimation rows of every leaf.

use super::grf::{self, Criterion, Growth, LeafRows, Sampling};
use crate::binning::{Binner, BinningConfig};
use crate::data::{Dataset, FeatureSpec};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::{MaxFeatures, TreeModel};

/// Maximum number of time intervals of the split statistic.
pub const SPLIT_TIMES: usize = 128;

/// How a curve is estimated from the weighted rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvivalEstimator {
    KaplanMeier,
    /// `S = exp(-H)` with the Nelson–Aalen cumulative hazard.
    NelsonAalen,
}

impl SurvivalEstimator {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "kaplan-meier" | "kaplan_meier" => Ok(Self::KaplanMeier),
            "nelson-aalen" | "nelson_aalen" => Ok(Self::NelsonAalen),
            _ => Err(BambooForestError::InvalidParameter(format!(
                "unknown prediction_type '{s}' (expected 'kaplan-meier' or 'nelson-aalen')"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::KaplanMeier => "kaplan-meier",
            Self::NelsonAalen => "nelson-aalen",
        }
    }
}

/// Survival forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SurvivalConfig {
    pub n_trees: usize,
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
    pub sample_fraction: f64,
    pub honest: bool,
    pub honest_fraction: f64,
    pub alpha: f64,
    pub prediction: SurvivalEstimator,
    pub binning: BinningConfig,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for SurvivalConfig {
    fn default() -> Self {
        Self {
            n_trees: 1000,
            // Leaves of 5 and sqrt(p) candidate features: the best or near-best
            // concordance on five clinical datasets (benchmarks/causal_survival.py,
            // docs/algorithms/survival.rst); leaves of 15 leave small data unsplit.
            min_samples_leaf: 5,
            max_features: MaxFeatures::Sqrt,
            sample_fraction: 0.5,
            honest: true,
            honest_fraction: 0.5,
            alpha: 0.05,
            prediction: SurvivalEstimator::KaplanMeier,
            binning: BinningConfig::default(),
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted survival forest.
#[derive(Debug, Clone, PartialEq)]
pub struct SurvivalForest {
    pub specs: Vec<FeatureSpec>,
    /// Trees whose leaf values are the numbers of estimation rows (curves come
    /// from the rows themselves).
    pub trees: Vec<TreeModel>,
    /// Estimation rows of every leaf of every tree.
    pub members: Vec<LeafRows>,
    /// Distinct event times of the training rows, increasing.
    pub times: Vec<f64>,
    /// Training durations.
    pub duration: Vec<f64>,
    /// Training events (`true`: the event was observed; `false`: censored).
    pub event: Vec<bool>,
    /// Sample weights (empty: all one).
    pub weight: Vec<f64>,
    pub prediction: SurvivalEstimator,
    pub feature_importances: Vec<f64>,
    /// `slot[i]`: index in `times` of the last event time at most
    /// `duration[i]`, `u32::MAX` before the first event time.
    slot: Vec<u32>,
}

fn validate(cfg: &SurvivalConfig) -> Result<()> {
    ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
    ensure_param!(cfg.min_samples_leaf >= 1, "min_samples_leaf must be >= 1");
    ensure_param!(
        cfg.sample_fraction > 0.0 && cfg.sample_fraction <= 1.0,
        "sample_fraction must be in (0, 1]"
    );
    ensure_param!(
        cfg.honest_fraction > 0.0 && cfg.honest_fraction < 1.0,
        "honest_fraction must be in (0, 1)"
    );
    ensure_param!(
        (0.0..0.25).contains(&cfg.alpha),
        "alpha must be in [0, 0.25)"
    );
    Ok(())
}

/// Log-rank split criterion on the node's event times (module docs).
struct LogRank<'a> {
    duration: &'a [f64],
    event: &'a [bool],
    alpha: f64,
}

/// Interval boundaries of the node (event times starting each interval) and
/// its totals.
struct NodeTimes {
    grid: Vec<f64>,
    rows: f64,
    events: f64,
}

impl NodeTimes {
    /// Interval of a duration, `None` before the first event time.
    #[inline]
    fn index(&self, t: f64) -> Option<usize> {
        self.grid.partition_point(|&g| g <= t).checked_sub(1)
    }
}

impl Criterion for LogRank<'_> {
    type State = NodeTimes;

    fn width(&self) -> usize {
        2 + 2 * SPLIT_TIMES
    }

    fn state(&self, rows: &[u32]) -> Option<NodeTimes> {
        let mut ev: Vec<f64> = rows
            .iter()
            .filter(|&&r| self.event[r as usize])
            .map(|&r| self.duration[r as usize])
            .collect();
        if ev.is_empty() {
            return None;
        }
        ev.sort_by(f64::total_cmp);
        let events = ev.len() as f64;
        let mut distinct = ev.clone();
        distinct.dedup();
        let grid = if distinct.len() <= SPLIT_TIMES {
            distinct
        } else {
            // Starts of intervals holding about the same number of events.
            let mut g: Vec<f64> = (0..SPLIT_TIMES)
                .map(|k| ev[k * ev.len() / SPLIT_TIMES])
                .collect();
            g.dedup();
            g
        };
        if grid.len() < 2 && rows.len() < 2 {
            return None;
        }
        Some(NodeTimes {
            grid,
            rows: rows.len() as f64,
            events,
        })
    }

    #[inline]
    fn add(&self, s: &NodeTimes, r: usize, slot: &mut [f64]) {
        slot[0] += 1.0;
        if let Some(k) = s.index(self.duration[r]) {
            // Exits of interval k at slot[2 + T + k], events at slot[2 + k].
            slot[2 + SPLIT_TIMES + k] += 1.0;
            if self.event[r] {
                slot[1] += 1.0;
                slot[2 + k] += 1.0;
            }
        }
    }

    fn gain(&self, s: &NodeTimes, left: &[f64], right: &[f64]) -> Option<f64> {
        let min_events = (self.alpha * s.events).max(1.0);
        for c in [left, right] {
            if c[0] < self.alpha * s.rows || c[1] < min_events {
                return None;
            }
        }
        let t = s.grid.len();
        let (mut at_risk, mut at_risk_left) = (0.0, 0.0);
        let (mut u, mut v) = (0.0, 0.0);
        for k in (0..t).rev() {
            let (exit_l, exit_r) = (left[2 + SPLIT_TIMES + k], right[2 + SPLIT_TIMES + k]);
            at_risk += exit_l + exit_r;
            at_risk_left += exit_l;
            let d = left[2 + k] + right[2 + k];
            if d == 0.0 || at_risk <= 0.0 {
                continue;
            }
            let share = at_risk_left / at_risk;
            u += left[2 + k] - share * d;
            if at_risk > 1.0 {
                v += share * (1.0 - share) * d * (at_risk - d) / (at_risk - 1.0);
            }
        }
        (v > 0.0).then_some(u * u / v)
    }

    fn key(&self, _s: &NodeTimes, slot: &[f64]) -> f64 {
        if slot[0] > 0.0 {
            slot[1] / slot[0]
        } else {
            0.0
        }
    }
}

impl SurvivalForest {
    /// Fit on durations `y` (non-negative); `y_upper[i]` is `y[i]` for an
    /// observed event and `+inf` for a right-censored row (all events when
    /// `None`).
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        y_upper: Option<&[f64]>,
        sample_weight: Option<&[f64]>,
        cfg: &SurvivalConfig,
    ) -> Result<Self> {
        validate(cfg)?;
        let n = ds.n_rows();
        ensure_data!(
            n >= 2,
            "a survival forest needs at least 2 samples, got {n}"
        );
        ensure_data!(y.len() == n, "one duration per row expected");
        ensure_data!(
            y.iter().all(|v| v.is_finite() && *v >= 0.0),
            "durations must be finite and non-negative"
        );
        crate::data::check_sample_weight(sample_weight, n, "sample_weight")?;
        let event: Vec<bool> = match y_upper {
            None => vec![true; n],
            Some(up) => {
                ensure_data!(up.len() == n, "one censoring bound per row expected");
                up.iter()
                    .zip(y)
                    .map(|(&u, &t)| {
                        if u == t {
                            Ok(true)
                        } else if u == f64::INFINITY {
                            Ok(false)
                        } else {
                            Err(BambooForestError::InvalidData(
                                "a survival forest takes right-censored durations only".into(),
                            ))
                        }
                    })
                    .collect::<Result<_>>()?
            }
        };
        ensure_data!(event.iter().any(|&e| e), "no observed event");

        let binning = BinningConfig {
            seed: cfg.seed,
            ..cfg.binning.clone()
        };
        let binner = Binner::fit(ds, &binning, cfg.n_jobs)?;
        let bins = binner.transform(ds, cfg.n_jobs)?;
        let sampling = Sampling {
            sample_fraction: cfg.sample_fraction,
            ci_group_size: 1,
            honest_fraction: cfg.honest.then_some(cfg.honest_fraction),
        };
        let (group_seeds, tree_seeds) = grf::seeds(cfg.seed, cfg.n_trees, 1);
        let crit = LogRank {
            duration: y,
            event: &event,
            alpha: cfg.alpha,
        };
        let growth = Growth {
            bins: &bins,
            features: &binner.features,
            min_samples_leaf: cfg.min_samples_leaf,
            max_features: cfg.max_features.resolve(ds.n_features()),
        };
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let grown: Vec<Option<(crate::tree::Tree, LeafRows)>> =
            parallel::map_indexed(cfg.n_trees, threads, |b| {
                let (split, est) = sampling.tree_rows(n, group_seeds[b], tree_seeds[b]);
                let mut rng = Rng::new(tree_seeds[b] ^ 0x9e37_79b9_7f4a_7c15);
                grf::grow(&growth, &crit, split, &est, &mut rng)
            });
        // A leaf's value is the number of its estimation rows.
        let (trees, members): (Vec<TreeModel>, Vec<LeafRows>) = grown
            .into_iter()
            .flatten()
            .map(|(mut t, m)| {
                t.n_outputs = 1;
                t.leaf_values = (0..m.n_leaves()).map(|l| m.leaf(l).len() as f64).collect();
                (TreeModel::Standard(t), m)
            })
            .unzip();
        ensure_data!(!trees.is_empty(), "no tree could be grown");
        Self::from_parts(
            ds.specs(),
            trees,
            members,
            y.to_vec(),
            event,
            sample_weight.map(<[f64]>::to_vec).unwrap_or_default(),
            cfg.prediction,
        )
    }

    /// Rebuild a model from its parts (deserialization), checking their shapes.
    pub fn from_parts(
        specs: Vec<FeatureSpec>,
        trees: Vec<TreeModel>,
        members: Vec<LeafRows>,
        duration: Vec<f64>,
        event: Vec<bool>,
        weight: Vec<f64>,
        prediction: SurvivalEstimator,
    ) -> Result<Self> {
        let bad = |what: &str| BambooForestError::Format(format!("survival forest: {what}"));
        let n = duration.len();
        if trees.is_empty() || trees.len() != members.len() {
            return Err(bad("one leaf table per tree"));
        }
        if event.len() != n || !(weight.is_empty() || weight.len() == n) {
            return Err(bad("training values"));
        }
        for (t, m) in trees.iter().zip(&members) {
            if m.n_leaves() != t.n_leaves() || m.rows.iter().any(|&r| r as usize >= n) {
                return Err(bad("leaf rows"));
            }
        }
        let mut times: Vec<f64> = duration
            .iter()
            .zip(&event)
            .filter(|&(_, &e)| e)
            .map(|(&t, _)| t)
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let slot = duration
            .iter()
            .map(|&t| {
                times
                    .partition_point(|&g| g <= t)
                    .checked_sub(1)
                    .map_or(u32::MAX, |k| k as u32)
            })
            .collect();
        let feature_importances = super::gain_importances(&trees, specs.len());
        Ok(Self {
            specs,
            trees,
            members,
            times,
            duration,
            event,
            weight,
            prediction,
            feature_importances,
            slot,
        })
    }

    /// Survival probabilities at the training event times for row `row`.
    fn curve(
        &self,
        ds: &Dataset<'_>,
        row: usize,
        d: &mut Vec<f64>,
        exit: &mut Vec<f64>,
    ) -> Vec<f64> {
        let t = self.times.len();
        d.clear();
        d.resize(t, 0.0);
        exit.clear();
        exit.resize(t, 0.0);
        for (tree, members) in self.trees.iter().zip(&self.members) {
            let rows = members.leaf(tree.leaf_index(ds, row));
            let total: f64 = rows.iter().map(|&r| self.omega(r as usize)).sum();
            if total <= 0.0 {
                continue;
            }
            for &r in rows {
                let r = r as usize;
                let k = self.slot[r];
                if k == u32::MAX {
                    continue;
                }
                let a = self.omega(r) / total;
                exit[k as usize] += a;
                if self.event[r] {
                    d[k as usize] += a;
                }
            }
        }
        let mut at_risk: f64 = exit.iter().sum();
        let mut out = Vec::with_capacity(t);
        let (mut s, mut h) = (1.0, 0.0);
        for k in 0..t {
            if at_risk > 0.0 && d[k] > 0.0 {
                match self.prediction {
                    SurvivalEstimator::KaplanMeier => s *= (1.0 - d[k] / at_risk).max(0.0),
                    SurvivalEstimator::NelsonAalen => {
                        h += d[k] / at_risk;
                        s = (-h).exp();
                    }
                }
            }
            out.push(s);
            at_risk -= exit[k];
        }
        out
    }

    #[inline]
    fn omega(&self, r: usize) -> f64 {
        if self.weight.is_empty() {
            1.0
        } else {
            self.weight[r]
        }
    }

    /// Survival probabilities `S(t | x)` at `times` (the training event times
    /// when `None`): row-major `n x len(times)`.
    pub fn survival(
        &self,
        ds: &Dataset<'_>,
        times: Option<&[f64]>,
        n_jobs: i32,
    ) -> Result<(Vec<f64>, usize)> {
        self.curves(ds, times, n_jobs, |s| s)
    }

    /// Cumulative hazards `-ln S(t | x)` at `times`.
    pub fn cumulative_hazard(
        &self,
        ds: &Dataset<'_>,
        times: Option<&[f64]>,
        n_jobs: i32,
    ) -> Result<(Vec<f64>, usize)> {
        self.curves(ds, times, n_jobs, |s| -s.ln())
    }

    fn curves(
        &self,
        ds: &Dataset<'_>,
        times: Option<&[f64]>,
        n_jobs: i32,
        map: impl Fn(f64) -> f64 + Sync,
    ) -> Result<(Vec<f64>, usize)> {
        ds.check_schema(&self.specs)?;
        if let Some(ts) = times {
            ensure_data!(ts.iter().all(|t| !t.is_nan()), "times must not be NaN");
        }
        let grid: Vec<usize> = match times {
            // Index + 1 of the last event time at most t (0: before the first).
            Some(ts) => ts
                .iter()
                .map(|&t| self.times.partition_point(|&g| g <= t))
                .collect(),
            None => (1..=self.times.len()).collect(),
        };
        let threads = parallel::resolve_threads(n_jobs);
        let rows = parallel::map_indexed(ds.n_rows(), threads, |i| {
            let (mut d, mut e) = (Vec::new(), Vec::new());
            let s = self.curve(ds, i, &mut d, &mut e);
            grid.iter()
                .map(|&k| map(if k == 0 { 1.0 } else { s[k - 1] }))
                .collect::<Vec<f64>>()
        });
        Ok((rows.concat(), grid.len()))
    }

    /// Restricted mean survival time up to the last training event time:
    /// `∫_0^h S(t | x) dt`.
    pub fn restricted_mean(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let threads = parallel::resolve_threads(n_jobs);
        Ok(parallel::map_indexed(ds.n_rows(), threads, |i| {
            let (mut d, mut e) = (Vec::new(), Vec::new());
            let s = self.curve(ds, i, &mut d, &mut e);
            let (mut area, mut prev_t, mut prev_s) = (0.0, 0.0, 1.0);
            for (&t, &sk) in self.times.iter().zip(&s) {
                area += prev_s * (t - prev_t);
                prev_t = t;
                prev_s = sk;
            }
            area
        }))
    }

    /// Leaf index of every row in every tree (`n x n_trees`).
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        Ok(super::leaf_indices(&self.trees, ds, n_jobs))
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

    /// Exponential durations with rate `exp(x0)`, independent exponential
    /// censoring of rate 0.3; x1 is noise.
    fn simulate(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let x0: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let (mut y, mut up) = (Vec::new(), Vec::new());
        for &x in &x0 {
            let t = -rng.next_f64().max(1e-12).ln() / x.exp();
            let c = -rng.next_f64().max(1e-12).ln() / 0.3;
            if t <= c {
                y.push(t);
                up.push(t);
            } else {
                y.push(c);
                up.push(f64::INFINITY);
            }
        }
        (vec![x0, x1], y, up)
    }

    fn small() -> SurvivalConfig {
        // Every feature per node: with two features, one of them noise, sqrt(p)
        // would split on the noise half the time.
        SurvivalConfig {
            n_trees: 200,
            max_features: MaxFeatures::All,
            ..SurvivalConfig::default()
        }
    }

    #[test]
    fn curves_follow_the_true_survival() {
        let (cols, y, up) = simulate(2000, 1);
        let ds = dataset(&cols);
        let m = SurvivalForest::fit(&ds, &y, Some(&up), None, &small()).unwrap();
        // The curves averaged over the noise feature x1, at x0 = -0.7 and 0.7:
        // a single point sees a small neighbourhood, whose sample noise is large.
        let x1: Vec<f64> = (0..9).map(|k| -0.8 + 0.2 * k as f64).collect();
        let times = [0.5, 1.0, 2.0];
        for x in [-0.7f64, 0.7] {
            let probe_cols = [vec![x; x1.len()], x1.clone()];
            let probe = dataset(&probe_cols);
            let (s, k) = m.survival(&probe, Some(&times), -1).unwrap();
            assert_eq!(k, 3);
            for (j, t) in times.iter().enumerate() {
                let got = (0..x1.len()).map(|r| s[r * 3 + j]).sum::<f64>() / x1.len() as f64;
                let truth = (-x.exp() * t).exp();
                assert!(
                    (got - truth).abs() < 0.08,
                    "S({t} | {x}) = {got}, truth {truth}"
                );
            }
        }
        let grid_cols = [vec![-0.7, 0.7], vec![0.0, 0.0]];
        let grid = dataset(&grid_cols);
        let (s, _) = m.survival(&grid, Some(&times), -1).unwrap();
        // Curves decrease, the hazard is -ln S, and higher risk lives shorter.
        let (full, t) = m.survival(&grid, None, 1).unwrap();
        assert_eq!(t, m.times.len());
        assert!(full[..t].windows(2).all(|w| w[1] <= w[0]));
        let (h, _) = m.cumulative_hazard(&grid, Some(&times), 1).unwrap();
        assert!((h[0] + s[0].ln()).abs() < 1e-12);
        let rmst = m.restricted_mean(&grid, 1).unwrap();
        assert!(rmst[0] > rmst[1]);
        assert!(m.feature_importances[0] > m.feature_importances[1]);
        // Before the first event the curve is one.
        let (s0, _) = m.survival(&grid, Some(&[0.0]), 1).unwrap();
        assert!(s0.iter().all(|&v| v == 1.0 || v > 0.99));
    }

    #[test]
    fn nelson_aalen_and_threads() {
        let (cols, y, up) = simulate(400, 2);
        let ds = dataset(&cols);
        let a = SurvivalForest::fit(
            &ds,
            &y,
            Some(&up),
            None,
            &SurvivalConfig {
                n_jobs: 1,
                ..small()
            },
        )
        .unwrap();
        let b = SurvivalForest::fit(
            &ds,
            &y,
            Some(&up),
            None,
            &SurvivalConfig {
                n_jobs: 4,
                ..small()
            },
        )
        .unwrap();
        assert_eq!(a, b);
        let na = SurvivalForest::fit(
            &ds,
            &y,
            Some(&up),
            None,
            &SurvivalConfig {
                prediction: SurvivalEstimator::NelsonAalen,
                ..small()
            },
        )
        .unwrap();
        let (sa, _) = a.survival(&ds, Some(&[1.0]), 1).unwrap();
        let (sn, _) = na.survival(&ds, Some(&[1.0]), 1).unwrap();
        // exp(-H) is at least the product-limit estimate.
        assert!(sa.iter().zip(&sn).all(|(k, e)| e + 1e-12 >= *k));
    }

    #[test]
    fn validates_inputs() {
        let (cols, y, up) = simulate(200, 3);
        let ds = dataset(&cols);
        let mut neg = y.clone();
        neg[0] = -1.0;
        assert!(SurvivalForest::fit(&ds, &neg, Some(&up), None, &small()).is_err());
        let mut interval = up.clone();
        interval[0] = y[0] + 1.0;
        assert!(SurvivalForest::fit(&ds, &y, Some(&interval), None, &small()).is_err());
        let none = vec![f64::INFINITY; y.len()];
        assert!(SurvivalForest::fit(&ds, &y, Some(&none), None, &small()).is_err());
        assert!(SurvivalEstimator::parse("cox").is_err());
    }
}
