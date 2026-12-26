//! Evaluation metrics and early stopping.
//!
//! Metrics take targets `y`, transformed predictions `pred` (row-major `n x k`)
//! and optional sample weights. Ranking metrics ([`Metric::is_ranking`]) score
//! the rows of each query group and average over groups
//! ([`Metric::evaluate_ranking`]).

use std::sync::Arc;

use crate::error::{BambooForestError, Result, ensure_data};
use crate::objective::rank::{Groups, discount, gain, sort_desc};

/// What a boosting model recorded at each iteration: its loss (the loss's
/// natural metric, [`crate::objective::Loss::default_metric`]) on the training
/// rows and on the eval set, and the eval metrics on the eval set (the first
/// one's values are also the model's `eval_history`). Empty for models saved
/// before format 11.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainingLog {
    pub loss: String,
    pub loss_higher_is_better: bool,
    pub train_loss: Vec<f64>,
    pub eval_loss: Vec<f64>,
    /// Eval metrics in the order given, the first one choosing the best
    /// iteration; their values are empty without an eval set.
    pub metrics: Vec<MetricLog>,
}

/// An eval metric's name ([`Metric::label`]), direction and values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetricLog {
    pub name: String,
    pub higher_is_better: bool,
    pub values: Vec<f64>,
}

impl TrainingLog {
    /// Log of `metrics` with no value yet.
    pub fn for_metrics(loss: Metric, metrics: &[Metric]) -> Self {
        Self {
            loss: loss.label(),
            loss_higher_is_better: loss.higher_is_better(),
            metrics: metrics
                .iter()
                .map(|m| MetricLog {
                    name: m.label(),
                    higher_is_better: m.higher_is_better(),
                    values: Vec::new(),
                })
                .collect(),
            ..Self::default()
        }
    }
}

/// An evaluation metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metric {
    Rmse,
    Mae,
    R2,
    Huber {
        delta: f64,
    },
    Pinball {
        alpha: f64,
    },
    PoissonDeviance,
    GammaDeviance,
    TweedieDeviance {
        power: f64,
    },
    LogLoss,
    MultiLogLoss,
    Accuracy,
    Auc,
    /// NDCG over the first `top` rows of each group (exponential or linear gains).
    Ndcg {
        top: Option<usize>,
        exp_gain: bool,
    },
    /// Mean average precision (relevant: label > 0), cut at `top`.
    Map {
        top: Option<usize>,
    },
    /// Mean reciprocal rank of the first relevant row within `top`.
    Mrr {
        top: Option<usize>,
    },
    /// Expected reciprocal rank (Chapelle et al. 2009) within `top`.
    Err {
        top: Option<usize>,
    },
    /// Relevant rows among the first `top`, over `min(top, group size)`.
    Precision {
        top: usize,
    },
    /// Relevant rows among the first `top`, over the relevant rows.
    Recall {
        top: usize,
    },
    /// Fraction of pairs of a group with different labels ranked in order.
    QueryAuc,
}

impl Metric {
    /// Parse a metric name. Metrics with a parameter take it after a colon:
    /// `pinball:0.9` (quantile level), `huber:1.0` (threshold),
    /// `tweedie_deviance:1.5` (power).
    pub fn parse(name: &str) -> Result<Self> {
        if let Some(m) = Self::parse_ranking(name)? {
            return Ok(m);
        }
        if let Some(m) = Self::parse_with_parameter(name)? {
            return Ok(m);
        }
        Ok(match name {
            "rmse" => Self::Rmse,
            "mae" => Self::Mae,
            "r2" => Self::R2,
            "poisson_deviance" => Self::PoissonDeviance,
            "gamma_deviance" => Self::GammaDeviance,
            "log_loss" | "logloss" => Self::LogLoss,
            "multi_log_loss" => Self::MultiLogLoss,
            "accuracy" => Self::Accuracy,
            "auc" => Self::Auc,
            _ => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "unknown metric '{name}'"
                )));
            }
        })
    }

    /// Parse `name` against a loss whose natural metric is `natural`: a metric
    /// with a parameter named without it (`pinball`) takes the loss's
    /// parameter when it is the loss's metric.
    pub fn parse_for(name: &str, natural: Self) -> Result<Self> {
        let bare = matches!(
            natural,
            Self::Pinball { .. } | Self::Huber { .. } | Self::TweedieDeviance { .. }
        ) && name == natural.name();
        if bare { Ok(natural) } else { Self::parse(name) }
    }

    /// `pinball`, `huber` or `tweedie_deviance` with or without `:parameter`;
    /// `None` for other names.
    fn parse_with_parameter(name: &str) -> Result<Option<Self>> {
        let (base, param) = match name.split_once(':') {
            Some((b, v)) => (b, Some(v)),
            None => (name, None),
        };
        let example = match base {
            "pinball" => "pinball:0.9",
            "huber" => "huber:1.0",
            "tweedie_deviance" => "tweedie_deviance:1.5",
            _ if param.is_some() => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "metric '{name}': only pinball, huber and tweedie_deviance take a \
                     parameter after ':'"
                )));
            }
            _ => return Ok(None),
        };
        let Some(v) = param else {
            return Err(BambooForestError::InvalidParameter(format!(
                "metric '{base}' needs its parameter, e.g. '{example}' (without it, only \
                 as the eval metric of the matching loss)"
            )));
        };
        let value: f64 = v.trim().parse().map_err(|_| {
            BambooForestError::InvalidParameter(format!(
                "metric '{name}': '{v}' is not a number (e.g. '{example}')"
            ))
        })?;
        let (ok, range, m) = match base {
            "pinball" => (
                value > 0.0 && value < 1.0,
                "in (0, 1)",
                Self::Pinball { alpha: value },
            ),
            "huber" => (value > 0.0, "> 0", Self::Huber { delta: value }),
            _ => (
                value > 1.0 && value < 2.0,
                "in (1, 2)",
                Self::TweedieDeviance { power: value },
            ),
        };
        if !ok {
            return Err(BambooForestError::InvalidParameter(format!(
                "metric '{name}': the parameter must be {range}"
            )));
        }
        Ok(Some(m))
    }

    /// Parse a ranking metric (`name` or `name@k`); `None` for other names.
    fn parse_ranking(name: &str) -> Result<Option<Self>> {
        let (base, top) = match name.split_once('@') {
            None => (name, None),
            Some((b, k)) => match k.parse::<usize>() {
                Ok(k) if k >= 1 => (b, Some(k)),
                _ => {
                    return Err(BambooForestError::InvalidParameter(format!(
                        "metric '{name}': the cut-off after '@' must be a positive integer"
                    )));
                }
            },
        };
        let need_top = |what: &str| {
            top.ok_or_else(|| {
                BambooForestError::InvalidParameter(format!(
                    "metric '{what}' needs a cut-off, e.g. '{what}@10'"
                ))
            })
        };
        Ok(Some(match base {
            "ndcg" => Self::Ndcg {
                top,
                exp_gain: true,
            },
            "ndcg_linear" => Self::Ndcg {
                top,
                exp_gain: false,
            },
            "map" => Self::Map { top },
            "mrr" => Self::Mrr { top },
            "err" => Self::Err { top },
            "precision" => Self::Precision {
                top: need_top(base)?,
            },
            "recall" => Self::Recall {
                top: need_top(base)?,
            },
            "query_auc" if top.is_none() => Self::QueryAuc,
            _ if top.is_some() => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "unknown ranking metric '{name}'"
                )));
            }
            _ => return Ok(None),
        }))
    }

    /// True for metrics computed per query group.
    pub fn is_ranking(&self) -> bool {
        matches!(
            self,
            Self::Ndcg { .. }
                | Self::Map { .. }
                | Self::Mrr { .. }
                | Self::Err { .. }
                | Self::Precision { .. }
                | Self::Recall { .. }
                | Self::QueryAuc
        )
    }

    /// Canonical name (without the cut-off).
    pub fn name(&self) -> &'static str {
        match self {
            Self::Rmse => "rmse",
            Self::Mae => "mae",
            Self::R2 => "r2",
            Self::Huber { .. } => "huber",
            Self::Pinball { .. } => "pinball",
            Self::PoissonDeviance => "poisson_deviance",
            Self::GammaDeviance => "gamma_deviance",
            Self::TweedieDeviance { .. } => "tweedie_deviance",
            Self::LogLoss => "log_loss",
            Self::MultiLogLoss => "multi_log_loss",
            Self::Accuracy => "accuracy",
            Self::Auc => "auc",
            Self::Ndcg { exp_gain: true, .. } => "ndcg",
            Self::Ndcg {
                exp_gain: false, ..
            } => "ndcg_linear",
            Self::Map { .. } => "map",
            Self::Mrr { .. } => "mrr",
            Self::Err { .. } => "err",
            Self::Precision { .. } => "precision",
            Self::Recall { .. } => "recall",
            Self::QueryAuc => "query_auc",
        }
    }

    /// True if larger values are better.
    pub fn higher_is_better(&self) -> bool {
        matches!(self, Self::R2 | Self::Accuracy | Self::Auc) || self.is_ranking()
    }

    /// Name with its cut-off (`ndcg@10`) or parameter (`pinball:0.9`), as
    /// [`Self::parse`] reads it.
    pub fn label(&self) -> String {
        match *self {
            Self::Pinball { alpha: v }
            | Self::Huber { delta: v }
            | Self::TweedieDeviance { power: v } => return format!("{}:{v:?}", self.name()),
            _ => {}
        }
        let top = match *self {
            Self::Ndcg { top, .. } | Self::Map { top } | Self::Mrr { top } | Self::Err { top } => {
                top
            }
            Self::Precision { top } | Self::Recall { top } => Some(top),
            _ => None,
        };
        match top {
            Some(t) => format!("{}@{t}", self.name()),
            None => self.name().to_string(),
        }
    }

    /// Evaluate the metric (a ranking metric treats every row as one group).
    pub fn evaluate(&self, y: &[f64], pred: &[f64], k: usize, w: Option<&[f64]>) -> f64 {
        if self.is_ranking() {
            let max = y.iter().copied().fold(0.0, f64::max);
            return self.group_value(y, pred, max).unwrap_or(f64::NAN);
        }
        let n = y.len();
        let wt = |i: usize| w.map_or(1.0, |w| w[i]);
        let sw: f64 = (0..n).map(wt).sum::<f64>().max(f64::MIN_POSITIVE);
        let mean_of = |f: &dyn Fn(usize) -> f64| (0..n).map(|i| wt(i) * f(i)).sum::<f64>() / sw;
        match *self {
            Self::Rmse => mean_of(&|i| self.row_value(y, pred, k, i)).sqrt(),
            Self::R2 => {
                let ybar = mean_of(&|i| y[i]);
                let ss_res = mean_of(&|i| (y[i] - pred[i]).powi(2));
                let ss_tot = mean_of(&|i| (y[i] - ybar).powi(2));
                if ss_tot > 0.0 {
                    1.0 - ss_res / ss_tot
                } else {
                    0.0
                }
            }
            Self::Auc => auc(y, pred, k, w),
            _ => mean_of(&|i| self.row_value(y, pred, k, i)),
        }
    }

    /// Value of row `i` for metrics that are a weighted mean over the rows (the
    /// squared error for RMSE, before the root).
    fn row_value(&self, y: &[f64], pred: &[f64], k: usize, i: usize) -> f64 {
        const EPS: f64 = 1e-15;
        match *self {
            Self::Rmse => (y[i] - pred[i]).powi(2),
            Self::Mae => (y[i] - pred[i]).abs(),
            Self::Huber { delta } => {
                let r = (y[i] - pred[i]).abs();
                if r <= delta {
                    0.5 * r * r
                } else {
                    delta * (r - 0.5 * delta)
                }
            }
            Self::Pinball { alpha } => {
                let r = y[i] - pred[i];
                if r >= 0.0 {
                    alpha * r
                } else {
                    (alpha - 1.0) * r
                }
            }
            Self::PoissonDeviance => {
                let (yi, mu) = (y[i], pred[i].max(EPS));
                let t = if yi > 0.0 { yi * (yi / mu).ln() } else { 0.0 };
                2.0 * (t - (yi - mu))
            }
            Self::GammaDeviance => {
                let (yi, mu) = (y[i].max(EPS), pred[i].max(EPS));
                2.0 * ((mu / yi).ln() + yi / mu - 1.0)
            }
            Self::TweedieDeviance { power: p } => {
                let (yi, mu) = (y[i], pred[i].max(EPS));
                let a = if yi > 0.0 {
                    yi.powf(2.0 - p) / ((1.0 - p) * (2.0 - p))
                } else {
                    0.0
                };
                2.0 * (a - yi * mu.powf(1.0 - p) / (1.0 - p) + mu.powf(2.0 - p) / (2.0 - p))
            }
            Self::LogLoss => {
                let p = pred[i].clamp(EPS, 1.0 - EPS);
                -(y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln())
            }
            Self::MultiLogLoss => -(pred[i * k + y[i] as usize].clamp(EPS, 1.0)).ln(),
            Self::Accuracy => {
                let label = if k == 1 {
                    if pred[i] >= 0.5 { 1 } else { 0 }
                } else {
                    argmax(&pred[i * k..(i + 1) * k])
                };
                if label == y[i] as usize { 1.0 } else { 0.0 }
            }
            _ => unreachable!("not a mean over rows"),
        }
    }

    /// The metric as a numerator and a denominator that add up over disjoint
    /// sets of rows (groups for ranking metrics), so workers holding parts of
    /// the data can sum them before [`Metric::finish`]: the weighted sum of
    /// the row (group) values and the total weight. `None` for metrics that are
    /// not such means (R², AUC).
    pub fn parts(
        &self,
        y: &[f64],
        pred: &[f64],
        k: usize,
        w: Option<&[f64]>,
        groups: Option<&Groups>,
    ) -> Option<[f64; 2]> {
        if self.is_ranking() {
            return groups.map(|g| self.ranking_parts(y, pred, g));
        }
        if matches!(self, Self::R2 | Self::Auc) {
            return None;
        }
        let (mut total, mut weight) = (0.0, 0.0);
        for i in 0..y.len() {
            let wi = w.map_or(1.0, |w| w[i]);
            total += wi * self.row_value(y, pred, k, i);
            weight += wi;
        }
        Some([total, weight])
    }

    /// The metric from summed [`Metric::parts`] (NaN without weight).
    pub fn finish(&self, [total, weight]: [f64; 2]) -> f64 {
        if weight <= 0.0 {
            return f64::NAN;
        }
        let mean = total / weight;
        if matches!(self, Self::Rmse) {
            mean.sqrt()
        } else {
            mean
        }
    }

    /// Evaluate a ranking metric: the weighted mean over `groups` (group
    /// weights) of its value on each group, rows ranked by `pred` descending,
    /// ties broken against the more relevant row. Groups where the metric is
    /// undefined (recall and query AUC without two labels) are left out; NDCG
    /// and MAP score 1 for a group without relevant rows (any order is ideal).
    pub fn evaluate_ranking(&self, y: &[f64], pred: &[f64], groups: &Groups) -> f64 {
        let [total, weight] = self.ranking_parts(y, pred, groups);
        if weight > 0.0 {
            total / weight
        } else {
            f64::NAN
        }
    }

    /// Weighted sum of a ranking metric over `groups` and the total weight of
    /// the groups where it is defined.
    fn ranking_parts(&self, y: &[f64], pred: &[f64], groups: &Groups) -> [f64; 2] {
        let max = y.iter().copied().fold(0.0, f64::max);
        let (mut total, mut weight) = (0.0, 0.0);
        let (mut yg, mut pg) = (Vec::new(), Vec::new());
        for g in 0..groups.len() {
            let rows = groups.rows(g);
            yg.clear();
            yg.extend(rows.iter().map(|&r| y[r as usize]));
            pg.clear();
            pg.extend(rows.iter().map(|&r| pred[r as usize]));
            if let Some(v) = self.group_value(&yg, &pg, max) {
                let w = groups.weight(g);
                total += w * v;
                weight += w;
            }
        }
        [total, weight]
    }

    /// Value of a ranking metric on one group (`max`: largest label overall,
    /// for ERR's grades).
    fn group_value(&self, y: &[f64], pred: &[f64], max: f64) -> Option<f64> {
        let m = y.len();
        if m == 0 {
            return None;
        }
        let mut order = Vec::new();
        sort_desc(pred, Some(y), &mut order);
        let cut = |top: Option<usize>| top.unwrap_or(m).min(m);
        let relevant = y.iter().filter(|&&v| v > 0.0).count();
        Some(match *self {
            Self::Ndcg { top, exp_gain } => {
                let k = cut(top);
                let dcg: f64 = (0..k)
                    .map(|p| gain(y[order[p]], exp_gain) * discount(p))
                    .sum();
                let mut ideal = y.to_vec();
                ideal.sort_by(|a, b| b.total_cmp(a));
                let best: f64 = (0..k).map(|p| gain(ideal[p], exp_gain) * discount(p)).sum();
                if best > 0.0 { dcg / best } else { 1.0 }
            }
            Self::Map { top } => {
                let k = cut(top);
                if relevant == 0 {
                    return Some(1.0);
                }
                let (mut hits, mut acc) = (0.0, 0.0);
                for (p, &i) in order[..k].iter().enumerate() {
                    if y[i] > 0.0 {
                        hits += 1.0;
                        acc += hits / (p + 1) as f64;
                    }
                }
                acc / relevant.min(k) as f64
            }
            Self::Mrr { top } => order[..cut(top)]
                .iter()
                .position(|&i| y[i] > 0.0)
                .map_or(0.0, |p| 1.0 / (p + 1) as f64),
            Self::Err { top } => {
                let scale = max.exp2();
                let (mut err, mut stay) = (0.0, 1.0);
                for (p, &i) in order[..cut(top)].iter().enumerate() {
                    let r = (y[i].exp2() - 1.0) / scale;
                    err += stay * r / (p + 1) as f64;
                    stay *= 1.0 - r;
                }
                err
            }
            Self::Precision { top } => {
                let k = top.min(m);
                order[..k].iter().filter(|&&i| y[i] > 0.0).count() as f64 / k as f64
            }
            Self::Recall { top } => {
                if relevant == 0 {
                    return None;
                }
                let k = top.min(m);
                order[..k].iter().filter(|&&i| y[i] > 0.0).count() as f64 / relevant as f64
            }
            Self::QueryAuc => return pairwise_auc(y, pred),
            _ => unreachable!("not a ranking metric"),
        })
    }
}

/// Fraction of the pairs with different labels whose scores are in the same
/// order (ties count one half); `None` when every label is the same.
fn pairwise_auc(y: &[f64], pred: &[f64]) -> Option<f64> {
    let m = y.len();
    // Label ranks for a Fenwick tree of the rows already seen (lower scores).
    let mut labels = y.to_vec();
    labels.sort_by(f64::total_cmp);
    labels.dedup();
    if labels.len() < 2 {
        return None;
    }
    let rank = |v: f64| labels.partition_point(|&l| l < v);
    let mut idx: Vec<usize> = (0..m).collect();
    idx.sort_by(|&a, &b| pred[a].total_cmp(&pred[b]));
    let mut tree = vec![0.0f64; labels.len() + 1];
    let below = |tree: &[f64], r: usize| {
        // Rows seen with label rank < r.
        let (mut i, mut s) = (r, 0.0);
        while i > 0 {
            s += tree[i];
            i &= i - 1;
        }
        s
    };
    let (mut good, mut seen) = (0.0, 0.0);
    let mut i = 0;
    while i < m {
        let mut j = i;
        while j < m && pred[idx[j]] == pred[idx[i]] {
            j += 1;
        }
        // Pairs with a lower score: ordered when the lower row has the lower label.
        for &r in &idx[i..j] {
            let lr = rank(y[r]);
            good += below(&tree, lr);
        }
        // Ties within the block: one half per pair with different labels.
        let mut block: Vec<usize> = idx[i..j].iter().map(|&r| rank(y[r])).collect();
        block.sort_unstable();
        let (mut same, mut a) = (0.0, 0);
        while a < block.len() {
            let mut b = a;
            while b < block.len() && block[b] == block[a] {
                b += 1;
            }
            same += ((b - a) * (b - a - 1) / 2) as f64;
            a = b;
        }
        let n_block = (j - i) as f64;
        good += 0.5 * (n_block * (n_block - 1.0) / 2.0 - same);
        for &r in &idx[i..j] {
            let mut t = rank(y[r]) + 1;
            while t < tree.len() {
                tree[t] += 1.0;
                t += t & t.wrapping_neg();
            }
        }
        seen += n_block;
        i = j;
    }
    let _ = seen;
    // Pairs with different labels.
    let mut counts = vec![0.0; labels.len()];
    for &v in y {
        counts[rank(v)] += 1.0;
    }
    let mf = m as f64;
    let total = (mf * (mf - 1.0) - counts.iter().map(|c| c * (c - 1.0)).sum::<f64>()) / 2.0;
    Some(good / total)
}

/// Harrell's concordance index of right-censored durations: among the pairs
/// whose order is known (the shorter duration ends in an event; a censored row
/// tied with an event outlives it), the share where the row that failed first
/// has the higher `risk`, ties in risk counting one half. NaN without such a
/// pair. Runs in `O(n log n)`.
pub fn concordance_index(duration: &[f64], event: &[bool], risk: &[f64]) -> Result<f64> {
    let n = duration.len();
    ensure_data!(
        event.len() == n && risk.len() == n,
        "durations, events and risks must have one value per row"
    );
    ensure_data!(
        duration.iter().chain(risk).all(|v| !v.is_nan()),
        "durations and risks must not be NaN"
    );
    let mut levels: Vec<f64> = risk.to_vec();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let rank = |v: f64| levels.partition_point(|&l| l < v);
    // Fenwick tree of risk ranks over the rows already passed.
    let mut tree = vec![0.0f64; levels.len() + 1];
    let add = |tree: &mut [f64], r: usize| {
        let mut i = r + 1;
        while i < tree.len() {
            tree[i] += 1.0;
            i += i & i.wrapping_neg();
        }
    };
    let below = |tree: &[f64], r: usize| {
        // Rows with a risk rank < r.
        let (mut i, mut s) = (r, 0.0);
        while i > 0 {
            s += tree[i];
            i -= i & i.wrapping_neg();
        }
        s
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| duration[b].total_cmp(&duration[a]));
    let (mut good, mut pairs, mut passed) = (0.0, 0.0, 0.0);
    let mut start = 0;
    while start < n {
        let mut end = start;
        while end < n && duration[order[end]] == duration[order[start]] {
            end += 1;
        }
        let group = &order[start..end];
        for &j in group.iter().filter(|&&j| !event[j]) {
            add(&mut tree, rank(risk[j]));
            passed += 1.0;
        }
        for &i in group.iter().filter(|&&i| event[i]) {
            let r = rank(risk[i]);
            let lower = below(&tree, r);
            let tied = below(&tree, r + 1) - lower;
            good += lower + 0.5 * tied;
            pairs += passed;
        }
        for &i in group.iter().filter(|&&i| event[i]) {
            add(&mut tree, rank(risk[i]));
            passed += 1.0;
        }
        start = end;
    }
    Ok(if pairs > 0.0 { good / pairs } else { f64::NAN })
}

/// Index of the largest value (first on ties).
pub fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// Weighted ROC AUC for binary targets (`k == 1`, or the positive column of `k == 2`).
fn auc(y: &[f64], pred: &[f64], k: usize, w: Option<&[f64]>) -> f64 {
    let n = y.len();
    let score = |i: usize| if k == 1 { pred[i] } else { pred[i * k + 1] };
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| score(a).total_cmp(&score(b)));
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let (mut pos, mut neg, mut area) = (0.0, 0.0, 0.0);
    let mut i = 0;
    while i < n {
        let mut j = i;
        let (mut tp, mut tn) = (0.0, 0.0);
        while j < n && score(idx[j]) == score(idx[i]) {
            if y[idx[j]] > 0.5 {
                tp += wt(idx[j])
            } else {
                tn += wt(idx[j])
            }
            j += 1;
        }
        area += tp * (neg + tn / 2.0);
        pos += tp;
        neg += tn;
        i = j;
    }
    if pos == 0.0 || neg == 0.0 {
        0.5
    } else {
        area / (pos * neg)
    }
}

/// Patience-based early stopping on a metric sequence.
#[derive(Debug, Clone)]
pub struct EarlyStopping {
    pub patience: usize,
    pub tolerance: f64,
    pub higher_is_better: bool,
    pub best_score: f64,
    pub best_iteration: usize,
}

impl EarlyStopping {
    /// New tracker.
    pub fn new(patience: usize, tolerance: f64, higher_is_better: bool) -> Self {
        let best_score = if higher_is_better {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        Self {
            patience,
            tolerance,
            higher_is_better,
            best_score,
            best_iteration: 0,
        }
    }

    /// Record the score of `iteration`; returns `true` when training should stop.
    pub fn update(&mut self, iteration: usize, score: f64) -> bool {
        let improved = if self.higher_is_better {
            score > self.best_score + self.tolerance
        } else {
            score < self.best_score - self.tolerance
        };
        if improved {
            self.best_score = score;
            self.best_iteration = iteration;
        }
        iteration >= self.best_iteration + self.patience
    }
}

/// When early stopping watches several metrics, the stale ones (no
/// improvement for `patience` iterations) that stop training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StopRule {
    /// The first metric is stale (the others are only recorded).
    #[default]
    First,
    /// Any metric is stale.
    Any,
    /// Every metric is stale.
    All,
}

impl StopRule {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "first" => Ok(Self::First),
            "any" => Ok(Self::Any),
            "all" => Ok(Self::All),
            other => Err(BambooForestError::InvalidParameter(format!(
                "early_stopping_rule must be 'first', 'any' or 'all', got '{other}'"
            ))),
        }
    }
}

/// Early stopping on several metrics: a tracker per metric, combined by a
/// [`StopRule`]. The best iteration is the first metric's.
#[derive(Debug, Clone)]
pub struct Stopper {
    trackers: Vec<EarlyStopping>,
    rule: StopRule,
}

impl Stopper {
    /// `tolerances` has one value for every metric, or one for all.
    pub fn new(
        patience: usize,
        tolerances: &[f64],
        metrics: &[Metric],
        rule: StopRule,
    ) -> Result<Self> {
        ensure_tolerances(tolerances, metrics.len())?;
        Ok(Self {
            trackers: metrics
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let tol = tolerances[if tolerances.len() == 1 { 0 } else { i }];
                    EarlyStopping::new(patience, tol, m.higher_is_better())
                })
                .collect(),
            rule,
        })
    }

    /// Record the metrics' scores of `iteration`; `true` when training should stop.
    pub fn update(&mut self, iteration: usize, scores: &[f64]) -> bool {
        let stale: Vec<bool> = self
            .trackers
            .iter_mut()
            .zip(scores)
            .map(|(t, &s)| t.update(iteration, s))
            .collect();
        match self.rule {
            StopRule::First => stale[0],
            StopRule::Any => stale.iter().any(|&s| s),
            StopRule::All => stale.iter().all(|&s| s),
        }
    }

    /// Best iteration of the first metric so far.
    pub fn best_iteration(&self) -> usize {
        self.trackers[0].best_iteration
    }
}

/// Check early stopping tolerances: finite, non-negative, one for every
/// metric or one for all.
pub fn ensure_tolerances(tolerances: &[f64], n_metrics: usize) -> Result<()> {
    if tolerances.iter().any(|t| !(t.is_finite() && *t >= 0.0)) {
        return Err(BambooForestError::InvalidParameter(format!(
            "tolerance must be finite and >= 0, got {tolerances:?}"
        )));
    }
    if tolerances.len() != 1 && tolerances.len() != n_metrics {
        return Err(BambooForestError::InvalidParameter(format!(
            "tolerance has {} values for {n_metrics} eval metrics: give one, or one per metric",
            tolerances.len()
        )));
    }
    Ok(())
}

/// What a training loop reports to a [`StopHook`] after each iteration.
#[derive(Debug, Clone, Copy)]
pub struct Progress<'a> {
    /// Iteration just finished (the index of its tree, from 0).
    pub iteration: usize,
    /// Loss on the training rows.
    pub train_loss: f64,
    /// Loss on the eval set (`None` without one).
    pub eval_loss: Option<f64>,
    /// Eval metrics on the eval set, in the log's order (empty without one).
    pub eval_metrics: &'a [f64],
    /// Best iteration of the first eval metric so far (`None` without an eval set).
    pub best_iteration: Option<usize>,
    /// The log so far (names, and the values up to this iteration).
    pub log: &'a TrainingLog,
}

/// Signature of a [`StopHook`].
pub type StopFn = dyn Fn(&Progress<'_>) -> Result<Option<usize>> + Send + Sync;

/// A user's early stopping rule, called after each iteration: `Ok(None)`
/// continues, `Ok(Some(b))` stops and keeps the trees up to iteration `b`
/// (at most the current one), an error ends the fit with it.
#[derive(Clone)]
pub struct StopHook(pub Arc<StopFn>);

impl std::fmt::Debug for StopHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StopHook")
    }
}

impl PartialEq for StopHook {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl StopHook {
    /// Call the hook; checks that a returned iteration is at most the current one.
    pub fn call(&self, p: &Progress<'_>) -> Result<Option<usize>> {
        let out = (self.0)(p)?;
        if let Some(b) = out
            && b > p.iteration
        {
            return Err(BambooForestError::InvalidParameter(format!(
                "early_stopping returned iteration {b} after iteration {} (it must keep \
                 trees already grown)",
                p.iteration
            )));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concordance_counts_comparable_pairs() {
        // Brute force on small random data with ties.
        let mut rng = crate::rng::Rng::new(5);
        for _ in 0..20 {
            let n = 30;
            let d: Vec<f64> = (0..n).map(|_| rng.below(8) as f64).collect();
            let e: Vec<bool> = (0..n).map(|_| rng.next_f64() < 0.6).collect();
            let r: Vec<f64> = (0..n).map(|_| rng.below(5) as f64).collect();
            let (mut good, mut pairs) = (0.0, 0.0);
            for i in 0..n {
                for j in 0..n {
                    let known = e[i] && (d[i] < d[j] || (d[i] == d[j] && !e[j]));
                    if known {
                        pairs += 1.0;
                        good += if r[i] > r[j] {
                            1.0
                        } else if r[i] == r[j] {
                            0.5
                        } else {
                            0.0
                        };
                    }
                }
            }
            let c = concordance_index(&d, &e, &r).unwrap();
            assert!((c - good / pairs).abs() < 1e-12, "{c} vs {}", good / pairs);
        }
        assert!(concordance_index(&[1.0], &[true], &[0.0]).unwrap().is_nan());
        assert!(concordance_index(&[1.0, 2.0], &[true], &[0.0, 1.0]).is_err());
    }

    #[test]
    fn auc_perfect_and_random() {
        let y = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(
            Metric::Auc.evaluate(&y, &[0.1, 0.2, 0.8, 0.9], 1, None),
            1.0
        );
        assert_eq!(Metric::Auc.evaluate(&y, &[0.5; 4], 1, None), 0.5);
    }

    #[test]
    fn ranking_metrics() {
        let y = [3.0, 2.0, 0.0, 1.0];
        let ideal = [4.0, 3.0, 1.0, 2.0];
        for name in ["ndcg", "ndcg@2", "ndcg_linear", "map", "mrr", "query_auc"] {
            let m = Metric::parse(name).unwrap();
            assert!(
                (m.evaluate(&y, &ideal, 1, None) - 1.0).abs() < 1e-12,
                "{name}"
            );
        }
        let worst = [1.0, 2.0, 4.0, 3.0];
        assert_eq!(Metric::QueryAuc.evaluate(&y, &worst, 1, None), 0.0);
        assert_eq!(Metric::Mrr { top: None }.evaluate(&y, &worst, 1, None), 0.5);
        // Constant scores rank the less relevant rows first.
        assert_eq!(Metric::QueryAuc.evaluate(&y, &[0.0; 4], 1, None), 0.5);
        let nd = Metric::Ndcg {
            top: None,
            exp_gain: true,
        };
        assert!(nd.evaluate(&y, &[0.0; 4], 1, None) < 0.7);
        // Pairwise AUC equals the brute-force count, ties included.
        let y = [0.0, 1.0, 2.0, 1.0, 0.0, 2.0];
        let p = [0.3, 0.3, 0.9, 0.1, 0.5, 0.5];
        let (mut good, mut total) = (0.0, 0.0);
        for i in 0..6 {
            for j in 0..6 {
                if y[i] > y[j] {
                    total += 1.0;
                    good += if p[i] > p[j] {
                        1.0
                    } else if p[i] == p[j] {
                        0.5
                    } else {
                        0.0
                    };
                }
            }
        }
        assert!((Metric::QueryAuc.evaluate(&y, &p, 1, None) - good / total).abs() < 1e-12);
        // Groups: weighted mean, groups without relevant rows score 1 for NDCG.
        let ids = [0u64, 0, 1, 1];
        let gr = Groups::new(&ids, None, Some(&[1.0, 1.0, 3.0, 3.0])).unwrap();
        let v = nd.evaluate_ranking(&[1.0, 0.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0], &gr);
        let first = (1.0 / 3f64.log2()) / 1.0;
        assert!((v - (first + 3.0) / 4.0).abs() < 1e-12);
        assert!(Metric::parse("precision").is_err());
        assert!(Metric::parse("ndcg@0").is_err());
        assert_eq!(
            Metric::parse("map@5").unwrap(),
            Metric::Map { top: Some(5) }
        );
    }

    #[test]
    fn early_stopping_patience() {
        let mut es = EarlyStopping::new(2, 0.0, false);
        assert!(!es.update(0, 1.0));
        assert!(!es.update(1, 0.5));
        assert!(!es.update(2, 0.6));
        assert!(es.update(3, 0.7));
        assert_eq!(es.best_iteration, 1);
    }

    #[test]
    fn parts_add_up_over_rows_and_give_the_metric() {
        let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
        let p = [0.2, 0.7, 0.9, 0.4, 0.6, 0.1];
        let w = [1.0, 2.0, 0.5, 1.0, 3.0, 1.5];
        for m in [
            Metric::Rmse,
            Metric::Mae,
            Metric::LogLoss,
            Metric::Huber { delta: 0.3 },
            Metric::Pinball { alpha: 0.8 },
            Metric::Accuracy,
        ] {
            let whole = m.parts(&y, &p, 1, Some(&w), None).unwrap();
            let a = m.parts(&y[..2], &p[..2], 1, Some(&w[..2]), None).unwrap();
            let b = m.parts(&y[2..], &p[2..], 1, Some(&w[2..]), None).unwrap();
            assert!((whole[0] - a[0] - b[0]).abs() < 1e-12 && whole[1] == a[1] + b[1]);
            let v = m.evaluate(&y, &p, 1, Some(&w));
            assert!((m.finish(whole) - v).abs() < 1e-12, "{m:?}");
        }
        assert!(Metric::Auc.parts(&y, &p, 1, None, None).is_none());
        assert!(Metric::Rmse.finish([1.0, 0.0]).is_nan());
        let ndcg = Metric::Ndcg {
            top: Some(3),
            exp_gain: true,
        };
        assert_eq!(ndcg.label(), "ndcg@3");
        assert_eq!(Metric::Precision { top: 5 }.label(), "precision@5");
        assert_eq!(Metric::LogLoss.label(), "log_loss");
        // Metrics with a parameter: read back from their label.
        for name in ["pinball:0.9", "huber:2.0", "tweedie_deviance:1.3"] {
            assert_eq!(Metric::parse(name).unwrap().label(), name);
        }
        assert_eq!(
            Metric::parse("pinball:0.25").unwrap(),
            Metric::Pinball { alpha: 0.25 }
        );
        for bad in [
            "pinball",
            "pinball:1.5",
            "pinball:x",
            "huber:0",
            "tweedie_deviance:2",
            "rmse:1",
        ] {
            assert!(Metric::parse(bad).is_err(), "{bad}");
        }
        // Without its parameter, only the loss's own metric.
        let natural = Metric::Pinball { alpha: 0.9 };
        assert_eq!(Metric::parse_for("pinball", natural).unwrap(), natural);
        assert_eq!(Metric::parse_for("mae", natural).unwrap(), Metric::Mae);
        assert!(Metric::parse_for("huber", natural).is_err());
        let groups = Groups::new(&[1, 1, 1, 2, 2, 2], None, None).unwrap();
        let parts = ndcg.parts(&y, &p, 1, None, Some(&groups)).unwrap();
        assert!((ndcg.finish(parts) - ndcg.evaluate_ranking(&y, &p, &groups)).abs() < 1e-12);
    }
}
