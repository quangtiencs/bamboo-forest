//! Evaluation metrics and early stopping.
//!
//! Metrics take targets `y`, transformed predictions `pred` (row-major `n x k`)
//! and optional sample weights. Ranking metrics ([`Metric::is_ranking`]) score
//! the rows of each query group and average over groups
//! ([`Metric::evaluate_ranking`]).

use crate::error::{BambooForestError, Result};
use crate::objective::rank::{Groups, discount, gain, sort_desc};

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
    /// Parse a metric name.
    pub fn parse(name: &str) -> Result<Self> {
        if let Some(m) = Self::parse_ranking(name)? {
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
        const EPS: f64 = 1e-15;
        match *self {
            Self::Rmse => mean_of(&|i| (y[i] - pred[i]).powi(2)).sqrt(),
            Self::Mae => mean_of(&|i| (y[i] - pred[i]).abs()),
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
            Self::Huber { delta } => mean_of(&|i| {
                let r = (y[i] - pred[i]).abs();
                if r <= delta {
                    0.5 * r * r
                } else {
                    delta * (r - 0.5 * delta)
                }
            }),
            Self::Pinball { alpha } => mean_of(&|i| {
                let r = y[i] - pred[i];
                if r >= 0.0 {
                    alpha * r
                } else {
                    (alpha - 1.0) * r
                }
            }),
            Self::PoissonDeviance => mean_of(&|i| {
                let (yi, mu) = (y[i], pred[i].max(EPS));
                let t = if yi > 0.0 { yi * (yi / mu).ln() } else { 0.0 };
                2.0 * (t - (yi - mu))
            }),
            Self::GammaDeviance => mean_of(&|i| {
                let (yi, mu) = (y[i].max(EPS), pred[i].max(EPS));
                2.0 * ((mu / yi).ln() + yi / mu - 1.0)
            }),
            Self::TweedieDeviance { power: p } => mean_of(&|i| {
                let (yi, mu) = (y[i], pred[i].max(EPS));
                let a = if yi > 0.0 {
                    yi.powf(2.0 - p) / ((1.0 - p) * (2.0 - p))
                } else {
                    0.0
                };
                2.0 * (a - yi * mu.powf(1.0 - p) / (1.0 - p) + mu.powf(2.0 - p) / (2.0 - p))
            }),
            Self::LogLoss => mean_of(&|i| {
                let p = pred[i].clamp(EPS, 1.0 - EPS);
                -(y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln())
            }),
            Self::MultiLogLoss => mean_of(&|i| -(pred[i * k + y[i] as usize].clamp(EPS, 1.0)).ln()),
            Self::Accuracy => mean_of(&|i| {
                let label = if k == 1 {
                    if pred[i] >= 0.5 { 1 } else { 0 }
                } else {
                    argmax(&pred[i * k..(i + 1) * k])
                };
                if label == y[i] as usize { 1.0 } else { 0.0 }
            }),
            Self::Auc => auc(y, pred, k, w),
            _ => unreachable!("ranking metrics are handled above"),
        }
    }

    /// Evaluate a ranking metric: the weighted mean over `groups` (group
    /// weights) of its value on each group, rows ranked by `pred` descending,
    /// ties broken against the more relevant row. Groups where the metric is
    /// undefined (recall and query AUC without two labels) are left out; NDCG
    /// and MAP score 1 for a group without relevant rows (any order is ideal).
    pub fn evaluate_ranking(&self, y: &[f64], pred: &[f64], groups: &Groups) -> f64 {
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
        if weight > 0.0 {
            total / weight
        } else {
            f64::NAN
        }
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
