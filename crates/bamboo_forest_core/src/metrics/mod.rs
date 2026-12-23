//! Evaluation metrics and early stopping.
//!
//! Metrics take targets `y`, transformed predictions `pred` (row-major `n x k`)
//! and optional sample weights.

use crate::error::{BambooForestError, Result};

/// An evaluation metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metric {
    Rmse,
    Mae,
    R2,
    Huber { delta: f64 },
    Pinball { alpha: f64 },
    PoissonDeviance,
    GammaDeviance,
    TweedieDeviance { power: f64 },
    LogLoss,
    MultiLogLoss,
    Accuracy,
    Auc,
}

impl Metric {
    /// Parse a metric name.
    pub fn parse(name: &str) -> Result<Self> {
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

    /// Canonical name.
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
        }
    }

    /// True if larger values are better.
    pub fn higher_is_better(&self) -> bool {
        matches!(self, Self::R2 | Self::Accuracy | Self::Auc)
    }

    /// Evaluate the metric.
    pub fn evaluate(&self, y: &[f64], pred: &[f64], k: usize, w: Option<&[f64]>) -> f64 {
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
        }
    }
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
    fn early_stopping_patience() {
        let mut es = EarlyStopping::new(2, 0.0, false);
        assert!(!es.update(0, 1.0));
        assert!(!es.update(1, 0.5));
        assert!(!es.update(2, 0.6));
        assert!(es.update(3, 0.7));
        assert_eq!(es.best_iteration, 1);
    }
}
