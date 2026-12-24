//! Boosting losses: gradients, hessians, initial scores and inverse links.
//!
//! Raw scores (`raw`) and gradients are row-major `n x k` where `k = n_outputs()`.
//! Ranking losses ([`rank`]) need the query group of every row: their
//! gradients come from [`rank::RankLoss::gradients`].

pub mod rank;

use crate::error::{BambooForestError, Result, ensure_data};
use crate::metrics::Metric;

/// A twice-differentiable training loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Loss {
    /// `(y - f)^2 / 2`, identity link.
    SquaredError,
    /// `|y - f|`, identity link (hessian set to 1).
    AbsoluteError,
    /// Huber loss with threshold `delta`.
    Huber { delta: f64 },
    /// Pinball loss for the `alpha` quantile.
    Quantile { alpha: f64 },
    /// Poisson deviance, log link. `y >= 0`.
    Poisson,
    /// Gamma deviance, log link. `y > 0`.
    Gamma,
    /// Tweedie deviance with power in `(1, 2)`, log link. `y >= 0`.
    Tweedie { power: f64 },
    /// Binary cross-entropy, logit link. `y in {0, 1}`.
    BinaryLogLoss,
    /// Cross-entropy with probabilistic labels `y in [0, 1]`, logit link.
    CrossEntropy,
    /// Softmax cross-entropy, `y in {0, .., n_classes - 1}`.
    MultiLogLoss { n_classes: usize },
    /// `sum_j (y_j - f_j)^2 / 2` over `n_outputs >= 2` targets (CatBoost's
    /// `MultiRMSE`), identity link. `y` is row-major `n x n_outputs`; one tree
    /// per iteration predicts every target.
    MultiSquaredError { n_outputs: usize },
    /// A learning-to-rank loss over query groups, identity link.
    Rank(rank::RankLoss),
}

const HESS_FLOOR: f64 = 1e-16;

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn weighted_mean(y: &[f64], w: Option<&[f64]>) -> f64 {
    match w {
        None => y.iter().sum::<f64>() / y.len().max(1) as f64,
        Some(w) => {
            let sw: f64 = w.iter().sum();
            y.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw.max(f64::MIN_POSITIVE)
        }
    }
}

/// Weighted `alpha`-quantile (lower, no interpolation).
pub fn weighted_quantile(y: &[f64], w: Option<&[f64]>, alpha: f64) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let mut idx: Vec<usize> = (0..y.len()).collect();
    idx.sort_by(|&a, &b| y[a].total_cmp(&y[b]));
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let total: f64 = idx.iter().map(|&i| wt(i)).sum();
    let mut acc = 0.0;
    for &i in &idx {
        acc += wt(i);
        if acc >= alpha * total {
            return y[i];
        }
    }
    y[idx[idx.len() - 1]]
}

impl Loss {
    /// Parse a loss name (`power`, `alpha`, `delta` give the optional parameter).
    /// With `n_outputs > 1` (multi-output regression) only the squared error is
    /// available, as [`Loss::MultiSquaredError`].
    pub fn parse(
        name: &str,
        n_classes: usize,
        n_outputs: usize,
        param: Option<f64>,
    ) -> Result<Self> {
        crate::error::ensure_param!(n_outputs >= 1, "n_outputs must be >= 1");
        if n_outputs > 1 {
            return match name {
                "squared_error" | "l2" | "rmse" | "multi_rmse" | "multi_squared_error" => {
                    Ok(Self::MultiSquaredError { n_outputs })
                }
                _ => Err(BambooForestError::InvalidParameter(format!(
                    "loss '{name}' supports a single output; use 'squared_error' for \
                     {n_outputs} outputs"
                ))),
            };
        }
        Ok(match name {
            "squared_error" | "l2" | "rmse" => Self::SquaredError,
            "absolute_error" | "l1" | "mae" => Self::AbsoluteError,
            "huber" => Self::Huber {
                delta: param.unwrap_or(1.0),
            },
            "quantile" => Self::Quantile {
                alpha: param.unwrap_or(0.5),
            },
            "poisson" => Self::Poisson,
            "gamma" => Self::Gamma,
            "tweedie" => Self::Tweedie {
                power: param.unwrap_or(1.5),
            },
            "log_loss" | "logloss" | "binary" => {
                if n_classes > 2 {
                    Self::MultiLogLoss { n_classes }
                } else {
                    Self::BinaryLogLoss
                }
            }
            "cross_entropy" => Self::CrossEntropy,
            "multi_log_loss" | "softmax" => Self::MultiLogLoss { n_classes },
            _ => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "unknown loss '{name}'"
                )));
            }
        })
    }

    /// Validate parameters and targets.
    pub fn validate(&self, y: &[f64]) -> Result<()> {
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        match *self {
            Self::Huber { delta } => {
                crate::error::ensure_param!(delta > 0.0, "huber delta must be > 0")
            }
            Self::Quantile { alpha } => {
                crate::error::ensure_param!(
                    alpha > 0.0 && alpha < 1.0,
                    "quantile alpha must be in (0, 1)"
                )
            }
            Self::Tweedie { power } => {
                crate::error::ensure_param!(
                    power > 1.0 && power < 2.0,
                    "tweedie power must be in (1, 2)"
                );
                ensure_data!(y.iter().all(|&v| v >= 0.0), "tweedie target must be >= 0");
            }
            Self::Poisson => {
                ensure_data!(y.iter().all(|&v| v >= 0.0), "poisson target must be >= 0")
            }
            Self::Gamma => ensure_data!(y.iter().all(|&v| v > 0.0), "gamma target must be > 0"),
            Self::BinaryLogLoss => {
                ensure_data!(
                    y.iter().all(|&v| v == 0.0 || v == 1.0),
                    "binary target must be 0 or 1"
                )
            }
            Self::CrossEntropy => {
                ensure_data!(
                    y.iter().all(|&v| (0.0..=1.0).contains(&v)),
                    "cross-entropy target must be in [0, 1]"
                )
            }
            Self::MultiSquaredError { n_outputs } => {
                crate::error::ensure_param!(n_outputs >= 2, "n_outputs must be >= 2");
                ensure_data!(
                    y.len() % n_outputs == 0,
                    "multi-output target length must be a multiple of n_outputs"
                );
            }
            Self::Rank(r) => r.validate(y)?,
            Self::MultiLogLoss { n_classes } => {
                crate::error::ensure_param!(n_classes >= 2, "n_classes must be >= 2");
                ensure_data!(
                    y.iter()
                        .all(|&v| v >= 0.0 && v.fract() == 0.0 && (v as usize) < n_classes),
                    "multiclass target must be integer codes in [0, n_classes)"
                );
            }
            _ => {}
        }
        Ok(())
    }

    /// Number of raw outputs per row.
    pub fn n_outputs(&self) -> usize {
        match self {
            Self::MultiLogLoss { n_classes } => *n_classes,
            Self::MultiSquaredError { n_outputs } => *n_outputs,
            _ => 1,
        }
    }

    /// Number of target values per row in `y` (`n_outputs` for multi-output
    /// regression, 1 otherwise: class codes are one value per row).
    pub fn target_width(&self) -> usize {
        match self {
            Self::MultiSquaredError { n_outputs } => *n_outputs,
            _ => 1,
        }
    }

    /// Constant raw score minimising the loss.
    pub fn init_score(&self, y: &[f64], w: Option<&[f64]>) -> Vec<f64> {
        if let Self::MultiSquaredError { n_outputs: k } = *self {
            return (0..k)
                .map(|j| {
                    let col: Vec<f64> = y.iter().skip(j).step_by(k).copied().collect();
                    weighted_mean(&col, w)
                })
                .collect();
        }
        let mean = weighted_mean(y, w);
        match *self {
            // Ranking losses do not change when every score of a group shifts.
            Self::Rank(_) => vec![0.0],
            Self::SquaredError => vec![mean],
            Self::AbsoluteError | Self::Huber { .. } => vec![weighted_quantile(y, w, 0.5)],
            Self::Quantile { alpha } => vec![weighted_quantile(y, w, alpha)],
            Self::Poisson | Self::Gamma | Self::Tweedie { .. } => vec![mean.max(1e-12).ln()],
            Self::BinaryLogLoss | Self::CrossEntropy => {
                let p = mean.clamp(1e-12, 1.0 - 1e-12);
                vec![(p / (1.0 - p)).ln()]
            }
            Self::MultiLogLoss { n_classes } => {
                let mut counts = vec![0.0; n_classes];
                for (i, &v) in y.iter().enumerate() {
                    counts[v as usize] += w.map_or(1.0, |w| w[i]);
                }
                let total: f64 = counts.iter().sum();
                let logs: Vec<f64> = counts.iter().map(|c| (c / total).max(1e-12).ln()).collect();
                let m = logs.iter().sum::<f64>() / n_classes as f64;
                logs.iter().map(|l| l - m).collect()
            }
            Self::MultiSquaredError { .. } => unreachable!("handled above"),
        }
    }

    /// [`Self::init_score`] over the rows of every worker of a distributed fit:
    /// weighted sums are reduced with `red`, quantiles found by an exact reduced
    /// search ([`crate::collective::weighted_quantiles`]).
    pub fn init_score_reduced(
        &self,
        y: &[f64],
        w: Option<&[f64]>,
        red: &dyn crate::collective::Reducer,
    ) -> Vec<f64> {
        let tw = self.target_width();
        let n = y.len() / tw;
        let wt = |i: usize| w.map_or(1.0, |w| w[i]);
        // Σ w·y per target column, then Σ w.
        let weighted_means = |cols: usize| -> Vec<f64> {
            let mut sums = vec![0.0; cols + 1];
            for i in 0..n {
                for j in 0..cols {
                    sums[j] += wt(i) * y[i * cols + j];
                }
                sums[cols] += wt(i);
            }
            red.sum(&mut sums);
            let total = sums[cols].max(f64::MIN_POSITIVE);
            sums[..cols].iter().map(|s| s / total).collect()
        };
        let quantile = |alpha: f64| {
            let mut groups = vec![(0..n).map(|i| (y[i], wt(i))).collect::<Vec<_>>()];
            crate::collective::weighted_quantiles(red, &mut groups, alpha)[0]
        };
        match *self {
            Self::Rank(_) => vec![0.0],
            Self::MultiSquaredError { n_outputs: k } => weighted_means(k),
            Self::SquaredError => weighted_means(1),
            Self::AbsoluteError | Self::Huber { .. } => vec![quantile(0.5)],
            Self::Quantile { alpha } => vec![quantile(alpha)],
            Self::Poisson | Self::Gamma | Self::Tweedie { .. } => {
                vec![weighted_means(1)[0].max(1e-12).ln()]
            }
            Self::BinaryLogLoss | Self::CrossEntropy => {
                let p = weighted_means(1)[0].clamp(1e-12, 1.0 - 1e-12);
                vec![(p / (1.0 - p)).ln()]
            }
            Self::MultiLogLoss { n_classes } => {
                let mut counts = vec![0.0; n_classes];
                for (i, &v) in y.iter().enumerate() {
                    counts[v as usize] += wt(i);
                }
                red.sum(&mut counts);
                let total: f64 = counts.iter().sum();
                let logs: Vec<f64> = counts.iter().map(|c| (c / total).max(1e-12).ln()).collect();
                let m = logs.iter().sum::<f64>() / n_classes as f64;
                logs.iter().map(|l| l - m).collect()
            }
        }
    }

    /// Fill `grad` / `hess` (row-major `n x k`) for raw scores `raw` and
    /// targets `y` (`n x target_width()`).
    pub fn gradients(
        &self,
        y: &[f64],
        raw: &[f64],
        w: Option<&[f64]>,
        grad: &mut [f64],
        hess: &mut [f64],
    ) {
        let n = y.len() / self.target_width();
        match *self {
            Self::MultiSquaredError { n_outputs: k } => {
                for i in 0..n {
                    let wi = w.map_or(1.0, |w| w[i]);
                    for j in i * k..(i + 1) * k {
                        grad[j] = wi * (raw[j] - y[j]);
                        hess[j] = wi;
                    }
                }
            }
            Self::MultiLogLoss { n_classes: k } => {
                let mut p = vec![0.0; k];
                for i in 0..n {
                    softmax(&raw[i * k..(i + 1) * k], &mut p);
                    let wi = w.map_or(1.0, |w| w[i]);
                    let yi = y[i] as usize;
                    for j in 0..k {
                        let t = if j == yi { 1.0 } else { 0.0 };
                        grad[i * k + j] = wi * (p[j] - t);
                        hess[i * k + j] = wi * (p[j] * (1.0 - p[j])).max(HESS_FLOOR);
                    }
                }
            }
            _ => {
                for i in 0..n {
                    let (g, h) = self.grad_hess_1(y[i], raw[i]);
                    let wi = w.map_or(1.0, |w| w[i]);
                    grad[i] = wi * g;
                    hess[i] = wi * h;
                }
            }
        }
    }

    #[inline]
    fn grad_hess_1(&self, y: f64, f: f64) -> (f64, f64) {
        match *self {
            Self::SquaredError => (f - y, 1.0),
            Self::AbsoluteError => ((f - y).signum(), 1.0),
            Self::Huber { delta } => {
                let r = f - y;
                if r.abs() <= delta {
                    (r, 1.0)
                } else {
                    (delta * r.signum(), 1.0)
                }
            }
            Self::Quantile { alpha } => (if f >= y { 1.0 - alpha } else { -alpha }, 1.0),
            Self::Poisson => {
                let mu = f.min(700.0).exp();
                (mu - y, mu.max(HESS_FLOOR))
            }
            Self::Gamma => {
                let e = (-f).max(-700.0).exp();
                (1.0 - y * e, (y * e).max(HESS_FLOOR))
            }
            Self::Tweedie { power: p } => {
                let a = ((1.0 - p) * f).min(700.0).exp();
                let b = ((2.0 - p) * f).min(700.0).exp();
                (
                    -y * a + b,
                    (-y * (1.0 - p) * a + (2.0 - p) * b).max(HESS_FLOOR),
                )
            }
            Self::BinaryLogLoss | Self::CrossEntropy => {
                let p = sigmoid(f);
                (p - y, (p * (1.0 - p)).max(HESS_FLOOR))
            }
            Self::MultiLogLoss { .. } | Self::MultiSquaredError { .. } => {
                unreachable!("handled in gradients()")
            }
            Self::Rank(_) => unreachable!("ranking gradients need groups (RankLoss::gradients)"),
        }
    }

    /// Map raw scores to predictions (mean / probability) in place, row-major `n x k`.
    pub fn transform(&self, raw: &mut [f64]) {
        match *self {
            Self::Poisson | Self::Gamma | Self::Tweedie { .. } => {
                raw.iter_mut().for_each(|v| *v = v.min(700.0).exp())
            }
            Self::BinaryLogLoss | Self::CrossEntropy => {
                raw.iter_mut().for_each(|v| *v = sigmoid(*v))
            }
            Self::MultiLogLoss { n_classes: k } => {
                let mut p = vec![0.0; k];
                for row in raw.chunks_mut(k) {
                    softmax(row, &mut p);
                    row.copy_from_slice(&p);
                }
            }
            _ => {}
        }
    }

    /// Metric used for early stopping when none is given.
    pub fn default_metric(&self) -> Metric {
        match *self {
            Self::SquaredError | Self::MultiSquaredError { .. } => Metric::Rmse,
            Self::AbsoluteError => Metric::Mae,
            Self::Huber { delta } => Metric::Huber { delta },
            Self::Quantile { alpha } => Metric::Pinball { alpha },
            Self::Poisson => Metric::PoissonDeviance,
            Self::Gamma => Metric::GammaDeviance,
            Self::Tweedie { power } => Metric::TweedieDeviance { power },
            Self::BinaryLogLoss | Self::CrossEntropy => Metric::LogLoss,
            Self::MultiLogLoss { .. } => Metric::MultiLogLoss,
            Self::Rank(r) => match r.metric {
                rank::PairMetric::Map => Metric::Map { top: None },
                _ => Metric::Ndcg {
                    top: None,
                    exp_gain: r.exp_gain,
                },
            },
        }
    }

    /// True for learning-to-rank losses.
    pub fn is_ranking(&self) -> bool {
        matches!(self, Self::Rank(_))
    }

    /// True for classification losses.
    pub fn is_classification(&self) -> bool {
        matches!(self, Self::BinaryLogLoss | Self::MultiLogLoss { .. })
    }
}

/// Numerically stable softmax.
pub fn softmax(x: &[f64], out: &mut [f64]) {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut s = 0.0;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v - m).exp();
        s += *o;
    }
    out.iter_mut().for_each(|o| *o /= s);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finite-difference check of gradients against the metric's loss.
    #[test]
    fn gradients_match_finite_differences() {
        let losses = [
            (Loss::SquaredError, 1.3),
            (Loss::Poisson, 2.0),
            (Loss::Gamma, 2.0),
            (Loss::Tweedie { power: 1.5 }, 2.0),
            (Loss::BinaryLogLoss, 1.0),
        ];
        let value = |l: &Loss, y: f64, f: f64| -> f64 {
            match l {
                Loss::SquaredError => 0.5 * (y - f).powi(2),
                Loss::Poisson => f.exp() - y * f,
                Loss::Gamma => y * (-f).exp() + f,
                Loss::Tweedie { power: p } => {
                    -y * ((1.0 - p) * f).exp() / (1.0 - p) + ((2.0 - p) * f).exp() / (2.0 - p)
                }
                Loss::BinaryLogLoss => (1.0 + f.exp()).ln() - y * f,
                _ => unreachable!(),
            }
        };
        for (l, y) in losses {
            let f = 0.3;
            let eps = 1e-5;
            let num = (value(&l, y, f + eps) - value(&l, y, f - eps)) / (2.0 * eps);
            let (g, _) = l.grad_hess_1(y, f);
            assert!((g - num).abs() < 1e-5, "{l:?}: {g} vs {num}");
        }
    }
}
