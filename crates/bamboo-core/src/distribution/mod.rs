//! Parametric distributions for probabilistic regression (NGBoost-style).
//!
//! Every distribution is parameterised by an unconstrained vector `θ` (e.g.
//! `(μ, log σ)`), and provides the negative log-likelihood, its gradient, the
//! Fisher information (for natural gradients) and summaries (mean, variance).
//! Gradients and Fisher matrices are verified against finite differences and
//! Monte-Carlo estimates in the tests.

pub mod special;

use crate::error::{BambooError, Result, ensure_data};
use special::{digamma, lgamma, trigamma};

const LN_2PI: f64 = 1.837_877_066_409_345_5;
const EULER: f64 = 0.577_215_664_901_532_9;
const CLAMP: f64 = 30.0;

/// Supported distributions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distribution {
    /// `θ = (μ, log σ)`. Real-valued outcomes.
    Normal,
    /// `θ = (μ, log σ)` of `log y`. Positive, right-skewed (claims, incomes, prices).
    LogNormal,
    /// `θ = (μ, log b)`. Heavy-ish tails, median regression.
    Laplace,
    /// `θ = (μ, log σ)` with fixed degrees of freedom. Robust to outliers.
    StudentT { df: f64 },
    /// `θ = (log λ)`. Counts (claim frequency, arrivals).
    Poisson,
    /// `θ = (log μ, log α)`, NB2 with `Var = μ + α μ²`. Over-dispersed counts.
    NegativeBinomial,
    /// `θ = (log scale)`. Waiting times.
    Exponential,
    /// `θ = (log shape, log rate)`. Positive continuous (severity, durations).
    Gamma,
    /// `θ = (log shape k, log scale λ)`. Survival / reliability / time-to-event.
    Weibull,
    /// `θ = (log α, log β)`. Rates and proportions in `(0, 1)`.
    Beta,
}

impl Distribution {
    /// Parse a lowercase name.
    pub fn parse(name: &str, df: Option<f64>) -> Result<Self> {
        Ok(match name {
            "normal" => Self::Normal,
            "lognormal" => Self::LogNormal,
            "laplace" => Self::Laplace,
            "student_t" => Self::StudentT {
                df: df.unwrap_or(3.0),
            },
            "poisson" => Self::Poisson,
            "negative_binomial" => Self::NegativeBinomial,
            "exponential" => Self::Exponential,
            "gamma" => Self::Gamma,
            "weibull" => Self::Weibull,
            "beta" => Self::Beta,
            _ => {
                return Err(BambooError::InvalidParameter(format!(
                    "unknown distribution '{name}'"
                )));
            }
        })
    }

    /// Number of parameters.
    pub fn n_params(&self) -> usize {
        match self {
            Self::Poisson | Self::Exponential => 1,
            _ => 2,
        }
    }

    /// Names of the natural (constrained) parameters returned by [`Self::natural_params`].
    pub fn param_names(&self) -> &'static [&'static str] {
        match self {
            Self::Normal | Self::StudentT { .. } => &["loc", "scale"],
            Self::LogNormal => &["mu", "sigma"],
            Self::Laplace => &["loc", "scale"],
            Self::Poisson => &["rate"],
            Self::NegativeBinomial => &["mu", "alpha"],
            Self::Exponential => &["scale"],
            Self::Gamma => &["shape", "rate"],
            Self::Weibull => &["shape", "scale"],
            Self::Beta => &["alpha", "beta"],
        }
    }

    /// Check the support of the targets.
    pub fn validate(&self, y: &[f64]) -> Result<()> {
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        match self {
            Self::LogNormal | Self::Gamma | Self::Weibull | Self::Exponential => {
                ensure_data!(y.iter().all(|&v| v > 0.0), "{self:?} target must be > 0")
            }
            Self::Poisson | Self::NegativeBinomial => ensure_data!(
                y.iter().all(|&v| v >= 0.0 && v.fract() == 0.0),
                "{self:?} target must be non-negative integers"
            ),
            Self::Beta => ensure_data!(
                y.iter().all(|&v| v > 0.0 && v < 1.0),
                "beta target must be in (0, 1)"
            ),
            Self::StudentT { df } => {
                crate::error::ensure_param!(*df > 0.0, "student_t df must be > 0")
            }
            _ => {}
        }
        Ok(())
    }

    /// Marginal (unconditional) fit used as the boosting starting point.
    pub fn init(&self, y: &[f64]) -> Vec<f64> {
        let n = y.len().max(1) as f64;
        let mean = y.iter().sum::<f64>() / n;
        let var = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).max(1e-12);
        match self {
            Self::Normal | Self::StudentT { .. } => vec![mean, 0.5 * var.ln()],
            Self::LogNormal => {
                let l: Vec<f64> = y.iter().map(|v| v.ln()).collect();
                let m = l.iter().sum::<f64>() / n;
                let v = (l.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).max(1e-12);
                vec![m, 0.5 * v.ln()]
            }
            Self::Laplace => {
                let med = crate::objective::weighted_quantile(y, None, 0.5);
                let b = (y.iter().map(|v| (v - med).abs()).sum::<f64>() / n).max(1e-12);
                vec![med, b.ln()]
            }
            Self::Poisson => vec![mean.max(1e-12).ln()],
            Self::NegativeBinomial => {
                let alpha = ((var - mean) / (mean * mean).max(1e-12)).max(1e-3);
                vec![mean.max(1e-12).ln(), alpha.ln()]
            }
            Self::Exponential => vec![mean.max(1e-12).ln()],
            Self::Gamma => {
                let shape = (mean * mean / var).max(1e-3);
                vec![shape.ln(), (shape / mean).ln()]
            }
            Self::Weibull => {
                // Method of moments via the coefficient of variation approximation.
                let cv = var.sqrt() / mean.max(1e-12);
                let k = cv.powf(-1.086).clamp(0.05, 50.0);
                let scale = mean / special::lgamma(1.0 + 1.0 / k).exp();
                vec![k.ln(), scale.max(1e-12).ln()]
            }
            Self::Beta => {
                let m = mean.clamp(1e-6, 1.0 - 1e-6);
                let common = (m * (1.0 - m) / var - 1.0).max(1e-3);
                vec![(m * common).ln(), ((1.0 - m) * common).ln()]
            }
        }
    }

    /// Negative log-likelihood of one observation.
    pub fn nll(&self, y: f64, t: &[f64]) -> f64 {
        match *self {
            Self::Normal => {
                let (mu, ls) = (t[0], t[1].clamp(-CLAMP, CLAMP));
                let z = (y - mu) * (-ls).exp();
                ls + 0.5 * z * z + 0.5 * LN_2PI
            }
            Self::LogNormal => {
                let ly = y.ln();
                let (mu, ls) = (t[0], t[1].clamp(-CLAMP, CLAMP));
                let z = (ly - mu) * (-ls).exp();
                ls + 0.5 * z * z + 0.5 * LN_2PI + ly
            }
            Self::Laplace => {
                let lb = t[1].clamp(-CLAMP, CLAMP);
                lb + std::f64::consts::LN_2 + (y - t[0]).abs() * (-lb).exp()
            }
            Self::StudentT { df } => {
                let ls = t[1].clamp(-CLAMP, CLAMP);
                let z = (y - t[0]) * (-ls).exp();
                ls - lgamma((df + 1.0) / 2.0)
                    + lgamma(df / 2.0)
                    + 0.5 * (df * std::f64::consts::PI).ln()
                    + (df + 1.0) / 2.0 * (z * z / df).ln_1p()
            }
            Self::Poisson => {
                let ll = t[0].clamp(-CLAMP, CLAMP);
                ll.exp() - y * ll + lgamma(y + 1.0)
            }
            Self::NegativeBinomial => {
                let mu = t[0].clamp(-CLAMP, CLAMP).exp();
                let r = (-t[1].clamp(-CLAMP, CLAMP)).exp();
                -(lgamma(y + r) - lgamma(r) - lgamma(y + 1.0)
                    + r * (r / (r + mu)).ln()
                    + y * (mu / (r + mu)).ln())
            }
            Self::Exponential => {
                let ls = t[0].clamp(-CLAMP, CLAMP);
                ls + y * (-ls).exp()
            }
            Self::Gamma => {
                let (la, lb) = (t[0].clamp(-CLAMP, CLAMP), t[1].clamp(-CLAMP, CLAMP));
                let a = la.exp();
                -a * lb + lgamma(a) - (a - 1.0) * y.ln() + lb.exp() * y
            }
            Self::Weibull => {
                let (lk, ll) = (t[0].clamp(-CLAMP, CLAMP), t[1].clamp(-CLAMP, CLAMP));
                let k = lk.exp();
                let z = y.ln() - ll;
                -lk + ll - (k - 1.0) * z + (k * z).exp()
            }
            Self::Beta => {
                let (a, b) = (
                    t[0].clamp(-CLAMP, CLAMP).exp(),
                    t[1].clamp(-CLAMP, CLAMP).exp(),
                );
                lgamma(a) + lgamma(b)
                    - lgamma(a + b)
                    - (a - 1.0) * y.ln()
                    - (b - 1.0) * (1.0 - y).ln()
            }
        }
    }

    /// Gradient of the NLL with respect to `θ`.
    pub fn grad(&self, y: f64, t: &[f64], g: &mut [f64]) {
        match *self {
            Self::Normal | Self::LogNormal => {
                let x = if matches!(self, Self::LogNormal) {
                    y.ln()
                } else {
                    y
                };
                let s2 = (2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                let r = x - t[0];
                g[0] = -r / s2;
                g[1] = 1.0 - r * r / s2;
            }
            Self::Laplace => {
                let b = t[1].clamp(-CLAMP, CLAMP).exp();
                let r = y - t[0];
                g[0] = -r.signum() / b;
                g[1] = 1.0 - r.abs() / b;
            }
            Self::StudentT { df } => {
                let s2 = (2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                let r = y - t[0];
                let d = df * s2 + r * r;
                g[0] = -(df + 1.0) * r / d;
                g[1] = 1.0 - (df + 1.0) * r * r / d;
            }
            Self::Poisson => g[0] = t[0].clamp(-CLAMP, CLAMP).exp() - y,
            Self::NegativeBinomial => {
                let mu = t[0].clamp(-CLAMP, CLAMP).exp();
                let alpha = t[1].clamp(-CLAMP, CLAMP).exp();
                let r = 1.0 / alpha;
                g[0] = r * (mu - y) / (r + mu);
                // d/d log α = -r · d/dr
                let dr =
                    digamma(y + r) - digamma(r) + (r / (r + mu)).ln() + 1.0 - (r + y) / (r + mu);
                g[1] = r * dr;
            }
            Self::Exponential => g[0] = 1.0 - y * (-t[0].clamp(-CLAMP, CLAMP)).exp(),
            Self::Gamma => {
                let (la, lb) = (t[0].clamp(-CLAMP, CLAMP), t[1].clamp(-CLAMP, CLAMP));
                let a = la.exp();
                g[0] = a * (-lb + digamma(a) - y.ln());
                g[1] = -a + lb.exp() * y;
            }
            Self::Weibull => {
                let k = t[0].clamp(-CLAMP, CLAMP).exp();
                let z = y.ln() - t[1].clamp(-CLAMP, CLAMP);
                let p = (k * z).exp();
                g[0] = -1.0 - k * z + k * z * p;
                g[1] = 1.0 + (k - 1.0) - k * p;
            }
            Self::Beta => {
                let (a, b) = (
                    t[0].clamp(-CLAMP, CLAMP).exp(),
                    t[1].clamp(-CLAMP, CLAMP).exp(),
                );
                let ab = digamma(a + b);
                g[0] = a * (digamma(a) - ab - y.ln());
                g[1] = b * (digamma(b) - ab - (1.0 - y).ln());
            }
        }
    }

    /// Fisher information `F(θ)` (row-major `p x p`). For the negative binomial the
    /// `log α` entry uses the observed squared score (empirical Fisher).
    pub fn fisher(&self, y: f64, t: &[f64], f: &mut [f64]) {
        f.iter_mut().for_each(|v| *v = 0.0);
        match *self {
            Self::Normal | Self::LogNormal => {
                f[0] = (-2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                f[3] = 2.0;
            }
            Self::Laplace => {
                f[0] = (-2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                f[3] = 1.0;
            }
            Self::StudentT { df } => {
                f[0] = (df + 1.0) / (df + 3.0) * (-2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                f[3] = 2.0 * df / (df + 3.0);
            }
            Self::Poisson => f[0] = t[0].clamp(-CLAMP, CLAMP).exp(),
            Self::NegativeBinomial => {
                let mu = t[0].clamp(-CLAMP, CLAMP).exp();
                let alpha = t[1].clamp(-CLAMP, CLAMP).exp();
                f[0] = mu / (1.0 + alpha * mu);
                let mut g = [0.0; 2];
                self.grad(y, t, &mut g);
                f[3] = g[1] * g[1];
            }
            Self::Exponential => f[0] = 1.0,
            Self::Gamma => {
                let a = t[0].clamp(-CLAMP, CLAMP).exp();
                f[0] = a * a * trigamma(a);
                f[1] = -a;
                f[2] = -a;
                f[3] = a;
            }
            Self::Weibull => {
                let k = t[0].clamp(-CLAMP, CLAMP).exp();
                let c = 1.0 - EULER;
                f[0] = std::f64::consts::PI.powi(2) / 6.0 + c * c;
                f[1] = -k * c;
                f[2] = -k * c;
                f[3] = k * k;
            }
            Self::Beta => {
                let (a, b) = (
                    t[0].clamp(-CLAMP, CLAMP).exp(),
                    t[1].clamp(-CLAMP, CLAMP).exp(),
                );
                let tab = trigamma(a + b);
                f[0] = a * a * (trigamma(a) - tab);
                f[1] = -a * b * tab;
                f[2] = f[1];
                f[3] = b * b * (trigamma(b) - tab);
            }
        }
    }

    /// Natural gradient `F^{-1} ∇` (with a small ridge for stability).
    pub fn natural_grad(&self, y: f64, t: &[f64], out: &mut [f64]) {
        let p = self.n_params();
        let mut g = [0.0; 2];
        let mut f = [0.0; 4];
        self.grad(y, t, &mut g[..p]);
        self.fisher(y, t, &mut f[..p * p]);
        const RIDGE: f64 = 1e-6;
        if p == 1 {
            out[0] = g[0] / (f[0] + RIDGE);
        } else {
            let (a, b, c, d) = (f[0] + RIDGE, f[1], f[2], f[3] + RIDGE);
            let det = a * d - b * c;
            if det.abs() < 1e-300 {
                out[0] = g[0];
                out[1] = g[1];
            } else {
                out[0] = (d * g[0] - b * g[1]) / det;
                out[1] = (-c * g[0] + a * g[1]) / det;
            }
        }
    }

    /// Natural (constrained) parameters, in the order of [`Self::param_names`].
    pub fn natural_params(&self, t: &[f64]) -> Vec<f64> {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match self {
            Self::Normal | Self::StudentT { .. } | Self::Laplace => vec![t[0], e(t[1])],
            Self::LogNormal => vec![t[0], e(t[1])],
            Self::Poisson | Self::Exponential => vec![e(t[0])],
            Self::NegativeBinomial | Self::Gamma | Self::Weibull | Self::Beta => {
                vec![e(t[0]), e(t[1])]
            }
        }
    }

    /// Mean of the distribution (NaN when undefined).
    pub fn mean(&self, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match *self {
            Self::Normal | Self::Laplace => t[0],
            Self::StudentT { df } => {
                if df > 1.0 {
                    t[0]
                } else {
                    f64::NAN
                }
            }
            Self::LogNormal => (t[0] + 0.5 * e(2.0 * t[1])).exp(),
            Self::Poisson | Self::NegativeBinomial | Self::Exponential => e(t[0]),
            Self::Gamma => e(t[0] - t[1]),
            Self::Weibull => e(t[1]) * lgamma(1.0 + 1.0 / e(t[0])).exp(),
            Self::Beta => {
                let (a, b) = (e(t[0]), e(t[1]));
                a / (a + b)
            }
        }
    }

    /// Variance of the distribution (NaN when undefined).
    pub fn variance(&self, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match *self {
            Self::Normal => e(2.0 * t[1]),
            Self::Laplace => 2.0 * e(2.0 * t[1]),
            Self::StudentT { df } => {
                if df > 2.0 {
                    e(2.0 * t[1]) * df / (df - 2.0)
                } else {
                    f64::NAN
                }
            }
            Self::LogNormal => {
                let s2 = e(2.0 * t[1]);
                (s2.exp() - 1.0) * (2.0 * t[0] + s2).exp()
            }
            Self::Poisson => e(t[0]),
            Self::NegativeBinomial => {
                let mu = e(t[0]);
                mu + e(t[1]) * mu * mu
            }
            Self::Exponential => e(2.0 * t[0]),
            Self::Gamma => e(t[0] - 2.0 * t[1]),
            Self::Weibull => {
                let k = e(t[0]);
                let l = e(t[1]);
                l * l * (lgamma(1.0 + 2.0 / k).exp() - lgamma(1.0 + 1.0 / k).exp().powi(2))
            }
            Self::Beta => {
                let (a, b) = (e(t[0]), e(t[1]));
                a * b / ((a + b).powi(2) * (a + b + 1.0))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn all() -> Vec<(Distribution, Vec<f64>, Vec<f64>)> {
        // (dist, theta, sample ys for gradient checks)
        vec![
            (Distribution::Normal, vec![0.3, -0.2], vec![-1.0, 0.5, 2.0]),
            (
                Distribution::LogNormal,
                vec![0.3, -0.2],
                vec![0.5, 1.5, 3.0],
            ),
            (Distribution::Laplace, vec![0.3, 0.1], vec![-1.0, 0.7, 2.0]),
            (
                Distribution::StudentT { df: 4.0 },
                vec![0.3, 0.1],
                vec![-1.0, 0.7, 2.0],
            ),
            (Distribution::Poisson, vec![0.7], vec![0.0, 2.0, 5.0]),
            (
                Distribution::NegativeBinomial,
                vec![0.7, -0.5],
                vec![0.0, 2.0, 7.0],
            ),
            (Distribution::Exponential, vec![0.4], vec![0.2, 1.0, 4.0]),
            (Distribution::Gamma, vec![0.8, 0.2], vec![0.2, 1.0, 4.0]),
            (Distribution::Weibull, vec![0.5, 0.3], vec![0.2, 1.0, 4.0]),
            (Distribution::Beta, vec![0.5, 0.9], vec![0.1, 0.4, 0.8]),
        ]
    }

    #[test]
    fn gradients_match_finite_differences() {
        for (d, t, ys) in all() {
            let p = d.n_params();
            for &y in &ys {
                let mut g = vec![0.0; p];
                d.grad(y, &t, &mut g);
                for j in 0..p {
                    let h = 1e-6;
                    let mut tp = t.clone();
                    let mut tm = t.clone();
                    tp[j] += h;
                    tm[j] -= h;
                    let num = (d.nll(y, &tp) - d.nll(y, &tm)) / (2.0 * h);
                    assert!(
                        (g[j] - num).abs() < 1e-4 * (1.0 + num.abs()),
                        "{d:?} y={y} j={j}: {} vs {num}",
                        g[j]
                    );
                }
            }
        }
    }

    /// E[score score^T] by Monte Carlo must match the analytic Fisher information.
    #[test]
    fn fisher_matches_monte_carlo() {
        let mut rng = Rng::new(7);
        type Sampler = Box<dyn Fn(&mut Rng) -> f64>;
        let cases: Vec<(Distribution, Vec<f64>, Sampler)> = vec![
            (
                Distribution::Normal,
                vec![0.0, 0.3],
                Box::new(|r: &mut Rng| 1.3498588 * r.normal()),
            ),
            (
                Distribution::Weibull,
                vec![0.5, 0.0],
                Box::new(|r: &mut Rng| {
                    let k = 0.5f64.exp();
                    (-(1.0 - r.next_f64()).ln()).powf(1.0 / k)
                }),
            ),
            (
                Distribution::Gamma,
                vec![(2.0f64).ln(), 0.0],
                Box::new(|r: &mut Rng| {
                    // Gamma(2, 1) = sum of two exponentials.
                    -(1.0 - r.next_f64()).ln() - (1.0 - r.next_f64()).ln()
                }),
            ),
        ];
        for (d, t, sampler) in cases {
            let n = 200_000;
            let mut acc = [0.0; 4];
            let mut g = [0.0; 2];
            for _ in 0..n {
                let y = sampler(&mut rng);
                d.grad(y, &t, &mut g);
                acc[0] += g[0] * g[0];
                acc[1] += g[0] * g[1];
                acc[3] += g[1] * g[1];
            }
            let mut f = [0.0; 4];
            d.fisher(1.0, &t, &mut f);
            for i in [0, 1, 3] {
                let mc = acc[i] / n as f64;
                assert!(
                    (mc - f[i]).abs() < 0.05 * (1.0 + f[i].abs()),
                    "{d:?} F[{i}]: mc {mc} vs {}",
                    f[i]
                );
            }
        }
    }
}
