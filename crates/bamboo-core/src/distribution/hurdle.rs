//! Hurdle (two-part) distributions: `Y = 0` with probability `π`, otherwise `Y`
//! follows a positive continuous distribution `G`.
//!
//! The parameters are `θ = (logit π, θ_G)`. The likelihood factorises into a
//! Bernoulli part for `Y > 0` and `G`'s likelihood on the positive outcomes, so
//! the Fisher information is block diagonal: `π (1 - π)` for `logit π` and
//! `(1 - π) I_G(θ_G)` for the positive part (Cragg 1971; Mullahy 1986).

use super::{Distribution, norm_cdf, sigmoid, softplus};
use crate::distribution::special::gamma_p;

/// Positive continuous part of a hurdle distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Positive {
    /// Gamma, `θ_G = (log shape, log rate)`.
    Gamma,
    /// Log-normal, `θ_G = (μ, log σ)` of `log y`.
    LogNormal,
}

impl Positive {
    /// The distribution of the positive outcomes.
    pub fn dist(self) -> Distribution {
        match self {
            Self::Gamma => Distribution::Gamma,
            Self::LogNormal => Distribution::LogNormal,
        }
    }

    /// Partial expectation `E[Y; Y <= y]` of the positive part.
    fn partial_mean(self, y: f64, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-super::CLAMP, super::CLAMP).exp();
        if y <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Gamma => {
                let (a, b) = (e(t[0]), e(t[1]));
                a / b * gamma_p(a + 1.0, b * y)
            }
            Self::LogNormal => {
                let (mu, s) = (t[0], e(t[1]));
                (mu + 0.5 * s * s).exp() * norm_cdf((y.ln() - mu - s * s) / s)
            }
        }
    }
}

/// `π = P(Y = 0)`.
pub fn zero_prob(t: &[f64]) -> f64 {
    sigmoid(t[0])
}

pub fn nll(p: Positive, y: f64, t: &[f64]) -> f64 {
    if y == 0.0 {
        // -log π
        softplus(-t[0])
    } else {
        softplus(t[0]) + p.dist().nll(y, &t[1..])
    }
}

pub fn grad(p: Positive, y: f64, t: &[f64], g: &mut [f64]) {
    let pi = zero_prob(t);
    if y == 0.0 {
        g[0] = pi - 1.0;
        g[1..3].iter_mut().for_each(|v| *v = 0.0);
    } else {
        g[0] = pi;
        p.dist().grad(y, &t[1..], &mut g[1..3]);
    }
}

pub fn fisher(p: Positive, y: f64, t: &[f64], f: &mut [f64]) {
    let pi = zero_prob(t);
    let mut fb = [0.0; 4];
    p.dist().fisher(y.max(f64::MIN_POSITIVE), &t[1..], &mut fb);
    f.iter_mut().for_each(|v| *v = 0.0);
    f[0] = pi * (1.0 - pi);
    f[4] = (1.0 - pi) * fb[0];
    f[5] = (1.0 - pi) * fb[1];
    f[7] = (1.0 - pi) * fb[2];
    f[8] = (1.0 - pi) * fb[3];
}

pub fn init(p: Positive, y: &[f64]) -> Vec<f64> {
    let pos: Vec<f64> = y.iter().copied().filter(|&v| v > 0.0).collect();
    let n = y.len().max(1) as f64;
    let pi = ((y.len() - pos.len()) as f64 / n).clamp(1e-3, 1.0 - 1e-3);
    let base = if pos.is_empty() {
        p.dist().init(&[1.0])
    } else {
        p.dist().init(&pos)
    };
    vec![(pi / (1.0 - pi)).ln(), base[0], base[1]]
}

pub fn natural_params(p: Positive, t: &[f64]) -> Vec<f64> {
    let mut out = vec![zero_prob(t)];
    out.extend(p.dist().natural_params(&t[1..]));
    out
}

pub fn mean(p: Positive, t: &[f64]) -> f64 {
    (1.0 - zero_prob(t)) * p.dist().mean(&t[1..])
}

pub fn variance(p: Positive, t: &[f64]) -> f64 {
    let pi = zero_prob(t);
    let (m, v) = (p.dist().mean(&t[1..]), p.dist().variance(&t[1..]));
    (1.0 - pi) * v + pi * (1.0 - pi) * m * m
}

pub fn cdf(p: Positive, y: f64, t: &[f64]) -> f64 {
    if y < 0.0 {
        return 0.0;
    }
    let pi = zero_prob(t);
    pi + (1.0 - pi) * p.dist().cdf(y, &t[1..])
}

pub fn log_sf(p: Positive, y: f64, t: &[f64]) -> f64 {
    if y < 0.0 {
        return 0.0;
    }
    // log(1 - π) = -softplus(logit π)
    -softplus(t[0]) + p.dist().log_sf(y, &t[1..])
}

pub fn quantile(p: Positive, q: f64, t: &[f64]) -> f64 {
    let pi = zero_prob(t);
    if q <= pi {
        0.0
    } else {
        p.dist().quantile(((q - pi) / (1.0 - pi)).min(1.0), &t[1..])
    }
}

/// CRPS of `F = π δ₀ + (1 - π) G`. With `c = 1 - π` and `H = 1{x >= y}`,
/// `F - H = c (G - H) + π (1 - H)` on `x >= 0`, so
/// `CRPS = c² CRPS_G(y) + 2 c π ∫₀^y G + π² y`, where
/// `∫₀^y G = y G(y) - E[Y_G; Y_G <= y]`.
pub fn crps(p: Positive, y: f64, t: &[f64]) -> f64 {
    let pi = zero_prob(t);
    let c = 1.0 - pi;
    let g = p.dist();
    let tb = &t[1..];
    if y <= 0.0 {
        // H = 1 on the whole support: (F - 1)² = c² (G - 1)², plus |y| below 0.
        return c * c * g.crps(f64::MIN_POSITIVE, tb) + (-y).max(0.0);
    }
    let int_g = y * g.cdf(y, tb) - p.partial_mean(y, tb);
    c * c * g.crps(y, tb) + 2.0 * c * pi * int_g + pi * pi * y
}
