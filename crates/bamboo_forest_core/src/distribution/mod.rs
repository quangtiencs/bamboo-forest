//! Parametric distributions for probabilistic regression (NGBoost-style).
//!
//! Every distribution is parameterised by an unconstrained vector `θ` (e.g.
//! `(μ, log σ)`), and provides the negative log-likelihood, its gradient, the
//! Fisher information (for natural gradients) and summaries (mean, variance).
//! Gradients and Fisher matrices are verified against finite differences and
//! Monte-Carlo estimates in the tests.

mod hurdle;
pub mod multivariate;
pub mod special;

pub use hurdle::Positive;
pub use multivariate::{Multivariate, MvFamily};

use crate::error::{BambooForestError, Result, ensure_data};
use special::{beta_inc, digamma, gamma_p, gamma_q, lgamma, norm_cdf, norm_ppf, trigamma};

const LN_2PI: f64 = 1.837_877_066_409_345_5;
const EULER: f64 = 0.577_215_664_901_532_9;
const CLAMP: f64 = 30.0;
/// Counts a Tweedie claims sum visits: every count when the window around the
/// mean is no wider, evenly spaced midpoints otherwise.
const CLAIM_TERMS: f64 = 2_000.0;

/// Student-t CDF of a standardized value.
fn student_t_cdf(z: f64, df: f64) -> f64 {
    let z2 = z * z;
    // P(|T| > |z|) = I_{df/(df+z²)}(df/2, 1/2) = 1 - I_{z²/(df+z²)}(1/2, df/2); the
    // second form keeps its accuracy near the centre, where df/(df+z²) rounds to 1.
    let tail = if z2 < df {
        0.5 - 0.5 * beta_inc(0.5, 0.5 * df, z2 / (df + z2))
    } else {
        0.5 * beta_inc(0.5 * df, 0.5, df / (df + z2))
    };
    if z < 0.0 { tail } else { 1.0 - tail }
}

/// Poisson CDF `P(Y <= y) = Q(floor(y) + 1, λ)`.
fn poisson_cdf(y: f64, lambda: f64) -> f64 {
    if y < 0.0 {
        0.0
    } else {
        gamma_q(y.floor() + 1.0, lambda)
    }
}

/// `P(Y <= y)` of a negative binomial with mean `mu` and size `r`.
///
/// The incomplete beta `I_x(r, y + 1)` differences log-gammas of size `r ln r`
/// and keeps about `r ln r` ulps of error: 3e-4 at `r = 3e12` (a fitted
/// `alpha` near 0, i.e. Poisson data). For large `r` and a first probability
/// `P(0) = exp(-r log1p(mu / r))` that does not underflow, the pmf is summed
/// by its recurrence `P(j + 1) = P(j) (j + r) / (j + 1) * mu / (r + mu)`
/// instead, stopping past the mode once the terms no longer count.
fn nbinom_cdf(y: f64, mu: f64, r: f64) -> f64 {
    if y < 0.0 {
        return 0.0;
    }
    let k = y.floor();
    let log_p0 = -r * (mu / r).ln_1p();
    if r <= 1e4 || log_p0 < -700.0 {
        return beta_inc(r, k + 1.0, r / (r + mu));
    }
    let q = mu / (r + mu);
    let mut term = log_p0.exp();
    let mut sum = term;
    let mut j = 0.0;
    while j < k {
        term *= (j + r) / (j + 1.0) * q;
        j += 1.0;
        sum += term;
        if j > mu && term < 1e-17 * sum {
            break;
        }
    }
    sum.min(1.0)
}

/// `log P(N = λ + d)` of a Poisson rate `λ`, for real `d` and `λ` above ~1 000,
/// in Loader's saddle-point form `-½ log 2πn - λ φ(n/λ - 1) - 1/12n` with
/// `φ(x) = (1 + x) log(1 + x) - x`: the textbook `-λ + n log λ - log n!` loses
/// every digit by cancellation once `λ` passes ~1e16.
fn poisson_log_pmf_large(lam: f64, d: f64) -> f64 {
    let (n, x) = (lam + d, d / lam);
    let phi = if x.abs() < 0.5 {
        // φ(x) = Σ_{k ≥ 2} (-1)^k x^k / (k (k - 1)), without the cancellation of
        // the closed form near x = 0.
        let (mut sum, mut pow) = (0.0, x * x);
        for k in 2..80 {
            let term = pow / (k * (k - 1)) as f64;
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            pow *= -x;
        }
        sum
    } else {
        (1.0 + x) * x.ln_1p() - x
    };
    -0.5 * (2.0 * std::f64::consts::PI * n).ln() - lam * phi - 1.0 / (12.0 * n)
}

/// Solve `f(u) = p` for an increasing `f` on the real line: bracket around
/// `start` by doubling, then bisect to machine precision.
/// Returns NaN at once when `f` does (no bracket can be found then, and each
/// evaluation of a special function on NaN runs to its iteration limit).
fn invert(f: impl Fn(f64) -> f64, p: f64, start: f64) -> f64 {
    let start = if start.is_finite() { start } else { 0.0 };
    let (mut lo, mut hi) = (start - 1.0, start + 1.0);
    let mut width = 1.0;
    for _ in 0..1100 {
        let v = f(lo);
        if v.is_nan() {
            return f64::NAN;
        }
        if v < p {
            break;
        }
        width *= 2.0;
        lo = start - width;
    }
    width = 1.0;
    for _ in 0..1100 {
        let v = f(hi);
        if v.is_nan() {
            return f64::NAN;
        }
        if v >= p {
            break;
        }
        width *= 2.0;
        hi = start + width;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if f(mid) >= p {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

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
    /// `θ = (logit π, log λ)`: 0 with probability `π`, else Poisson(λ). Counts with
    /// excess zeros (claim frequency, defects, doctor visits).
    ZeroInflatedPoisson,
    /// `θ = (logit π, log μ, log α)`: 0 with probability `π`, else NB2(μ, α).
    /// Counts with both excess zeros and over-dispersion (claim frequency).
    ZeroInflatedNegativeBinomial,
    /// `θ = (log μ, log φ)` with a fixed power `1 < p < 2`: compound
    /// Poisson-gamma with `Var = φ μ^p` and a point mass at 0 (pure premium,
    /// rainfall, intermittent demand).
    Tweedie { power: f64 },
    /// `θ = (logit π, θ_G)`: 0 with probability `π`, else a positive continuous
    /// distribution `G` (gamma or log-normal). Semicontinuous outcomes: claim
    /// amounts, healthcare costs, rainfall, sales of intermittent items.
    Hurdle(Positive),
    /// `θ = (μ, log s)`. Real-valued, heavier tails than the normal.
    Logistic,
    /// `θ = (μ, log s)` of `log y` (logistic). Positive; survival times with a
    /// non-monotone hazard, incomes (Fisk distribution).
    LogLogistic,
    /// `θ = (log μ, log λ)`. Positive, right-skewed with variance `μ³ / λ`
    /// (insurance severity, repair and travel times).
    InverseGaussian,
    /// `θ = (log α, log σ)`, Pareto type II on `[0, ∞)`. Heavy power-law tails
    /// (large losses, operational risk, file and city sizes).
    Lomax,
    /// `θ = (μ, log β)`, Gumbel (maximum) distribution. Extremes: annual maxima of
    /// floods, wind speeds, demand peaks.
    Gumbel,
    /// `θ = (μ, L)`: multivariate normal or Student-t of a `d`-dimensional outcome,
    /// `L` the Cholesky factor of the precision matrix (see [`multivariate`]).
    /// Joint, correlated targets (several prices, positions, sensor channels).
    /// Only the row-wise methods (`*_row`, `init`, `natural_params`) apply.
    Multivariate(Multivariate),
}

/// Largest number of distribution parameters.
pub const MAX_PARAMS: usize = 3;

/// Tweedie compound Poisson-gamma (`1 < p < 2`) in `θ = (log μ, log φ)`:
/// `N ~ Poisson(λ)` claims of `Gamma(shape, scale)` each, with
/// `λ = μ^(2-p) / (φ (2-p))`, `shape = (2-p) / (p-1)`, `scale = φ (p-1) μ^(p-1)`.
struct Tweedie {
    power: f64,
    mu: f64,
    phi: f64,
    lambda: f64,
    shape: f64,
    scale: f64,
}

impl Tweedie {
    fn new(power: f64, t: &[f64]) -> Self {
        let mu = t[0].clamp(-CLAMP, CLAMP).exp();
        let phi = t[1].clamp(-CLAMP, CLAMP).exp();
        Self {
            power,
            mu,
            phi,
            lambda: mu.powf(2.0 - power) / (phi * (2.0 - power)),
            shape: (2.0 - power) / (power - 1.0),
            scale: phi * (power - 1.0) * mu.powf(power - 1.0),
        }
    }

    /// `(y θ - κ(θ)) / φ`, the exponential-family part of the log density.
    fn exponent(&self, y: f64) -> f64 {
        let p = self.power;
        (y * self.mu.powf(1.0 - p) / (1.0 - p) - self.mu.powf(2.0 - p) / (2.0 - p)) / self.phi
    }

    /// `(log W(y), E_w[j])` of the series `W = sum_j W_j` of Dunn & Smyth
    /// (2005), with `log W_j = j log z - log j! - log Γ(j a)`. Terms are summed
    /// outwards from the largest one until they fall below `e^-37` of it.
    fn series(&self, y: f64) -> (f64, f64) {
        let (p, a) = (self.power, self.shape);
        let log_z = a * y.ln() - a * (p - 1.0).ln() - (1.0 + a) * self.phi.ln() - (2.0 - p).ln();
        let log_term = |j: f64| j * log_z - lgamma(j + 1.0) - lgamma(j * a);
        let j_max = (y.powf(2.0 - p) / (self.phi * (2.0 - p))).round().max(1.0);
        let top = log_term(j_max);
        let (mut sum, mut sum_j) = (1.0, j_max);
        for dir in [1.0, -1.0] {
            // An integer step count bounds the loop: beyond 2^53, `j + 1 == j`.
            for step in 1..1_000_000u32 {
                let j = j_max + dir * f64::from(step);
                if j < 1.0 {
                    break;
                }
                let w = (log_term(j) - top).exp();
                sum += w;
                sum_j += w * j;
                if w < 1e-16 {
                    break;
                }
            }
        }
        (top + sum.ln(), sum_j / sum)
    }

    /// `sum_{n >= 1} P(N = n) h(n)` over the Poisson claim count `N`, for
    /// `0 <= h <= 1`, on the window `λ ± (12 √λ + 30)`: counts with probability
    /// below 1e-17 are skipped. A window wider than [`CLAIM_TERMS`] counts
    /// (`λ` above ~6 500) is summed as an integral over `n` by the midpoint
    /// rule on that many points: the weights vary on the scale `√λ`, and `h`
    /// is a smooth function of `n`, so the rule is accurate far below 1e-10.
    fn claims_sum(&self, h: impl Fn(f64) -> f64) -> f64 {
        let lam = self.lambda;
        let spread = 12.0 * lam.sqrt() + 30.0;
        let (lo, hi) = ((lam - spread).max(1.0).floor(), (lam + spread).ceil());
        let ln_lam = lam.ln();
        let mut total = 0.0;
        if hi - lo > CLAIM_TERMS {
            let step = (hi - lo) / CLAIM_TERMS;
            // Offsets from λ, exact even where `n` itself is rounded to thousands.
            let d_lo = lo - lam;
            for k in 0..CLAIM_TERMS as usize {
                let d = d_lo + (k as f64 + 0.5) * step;
                let n = lam + d;
                let log_w = poisson_log_pmf_large(lam, d) + step.ln();
                if log_w > -39.0 {
                    total += log_w.exp() * h(n);
                }
            }
            return total;
        }
        let mut log_w = -lam + lo * ln_lam - lgamma(lo + 1.0);
        let mut n = lo;
        while n <= hi {
            if log_w > -39.0 {
                total += log_w.exp() * h(n);
            } else if n > lam {
                break;
            }
            n += 1.0;
            log_w += ln_lam - n.ln();
        }
        total
    }
}

/// Exact Fisher information of the zero-inflated negative binomial in
/// `θ = (logit π, log μ, log α)`: `Σ_y p(y) s(y) s(y)^T` with the score `s`,
/// summed until the remaining mass is below 1e-12 (at most 20 000 terms). The
/// NB probabilities and digamma differences are updated incrementally, so each
/// term costs a few flops.
fn zinb_fisher(t: &[f64], f: &mut [f64]) {
    let pi = sigmoid(t[0].clamp(-CLAMP, CLAMP));
    let mu = t[1].clamp(-CLAMP, CLAMP).exp();
    let r = 1.0 / t[2].clamp(-CLAMP, CLAMP).exp();
    let mut acc = |w: f64, s: [f64; 3]| {
        for i in 0..3 {
            for j in 0..3 {
                f[i * 3 + j] += w * s[i] * s[j];
            }
        }
    };
    // y = 0.
    let ln_q = (r / (r + mu)).ln(); // log P_NB(0) = r ln q
    let mut log_nb = r * ln_q;
    let p0 = log_nb.exp();
    let s0 = pi + (1.0 - pi) * p0;
    let g_mu = |y: f64| r * (mu - y) / (r + mu);
    // d/d log α of the NB NLL, with psi_diff = ψ(y + r) - ψ(r).
    let g_alpha = |y: f64, psi_diff: f64| r * (psi_diff + ln_q + 1.0 - (r + y) / (r + mu));
    let k = (1.0 - pi) * p0 / s0;
    acc(
        s0,
        [
            -(1.0 - p0) * pi * (1.0 - pi) / s0,
            k * g_mu(0.0),
            k * g_alpha(0.0, 0.0),
        ],
    );
    let mut mass = s0;
    let ln_ratio = (mu / (r + mu)).ln();
    let mut psi_diff = 0.0;
    for yi in 1..=20_000u32 {
        let y = f64::from(yi);
        log_nb += ((y - 1.0 + r) / y).ln() + ln_ratio;
        psi_diff += 1.0 / (r + y - 1.0);
        let py = (1.0 - pi) * log_nb.exp();
        acc(py, [pi, g_mu(y), g_alpha(y, psi_diff)]);
        mass += py;
        if 1.0 - mass < 1e-12 && y > mu {
            break;
        }
    }
}

/// Solve the 3x3 system `a x = b` (row-major `a`) by Gaussian elimination with
/// partial pivoting; `None` when `a` is singular.
fn solve3(a: &[f64; MAX_PARAMS * MAX_PARAMS], b: &[f64; MAX_PARAMS]) -> Option<[f64; 3]> {
    let mut m = [[0.0; 4]; 3];
    for i in 0..3 {
        m[i][..3].copy_from_slice(&a[i * 3..i * 3 + 3]);
        m[i][3] = b[i];
    }
    for c in 0..3 {
        let piv = (c..3).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c].abs() < 1e-300 || !m[piv][c].is_finite() {
            return None;
        }
        m.swap(c, piv);
        for r in c + 1..3 {
            let f = m[r][c] / m[c][c];
            for k in c..4 {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let s: f64 = (r + 1..3).map(|k| m[r][k] * x[k]).sum();
        x[r] = (m[r][3] - s) / m[r][r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Quantile levels of the numerical CRPS.
pub const CRPS_LEVELS: usize = 400;

/// `log Φ(x)`, with the asymptotic expansion below -35 (where Φ underflows).
fn log_norm_cdf(x: f64) -> f64 {
    if x > -35.0 {
        norm_cdf(x).max(f64::MIN_POSITIVE).ln()
    } else {
        let x2 = x * x;
        -0.5 * x2 - (-x).ln() - 0.5 * LN_2PI + (1.0 - 1.0 / x2 + 3.0 / (x2 * x2)).ln()
    }
}

/// `log(1 + e^x)` without overflow.
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Distribution {
    /// Parse a lowercase name.
    pub fn parse(name: &str, df: Option<f64>, power: Option<f64>) -> Result<Self> {
        Ok(match name {
            "tweedie" => Self::Tweedie {
                power: power.unwrap_or(1.5),
            },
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
            "zero_inflated_poisson" => Self::ZeroInflatedPoisson,
            "zero_inflated_negative_binomial" | "zinb" => Self::ZeroInflatedNegativeBinomial,
            "logistic" => Self::Logistic,
            "loglogistic" => Self::LogLogistic,
            "inverse_gaussian" => Self::InverseGaussian,
            "lomax" | "pareto2" => Self::Lomax,
            "gumbel" => Self::Gumbel,
            "hurdle_gamma" => Self::Hurdle(Positive::Gamma),
            "hurdle_lognormal" => Self::Hurdle(Positive::LogNormal),
            "multivariate_normal" => Self::Multivariate(Multivariate {
                family: MvFamily::Normal,
                dim: 2,
            }),
            "multivariate_student_t" => Self::Multivariate(Multivariate {
                family: MvFamily::StudentT {
                    df: df.unwrap_or(3.0),
                },
                dim: 2,
            }),
            _ => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "unknown distribution '{name}'"
                )));
            }
        })
    }

    /// Number of parameters.
    pub fn n_params(&self) -> usize {
        match self {
            Self::Multivariate(m) => m.n_params(),
            Self::Poisson | Self::Exponential => 1,
            Self::ZeroInflatedNegativeBinomial | Self::Hurdle(_) => 3,
            _ => 2,
        }
    }

    /// Names of the natural (constrained) parameters returned by [`Self::natural_params`].
    pub fn param_names(&self) -> Vec<String> {
        let names: &[&str] = match self {
            Self::Multivariate(m) => return m.param_names(),
            Self::Normal | Self::StudentT { .. } => &["loc", "scale"],
            Self::LogNormal => &["mu", "sigma"],
            Self::Laplace => &["loc", "scale"],
            Self::Poisson => &["rate"],
            Self::NegativeBinomial => &["mu", "alpha"],
            Self::Exponential => &["scale"],
            Self::Gamma => &["shape", "rate"],
            Self::Weibull => &["shape", "scale"],
            Self::Beta => &["alpha", "beta"],
            Self::ZeroInflatedPoisson => &["zero_prob", "rate"],
            Self::ZeroInflatedNegativeBinomial => &["zero_prob", "mu", "alpha"],
            Self::Tweedie { .. } => &["mu", "dispersion"],
            Self::Hurdle(Positive::Gamma) => &["zero_prob", "shape", "rate"],
            Self::Hurdle(Positive::LogNormal) => &["zero_prob", "mu", "sigma"],
            Self::Logistic => &["loc", "scale"],
            Self::LogLogistic => &["mu", "s"],
            Self::InverseGaussian => &["mean", "shape"],
            Self::Lomax => &["shape", "scale"],
            Self::Gumbel => &["loc", "scale"],
        };
        names.iter().map(|s| s.to_string()).collect()
    }

    /// Check the support of the targets.
    pub fn validate(&self, y: &[f64]) -> Result<()> {
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        match self {
            Self::LogNormal
            | Self::Gamma
            | Self::Weibull
            | Self::Exponential
            | Self::LogLogistic
            | Self::InverseGaussian => {
                ensure_data!(y.iter().all(|&v| v > 0.0), "{self:?} target must be > 0")
            }
            Self::Lomax | Self::Hurdle(_) => {
                ensure_data!(y.iter().all(|&v| v >= 0.0), "{self:?} target must be >= 0")
            }
            Self::Tweedie { power } => {
                crate::error::ensure_param!(
                    *power > 1.0 && *power < 2.0,
                    "tweedie power must be in (1, 2)"
                );
                ensure_data!(y.iter().all(|&v| v >= 0.0), "tweedie target must be >= 0")
            }
            Self::Poisson
            | Self::NegativeBinomial
            | Self::ZeroInflatedPoisson
            | Self::ZeroInflatedNegativeBinomial => ensure_data!(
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
            Self::Multivariate(m) => {
                crate::error::ensure_param!(
                    m.dim >= 1,
                    "a multivariate distribution needs n_outputs >= 1"
                );
                if let MvFamily::StudentT { df } = m.family {
                    crate::error::ensure_param!(df > 0.0, "multivariate_student_t df must be > 0")
                }
                ensure_data!(
                    y.len() % m.dim == 0,
                    "target length {} is not a multiple of n_outputs {}",
                    y.len(),
                    m.dim
                );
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
            Self::Multivariate(m) => m.init(y),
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
            Self::ZeroInflatedPoisson => {
                // λ from the positive part's mean (ignoring zeros of the Poisson
                // part), then π matching the overall mean.
                let pos: Vec<f64> = y.iter().copied().filter(|&v| v > 0.0).collect();
                let lam = if pos.is_empty() {
                    1e-3
                } else {
                    (pos.iter().sum::<f64>() / pos.len() as f64 - 1.0).max(0.05)
                };
                let pi = (1.0 - mean / lam).clamp(0.01, 0.99);
                vec![(pi / (1.0 - pi)).ln(), lam.ln()]
            }
            Self::Hurdle(b) => hurdle::init(*b, y),
            Self::Tweedie { power } => {
                let mu = mean.max(1e-12);
                vec![mu.ln(), (var / mu.powf(*power)).max(1e-12).ln()]
            }
            Self::ZeroInflatedNegativeBinomial => {
                // NB moments on the whole sample give the zero mass the NB part
                // explains; the excess is π. Then μ and α from the moments of
                // the mixture: mean = (1-π) μ, var = (1-π) μ (1 + μ (π + α)).
                let m = mean.max(1e-12);
                let a0 = ((var - m) / (m * m)).max(1e-3);
                let r0 = 1.0 / a0;
                let p0 = (r0 / (r0 + m)).powf(r0);
                let zeros = y.iter().filter(|&&v| v == 0.0).count() as f64 / n;
                let pi = ((zeros - p0) / (1.0 - p0).max(1e-12)).clamp(0.01, 0.9);
                let mu = (m / (1.0 - pi)).max(1e-6);
                let alpha = ((var / ((1.0 - pi) * mu) - 1.0) / mu - pi).clamp(1e-3, 1e3);
                vec![(pi / (1.0 - pi)).ln(), mu.ln(), alpha.ln()]
            }
            Self::Logistic => vec![mean, (var.sqrt() * 3f64.sqrt() / std::f64::consts::PI).ln()],
            Self::LogLogistic => {
                let l: Vec<f64> = y.iter().map(|v| v.ln()).collect();
                let m = l.iter().sum::<f64>() / n;
                let v = (l.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).max(1e-12);
                vec![m, (v.sqrt() * 3f64.sqrt() / std::f64::consts::PI).ln()]
            }
            Self::InverseGaussian => {
                let mu = mean.max(1e-12);
                vec![mu.ln(), (mu.powi(3) / var).ln()]
            }
            Self::Lomax => {
                // Moments: α = 2 var / (var - mean²) when the tail is heavier than
                // the exponential's, else a large α (close to exponential).
                let m = mean.max(1e-12);
                let alpha = if var > m * m * 1.01 {
                    (2.0 * var / (var - m * m)).clamp(2.05, 1e3)
                } else {
                    50.0
                };
                vec![alpha.ln(), (m * (alpha - 1.0)).ln()]
            }
            Self::Gumbel => {
                let beta = (6.0 * var).sqrt() / std::f64::consts::PI;
                vec![mean - EULER * beta, beta.max(1e-12).ln()]
            }
        }
    }

    /// Negative log-likelihood of one observation.
    pub fn nll(&self, y: f64, t: &[f64]) -> f64 {
        match *self {
            Self::Multivariate(_) => f64::NAN,
            Self::Hurdle(b) => hurdle::nll(b, y, t),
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
            Self::ZeroInflatedPoisson => {
                let a = t[0].clamp(-CLAMP, CLAMP);
                let ll = t[1].clamp(-CLAMP, CLAMP);
                let lam = ll.exp();
                // log(1 - π) = -softplus(a), log π = -softplus(-a)
                if y == 0.0 {
                    // -log(π + (1-π) e^{-λ}) = softplus(a) - log(e^a + e^{-λ})
                    let (u, v) = (a, -lam);
                    let m = u.max(v);
                    softplus(a) - (m + ((u - m).exp() + (v - m).exp()).ln())
                } else {
                    softplus(a) + lam - y * ll + lgamma(y + 1.0)
                }
            }
            Self::Tweedie { power } => {
                let tw = Tweedie::new(power, t);
                if y == 0.0 {
                    tw.lambda
                } else {
                    let (log_w, _) = tw.series(y);
                    -log_w + y.ln() - tw.exponent(y)
                }
            }
            Self::ZeroInflatedNegativeBinomial => {
                let a = t[0].clamp(-CLAMP, CLAMP);
                let nb = Self::NegativeBinomial.nll(y, &t[1..3]);
                if y == 0.0 {
                    // -log(π + (1-π) p0) with log π = -softplus(-a),
                    // log(1-π) = -softplus(a), log p0 = -nb.
                    let (u, v) = (-softplus(-a), -softplus(a) - nb);
                    let m = u.max(v);
                    -(m + ((u - m).exp() + (v - m).exp()).ln())
                } else {
                    softplus(a) + nb
                }
            }
            Self::Logistic | Self::LogLogistic => {
                let log_y = matches!(self, Self::LogLogistic);
                let x = if log_y { y.ln() } else { y };
                let ls = t[1].clamp(-CLAMP, CLAMP);
                let z = (x - t[0]) * (-ls).exp();
                z + ls + 2.0 * softplus(-z) + if log_y { x } else { 0.0 }
            }
            Self::InverseGaussian => {
                let (lm, ll) = (t[0].clamp(-CLAMP, CLAMP), t[1].clamp(-CLAMP, CLAMP));
                let (mu, lam) = (lm.exp(), ll.exp());
                let r = y - mu;
                -0.5 * ll + 0.5 * LN_2PI + 1.5 * y.ln() + lam * r * r / (2.0 * mu * mu * y)
            }
            Self::Lomax => {
                let (la, ls) = (t[0].clamp(-CLAMP, CLAMP), t[1].clamp(-CLAMP, CLAMP));
                -la + ls + (la.exp() + 1.0) * (y * (-ls).exp()).ln_1p()
            }
            Self::Gumbel => {
                let lb = t[1].clamp(-CLAMP, CLAMP);
                let z = (y - t[0]) * (-lb).exp();
                lb + z + (-z).exp()
            }
        }
    }

    /// Gradient of the NLL with respect to `θ`.
    pub fn grad(&self, y: f64, t: &[f64], g: &mut [f64]) {
        match *self {
            Self::Multivariate(_) => g.iter_mut().for_each(|v| *v = f64::NAN),
            Self::Hurdle(b) => hurdle::grad(b, y, t, g),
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
            Self::ZeroInflatedPoisson => {
                let pi = sigmoid(t[0].clamp(-CLAMP, CLAMP));
                let lam = t[1].clamp(-CLAMP, CLAMP).exp();
                if y == 0.0 {
                    let el = (-lam).exp();
                    let p0 = pi + (1.0 - pi) * el;
                    g[0] = -(1.0 - el) * pi * (1.0 - pi) / p0;
                    g[1] = (1.0 - pi) * lam * el / p0;
                } else {
                    g[0] = pi;
                    g[1] = lam - y;
                }
            }
            Self::Tweedie { power } => {
                let tw = Tweedie::new(power, t);
                g[0] = (tw.mu - y) * tw.mu.powf(1.0 - power) / tw.phi;
                g[1] = if y == 0.0 {
                    -tw.lambda
                } else {
                    // d log W / d log φ = -(1 + a) E_w[j].
                    let (_, mean_j) = tw.series(y);
                    (1.0 + tw.shape) * mean_j + tw.exponent(y)
                };
            }
            Self::ZeroInflatedNegativeBinomial => {
                let pi = sigmoid(t[0].clamp(-CLAMP, CLAMP));
                Self::NegativeBinomial.grad(y, &t[1..3], &mut g[1..3]);
                if y == 0.0 {
                    let p0 = (-Self::NegativeBinomial.nll(0.0, &t[1..3])).exp();
                    let s0 = pi + (1.0 - pi) * p0;
                    g[0] = -(1.0 - p0) * pi * (1.0 - pi) / s0;
                    let f = (1.0 - pi) * p0 / s0;
                    g[1] *= f;
                    g[2] *= f;
                } else {
                    g[0] = pi;
                }
            }
            Self::Logistic | Self::LogLogistic => {
                let x = if matches!(self, Self::LogLogistic) {
                    y.ln()
                } else {
                    y
                };
                let s = t[1].clamp(-CLAMP, CLAMP).exp();
                let z = (x - t[0]) / s;
                let th = (0.5 * z).tanh();
                g[0] = -th / s;
                g[1] = 1.0 - z * th;
            }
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
            Self::InverseGaussian => {
                let mu = t[0].clamp(-CLAMP, CLAMP).exp();
                let lam = t[1].clamp(-CLAMP, CLAMP).exp();
                let r = y - mu;
                g[0] = -lam * r / (mu * mu);
                g[1] = -0.5 + lam * r * r / (2.0 * mu * mu * y);
            }
            Self::Lomax => {
                let alpha = t[0].clamp(-CLAMP, CLAMP).exp();
                let z = y * (-t[1].clamp(-CLAMP, CLAMP)).exp();
                g[0] = -1.0 + alpha * z.ln_1p();
                g[1] = 1.0 - (alpha + 1.0) * z / (1.0 + z);
            }
            Self::Gumbel => {
                let b = t[1].clamp(-CLAMP, CLAMP).exp();
                let z = (y - t[0]) / b;
                let w = 1.0 - (-z).exp();
                g[0] = -w / b;
                g[1] = 1.0 - z * w;
            }
        }
    }

    /// Fisher information `F(θ)` (row-major `p x p`). For the negative binomial the
    /// `log α` entry uses the observed squared score (empirical Fisher).
    pub fn fisher(&self, y: f64, t: &[f64], f: &mut [f64]) {
        f.iter_mut().for_each(|v| *v = 0.0);
        match *self {
            Self::Multivariate(m) => m.fisher(t, f),
            Self::Hurdle(b) => hurdle::fisher(b, y, t, f),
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
            Self::ZeroInflatedPoisson => {
                // Exact expectation: the zero term plus closed-form sums over y > 0.
                let pi = sigmoid(t[0].clamp(-CLAMP, CLAMP));
                let lam = t[1].clamp(-CLAMP, CLAMP).exp();
                let el = (-lam).exp();
                let p0 = pi + (1.0 - pi) * el;
                let g0a = -(1.0 - el) * pi * (1.0 - pi) / p0;
                let g0b = (1.0 - pi) * lam * el / p0;
                let q = (1.0 - pi) * (1.0 - el);
                f[0] = p0 * g0a * g0a + q * pi * pi;
                f[1] = p0 * g0a * g0b - pi * (1.0 - pi) * lam * el;
                f[2] = f[1];
                f[3] = p0 * g0b * g0b + (1.0 - pi) * (lam - lam * lam * el);
            }
            Self::ZeroInflatedNegativeBinomial => zinb_fisher(t, f),
            Self::Tweedie { power } => {
                // μ and φ are orthogonal. I(log μ) = μ^(2-p) / φ is exact; the
                // dispersion has no closed form: the zero term is exact
                // (score -λ) and the positive part takes the saddlepoint value
                // 1/2 of exponential dispersion models.
                let tw = Tweedie::new(power, t);
                let p0 = (-tw.lambda).exp();
                f[0] = tw.mu.powf(2.0 - power) / tw.phi;
                f[3] = p0 * tw.lambda * tw.lambda + 0.5 * (1.0 - p0);
            }
            Self::Logistic | Self::LogLogistic => {
                let s2 = (2.0 * t[1].clamp(-CLAMP, CLAMP)).exp();
                f[0] = 1.0 / (3.0 * s2);
                f[3] = (3.0 + std::f64::consts::PI.powi(2)) / 9.0;
            }
            Self::InverseGaussian => {
                // I(μ, λ) = diag(λ / μ³, 1 / (2 λ²)) in log coordinates.
                f[0] = (t[1].clamp(-CLAMP, CLAMP) - t[0].clamp(-CLAMP, CLAMP)).exp();
                f[3] = 0.5;
            }
            Self::Lomax => {
                let alpha = t[0].clamp(-CLAMP, CLAMP).exp();
                f[0] = 1.0;
                f[1] = -alpha / (alpha + 1.0);
                f[2] = f[1];
                f[3] = alpha / (alpha + 2.0);
            }
            Self::Gumbel => {
                let b = t[1].clamp(-CLAMP, CLAMP).exp();
                let c = 1.0 - EULER;
                f[0] = 1.0 / (b * b);
                f[1] = -c / b;
                f[2] = f[1];
                f[3] = std::f64::consts::PI.powi(2) / 6.0 + c * c;
            }
        }
    }

    /// Values per outcome (`d` for a multivariate distribution, else 1).
    pub fn target_dim(&self) -> usize {
        match self {
            Self::Multivariate(m) => m.dim,
            _ => 1,
        }
    }

    /// True for a multivariate distribution.
    pub fn is_multivariate(&self) -> bool {
        matches!(self, Self::Multivariate(_))
    }

    /// Negative log-likelihood of one outcome `y` (`target_dim` values).
    pub fn nll_row(&self, y: &[f64], t: &[f64]) -> f64 {
        match self {
            Self::Multivariate(m) => m.nll(y, t),
            _ => self.nll(y[0], t),
        }
    }

    /// Gradient of [`Self::nll_row`].
    pub fn grad_row(&self, y: &[f64], t: &[f64], g: &mut [f64]) {
        match self {
            Self::Multivariate(m) => m.grad(y, t, g),
            _ => self.grad(y[0], t, g),
        }
    }

    /// Natural gradient of [`Self::nll_row`].
    pub fn natural_grad_row(&self, y: &[f64], t: &[f64], out: &mut [f64]) {
        match self {
            Self::Multivariate(m) => m.natural_grad(y, t, out),
            _ => self.natural_grad(y[0], t, out),
        }
    }

    /// Mean of the outcome (`target_dim` values).
    pub fn mean_row(&self, t: &[f64]) -> Vec<f64> {
        match self {
            Self::Multivariate(m) => m.mean(t),
            _ => vec![self.mean(t)],
        }
    }

    /// Covariance of the outcome (`target_dim²` values, row-major).
    pub fn covariance_row(&self, t: &[f64]) -> Vec<f64> {
        match self {
            Self::Multivariate(m) => m.covariance(t),
            _ => vec![self.variance(t)],
        }
    }

    /// Natural gradient `F^{-1} ∇` (with a small ridge for stability).
    pub fn natural_grad(&self, y: f64, t: &[f64], out: &mut [f64]) {
        let mut g = [0.0; MAX_PARAMS];
        self.grad(y, t, &mut g[..self.n_params()]);
        self.precondition(y, t, &g, out);
    }

    /// Natural gradient of an interval-censored observation (`lo < Y <= hi`):
    /// the gradient of [`Self::nll_interval`] preconditioned by the Fisher
    /// information of the uncensored distribution (an approximation: the
    /// censored Fisher has no closed form).
    pub fn natural_grad_interval(&self, lo: f64, hi: f64, t: &[f64], out: &mut [f64]) {
        let mut g = [0.0; MAX_PARAMS];
        self.grad_interval(lo, hi, t, &mut g[..self.n_params()]);
        // The Fisher matrices of continuous distributions do not depend on `y`.
        self.precondition(0.0, t, &g, out);
    }

    /// `out = F(θ)^{-1} g`, with a small ridge for stability.
    ///
    /// The ridge is relative to the diagonal of `F` (Jacobi scaling): with
    /// `S = diag(F)^{-1/2}`, `out = S (S F S + εI)^{-1} S g`. An absolute ridge
    /// would depend on the units of `y`: for a normal location, `F = 1/σ²`
    /// equals a ridge of 1e-6 at `σ = 1000`, which halved every step there and
    /// all but froze the location for larger `σ`.
    fn precondition(&self, y: f64, t: &[f64], g: &[f64; MAX_PARAMS], out: &mut [f64]) {
        let p = self.n_params();
        let mut f = [0.0; MAX_PARAMS * MAX_PARAMS];
        self.fisher(y, t, &mut f[..p * p]);
        const RIDGE: f64 = 1e-6;
        // A zero (or non-finite) diagonal entry keeps unit scaling, i.e. an
        // absolute ridge on that parameter.
        let mut s = [1.0; MAX_PARAMS];
        for (i, si) in s.iter_mut().enumerate().take(p) {
            let d = f[i * p + i];
            if d.is_finite() && d > 0.0 {
                *si = 1.0 / d.sqrt();
            }
        }
        let mut h = [0.0; MAX_PARAMS];
        for i in 0..p {
            for j in 0..p {
                f[i * p + j] *= s[i] * s[j];
            }
            f[i * p + i] += RIDGE;
            h[i] = s[i] * g[i];
        }
        let mut z = [0.0; MAX_PARAMS];
        let solved = if p == 1 {
            z[0] = h[0] / f[0];
            true
        } else if p == 3 {
            solve3(&f, &h).map(|x| z[..3].copy_from_slice(&x)).is_some()
        } else {
            let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
            let det = a * d - b * c;
            z[0] = (d * h[0] - b * h[1]) / det;
            z[1] = (-c * h[0] + a * h[1]) / det;
            det.abs() >= 1e-300
        };
        for i in 0..p {
            out[i] = if solved { s[i] * z[i] } else { g[i] };
        }
    }

    /// Natural (constrained) parameters, in the order of [`Self::param_names`].
    pub fn natural_params(&self, t: &[f64]) -> Vec<f64> {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match self {
            Self::Multivariate(m) => m.natural_params(t),
            Self::Normal | Self::StudentT { .. } | Self::Laplace => vec![t[0], e(t[1])],
            Self::LogNormal => vec![t[0], e(t[1])],
            Self::Poisson | Self::Exponential => vec![e(t[0])],
            Self::NegativeBinomial | Self::Gamma | Self::Weibull | Self::Beta => {
                vec![e(t[0]), e(t[1])]
            }
            Self::ZeroInflatedPoisson => vec![sigmoid(t[0]), e(t[1])],
            Self::ZeroInflatedNegativeBinomial => vec![sigmoid(t[0]), e(t[1]), e(t[2])],
            Self::Tweedie { .. } => vec![e(t[0]), e(t[1])],
            Self::Hurdle(b) => hurdle::natural_params(*b, t),
            Self::Logistic | Self::LogLogistic | Self::Gumbel => vec![t[0], e(t[1])],
            Self::InverseGaussian | Self::Lomax => vec![e(t[0]), e(t[1])],
        }
    }

    /// Mean of the distribution (NaN when undefined).
    pub fn mean(&self, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match *self {
            Self::Multivariate(_) => f64::NAN,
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
            Self::ZeroInflatedPoisson => (1.0 - sigmoid(t[0])) * e(t[1]),
            Self::ZeroInflatedNegativeBinomial => (1.0 - sigmoid(t[0])) * e(t[1]),
            Self::Tweedie { .. } => e(t[0]),
            Self::Hurdle(b) => hurdle::mean(b, t),
            Self::Logistic => t[0],
            Self::LogLogistic => {
                // E[y] = e^μ · b / sin(b), b = π s, finite for s < 1.
                let b = std::f64::consts::PI * e(t[1]);
                if b < std::f64::consts::PI {
                    t[0].exp() * b / b.sin()
                } else {
                    f64::NAN
                }
            }
            Self::InverseGaussian => e(t[0]),
            Self::Lomax => {
                let alpha = e(t[0]);
                if alpha > 1.0 {
                    e(t[1]) / (alpha - 1.0)
                } else {
                    f64::NAN
                }
            }
            Self::Gumbel => t[0] + EULER * e(t[1]),
        }
    }

    /// Cumulative distribution function `P(Y <= y)`.
    pub fn cdf(&self, y: f64, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        if y.is_nan() {
            return f64::NAN;
        }
        match *self {
            Self::Multivariate(_) => f64::NAN,
            Self::Hurdle(b) => hurdle::cdf(b, y, t),
            Self::Normal => norm_cdf((y - t[0]) / e(t[1])),
            Self::LogNormal => {
                if y <= 0.0 {
                    0.0
                } else {
                    norm_cdf((y.ln() - t[0]) / e(t[1]))
                }
            }
            Self::Laplace => {
                let z = (y - t[0]) / e(t[1]);
                if z < 0.0 {
                    0.5 * z.exp()
                } else {
                    1.0 - 0.5 * (-z).exp()
                }
            }
            Self::StudentT { df } => student_t_cdf((y - t[0]) / e(t[1]), df),
            Self::Logistic => sigmoid((y - t[0]) / e(t[1])),
            Self::LogLogistic => {
                if y <= 0.0 {
                    0.0
                } else {
                    sigmoid((y.ln() - t[0]) / e(t[1]))
                }
            }
            Self::Exponential => {
                if y <= 0.0 {
                    0.0
                } else {
                    -(-y / e(t[0])).exp_m1()
                }
            }
            Self::Gamma => gamma_p(e(t[0]), e(t[1]) * y.max(0.0)),
            Self::Weibull => {
                if y <= 0.0 {
                    0.0
                } else {
                    -(-(y / e(t[1])).powf(e(t[0]))).exp_m1()
                }
            }
            Self::Beta => beta_inc(e(t[0]), e(t[1]), y.clamp(0.0, 1.0)),
            Self::Poisson => poisson_cdf(y, e(t[0])),
            Self::NegativeBinomial => nbinom_cdf(y, e(t[0]), 1.0 / e(t[1])),
            Self::InverseGaussian => {
                if y <= 0.0 {
                    0.0
                } else {
                    let (mu, lam) = (e(t[0]), e(t[1]));
                    let r = (lam / y).sqrt();
                    let (u, v) = (r * (y / mu - 1.0), r * (y / mu + 1.0));
                    (norm_cdf(u) + (2.0 * lam / mu + log_norm_cdf(-v)).exp()).min(1.0)
                }
            }
            Self::Lomax => {
                if y <= 0.0 {
                    0.0
                } else {
                    -(-e(t[0]) * (y / e(t[1])).ln_1p()).exp_m1()
                }
            }
            Self::Gumbel => (-(-(y - t[0]) / e(t[1])).exp()).exp(),
            Self::ZeroInflatedPoisson => {
                if y < 0.0 {
                    0.0
                } else {
                    let pi = sigmoid(t[0]);
                    pi + (1.0 - pi) * poisson_cdf(y, e(t[1]))
                }
            }
            Self::ZeroInflatedNegativeBinomial => {
                if y < 0.0 {
                    0.0
                } else {
                    let pi = sigmoid(t[0]);
                    pi + (1.0 - pi) * Self::NegativeBinomial.cdf(y, &t[1..3])
                }
            }
            Self::Tweedie { power } => {
                if y < 0.0 {
                    0.0
                } else {
                    let tw = Tweedie::new(power, t);
                    (-tw.lambda).exp() + tw.claims_sum(|n| gamma_p(n * tw.shape, y / tw.scale))
                }
            }
        }
    }

    /// `log P(Y > y)`, accurate in the right tail. Continuous distributions only
    /// (NaN for counts).
    pub fn log_sf(&self, y: f64, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        let ln = |v: f64| v.max(f64::MIN_POSITIVE).ln();
        match *self {
            Self::Multivariate(_) => f64::NAN,
            Self::Hurdle(b) => hurdle::log_sf(b, y, t),
            Self::Normal => ln(norm_cdf(-(y - t[0]) / e(t[1]))),
            Self::LogNormal if y <= 0.0 => 0.0,
            Self::LogNormal => ln(norm_cdf(-(y.ln() - t[0]) / e(t[1]))),
            Self::Laplace => {
                let z = (y - t[0]) / e(t[1]);
                if z < 0.0 {
                    (-0.5 * z.exp()).ln_1p()
                } else {
                    0.5f64.ln() - z
                }
            }
            Self::StudentT { df } => ln(student_t_cdf(-(y - t[0]) / e(t[1]), df)),
            Self::Logistic => -softplus((y - t[0]) / e(t[1])),
            Self::LogLogistic if y <= 0.0 => 0.0,
            Self::LogLogistic => -softplus((y.ln() - t[0]) / e(t[1])),
            Self::Exponential => -y.max(0.0) / e(t[0]),
            Self::Gamma => ln(gamma_q(e(t[0]), e(t[1]) * y.max(0.0))),
            Self::Weibull if y <= 0.0 => 0.0,
            Self::Weibull => -(y / e(t[1])).powf(e(t[0])),
            Self::Beta => ln(beta_inc(e(t[1]), e(t[0]), (1.0 - y).clamp(0.0, 1.0))),
            Self::InverseGaussian if y <= 0.0 => 0.0,
            Self::InverseGaussian => {
                let (mu, lam) = (e(t[0]), e(t[1]));
                let r = (lam / y).sqrt();
                let (u, v) = (r * (y / mu - 1.0), r * (y / mu + 1.0));
                ln(norm_cdf(-u) - (2.0 * lam / mu + log_norm_cdf(-v)).exp())
            }
            Self::Lomax => -e(t[0]) * (y.max(0.0) / e(t[1])).ln_1p(),
            Self::Gumbel => ln(-(-(-(y - t[0]) / e(t[1])).exp()).exp_m1()),
            Self::Tweedie { .. } if y < 0.0 => 0.0,
            Self::Tweedie { power } => {
                let tw = Tweedie::new(power, t);
                ln(tw.claims_sum(|n| gamma_q(n * tw.shape, y / tw.scale)))
            }
            Self::Poisson
            | Self::NegativeBinomial
            | Self::ZeroInflatedPoisson
            | Self::ZeroInflatedNegativeBinomial => f64::NAN,
        }
    }

    /// Support of the distribution as `(lower, upper)` bounds (open or closed).
    pub fn support(&self) -> (f64, f64) {
        match self {
            Self::Multivariate(_) => (f64::NEG_INFINITY, f64::INFINITY),
            Self::LogNormal
            | Self::Gamma
            | Self::Weibull
            | Self::Exponential
            | Self::LogLogistic
            | Self::InverseGaussian
            | Self::Lomax
            | Self::Poisson
            | Self::NegativeBinomial
            | Self::ZeroInflatedPoisson
            | Self::ZeroInflatedNegativeBinomial
            | Self::Tweedie { .. }
            | Self::Hurdle(_) => (0.0, f64::INFINITY),
            Self::Beta => (0.0, 1.0),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Check interval-censored observations `lo[i] < Y <= hi[i]` (continuous
    /// distributions only): `lo < hi` and the interval overlaps the support.
    /// `lo` may be `-inf` (or the support's lower bound) for left censoring and
    /// `hi` may be `+inf` for right censoring.
    pub fn validate_interval(&self, lo: f64, hi: f64) -> Result<()> {
        ensure_data!(
            !self.is_discrete(),
            "censored targets need a continuous distribution"
        );
        let (a, b) = self.support();
        ensure_data!(
            lo < hi && hi > a && lo < b && lo != f64::INFINITY && hi != f64::NEG_INFINITY,
            "censoring interval ({lo}, {hi}] is empty or outside the support of {self:?}"
        );
        Ok(())
    }

    /// Negative log-likelihood of an interval-censored observation,
    /// `-log P(lo < Y <= hi)`: right censoring is `hi = +inf` (`-log S(lo)`),
    /// left censoring `lo = -inf` or the support's lower bound (`-log F(hi)`).
    pub fn nll_interval(&self, lo: f64, hi: f64, t: &[f64]) -> f64 {
        if hi == f64::INFINITY {
            return -self.log_sf(lo, t);
        }
        // Bounds at or beyond the support's edges (e.g. `-inf`) are exact 0 / 1.
        let (a, b) = self.support();
        let f_lo = if lo <= a { 0.0 } else { self.cdf(lo, t) };
        let f_hi = if hi >= b { 1.0 } else { self.cdf(hi, t) };
        // In the right tail, differences of survival functions keep precision.
        let mass = if f_lo > 0.5 && hi < b {
            self.log_sf(lo, t).exp() - self.log_sf(hi, t).exp()
        } else {
            f_hi - f_lo
        };
        -mass.max(f64::MIN_POSITIVE).ln()
    }

    /// Gradient of [`Self::nll_interval`] w.r.t. `θ` (central differences).
    pub fn grad_interval(&self, lo: f64, hi: f64, t: &[f64], g: &mut [f64]) {
        let mut tt = [0.0; MAX_PARAMS];
        let p = self.n_params();
        tt[..p].copy_from_slice(&t[..p]);
        for j in 0..p {
            let h = 1e-5 * t[j].abs().max(1.0);
            tt[j] = t[j] + h;
            let up = self.nll_interval(lo, hi, &tt[..p]);
            tt[j] = t[j] - h;
            let down = self.nll_interval(lo, hi, &tt[..p]);
            tt[j] = t[j];
            g[j] = (up - down) / (2.0 * h);
        }
    }

    /// A point inside the interval `(lo, hi]` and the support, standing in for
    /// a censored outcome in moment-based initialisation.
    pub fn interval_representative(&self, lo: f64, hi: f64) -> f64 {
        let (a, b) = self.support();
        let lo_in = lo > a && lo.is_finite();
        match (lo_in, hi.is_finite() && hi < b) {
            (true, true) => 0.5 * (lo + hi),
            (true, false) => lo,
            (false, true) if a.is_finite() => 0.5 * (a + hi),
            (false, true) => hi,
            (false, false) if a.is_finite() && b.is_finite() => 0.5 * (a + b),
            (false, false) if a.is_finite() => a + 1.0,
            (false, false) => 0.0,
        }
    }

    /// Whether outcomes are integers (counts).
    pub fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::Poisson
                | Self::NegativeBinomial
                | Self::ZeroInflatedPoisson
                | Self::ZeroInflatedNegativeBinomial
        )
    }

    /// Quantile function: the smallest `y` with `P(Y <= y) >= p` (NaN for `p`
    /// outside `[0, 1]`).
    pub fn quantile(&self, p: f64, t: &[f64]) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        let positive = |median_guess: f64| {
            if p == 0.0 {
                0.0
            } else if p == 1.0 {
                f64::INFINITY
            } else {
                invert(|u| self.cdf(u.exp(), t), p, median_guess.max(1e-300).ln()).exp()
            }
        };
        match *self {
            Self::Multivariate(_) => f64::NAN,
            Self::Hurdle(b) => hurdle::quantile(b, p, t),
            Self::Normal => t[0] + e(t[1]) * norm_ppf(p),
            Self::LogNormal => (t[0] + e(t[1]) * norm_ppf(p)).exp(),
            Self::Laplace => {
                let b = e(t[1]);
                if p < 0.5 {
                    t[0] + b * (2.0 * p).ln()
                } else {
                    t[0] - b * (2.0 * (1.0 - p)).ln()
                }
            }
            Self::Logistic => t[0] + e(t[1]) * (p / (1.0 - p)).ln(),
            Self::LogLogistic => (t[0] + e(t[1]) * (p / (1.0 - p)).ln()).exp(),
            Self::Exponential => -e(t[0]) * (-p).ln_1p(),
            Self::Weibull => e(t[1]) * (-(-p).ln_1p()).powf(1.0 / e(t[0])),
            Self::StudentT { df } => {
                if p == 0.0 || p == 1.0 {
                    return if p == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                t[0] + e(t[1]) * invert(|z| student_t_cdf(z, df), p, 0.0)
            }
            Self::Gamma | Self::InverseGaussian => positive(self.mean(t)),
            Self::Tweedie { power } => {
                if p <= (-Tweedie::new(power, t).lambda).exp() {
                    0.0
                } else {
                    positive(self.mean(t))
                }
            }
            Self::Lomax => e(t[1]) * ((-p).ln_1p() * (-1.0 / e(t[0]))).exp_m1(),
            Self::Gumbel => t[0] - e(t[1]) * (-p.ln()).ln(),
            Self::Beta => {
                if p == 0.0 || p == 1.0 {
                    return p;
                }
                let (a, b) = (e(t[0]), e(t[1]));
                // Search on the logit scale; I_x(a, b) is increasing in x.
                sigmoid(invert(|u| beta_inc(a, b, sigmoid(u)), p, (a / b).ln()))
            }
            Self::Poisson
            | Self::NegativeBinomial
            | Self::ZeroInflatedPoisson
            | Self::ZeroInflatedNegativeBinomial => {
                if p == 1.0 {
                    return f64::INFINITY;
                }
                // Smallest k with cdf(k) >= p: double an upper bound, then bisect.
                if p == 0.0 || self.cdf(0.0, t) >= p {
                    return 0.0;
                }
                let mut hi = self.mean(t).max(1.0).ceil();
                while self.cdf(hi, t) < p && hi < 1e15 {
                    hi *= 2.0;
                }
                let mut lo = 0.0; // cdf(lo) < p <= cdf(hi)
                while hi - lo > 1.0 {
                    let mid = ((lo + hi) / 2.0).floor();
                    if mid <= lo || mid >= hi {
                        // Beyond 2^53 no integer lies between adjacent floats.
                        break;
                    }
                    if self.cdf(mid, t) >= p {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                hi
            }
        }
    }

    /// Continuous ranked probability score `∫ (F(x) - 1{x >= y})² dx` (lower is
    /// better; in the units of `y`). Closed forms for the normal, log-normal,
    /// Laplace, logistic, exponential and gamma distributions; otherwise the
    /// quantile representation `2 ∫₀¹ (1{y < q(u)} - u)(q(u) - y) du` by the
    /// midpoint rule on [`CRPS_LEVELS`] levels.
    pub fn crps(&self, y: f64, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
        match *self {
            Self::Multivariate(_) => f64::NAN,
            Self::Hurdle(b) => hurdle::crps(b, y, t),
            Self::Normal => {
                let s = e(t[1]);
                let z = (y - t[0]) / s;
                s * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * phi(z) - inv_sqrt_pi)
            }
            Self::LogNormal if y > 0.0 => {
                // Baran & Lerch (2015).
                let (mu, s) = (t[0], e(t[1]));
                let z = (y.ln() - mu) / s;
                y * (2.0 * norm_cdf(z) - 1.0)
                    - 2.0
                        * (mu + 0.5 * s * s).exp()
                        * (norm_cdf(z - s) + norm_cdf(s / std::f64::consts::SQRT_2) - 1.0)
            }
            Self::Laplace => {
                let b = e(t[1]);
                let z = ((y - t[0]) / b).abs();
                b * (z + (-z).exp() - 0.75)
            }
            Self::Logistic => {
                let s = e(t[1]);
                let z = (y - t[0]) / s;
                // -2 log F(z) = 2 softplus(-z).
                s * (z + 2.0 * softplus(-z) - 1.0)
            }
            Self::Exponential if y >= 0.0 => {
                let m = e(t[0]);
                y + 2.0 * m * (-y / m).exp_m1() + 0.5 * m
            }
            Self::Gamma if y >= 0.0 => {
                // Scheuerer & Möller (2015), shape a and rate b.
                let (a, b) = (e(t[0]), e(t[1]));
                let beta_half_a = (lgamma(0.5) + lgamma(a) - lgamma(a + 0.5)).exp();
                y * (2.0 * gamma_p(a, b * y) - 1.0)
                    - a / b * (2.0 * gamma_p(a + 1.0, b * y) - 1.0)
                    - 1.0 / (b * beta_half_a)
            }
            Self::Tweedie { .. } if y >= 0.0 => {
                // Quantiles cost a root search each: integrate
                // (F(x) - 1{x >= y})^2 directly with Simpson's rule in
                // u = x^(1/4), which smooths the x^(shape - 1) density at 0.
                let hi = self.quantile(1.0 - 1e-10, t).max(y);
                let simpson = |a: f64, b: f64, step: f64| {
                    const N: usize = 256;
                    let (ua, ub) = (a.powf(0.25), b.powf(0.25));
                    let h = (ub - ua) / N as f64;
                    let f = |u: f64| {
                        let x = u.powi(4);
                        (self.cdf(x, t) - step).powi(2) * 4.0 * u.powi(3)
                    };
                    let inner: f64 = (1..N)
                        .map(|i| f(ua + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
                        .sum();
                    (f(ua) + inner + f(ub)) * h / 3.0
                };
                simpson(0.0, y, 0.0) + simpson(y, hi, 1.0)
            }
            _ => {
                let m = CRPS_LEVELS as f64;
                let mut acc = 0.0;
                for i in 0..CRPS_LEVELS {
                    let u = (i as f64 + 0.5) / m;
                    let q = self.quantile(u, t);
                    let ind = if y < q { 1.0 } else { 0.0 };
                    acc += (ind - u) * (q - y);
                }
                2.0 * acc / m
            }
        }
    }

    /// Variance of the distribution (NaN when undefined).
    pub fn variance(&self, t: &[f64]) -> f64 {
        let e = |v: f64| v.clamp(-CLAMP, CLAMP).exp();
        match *self {
            Self::Multivariate(_) => f64::NAN,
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
            Self::ZeroInflatedPoisson => {
                let (pi, lam) = (sigmoid(t[0]), e(t[1]));
                (1.0 - pi) * lam * (1.0 + pi * lam)
            }
            Self::Tweedie { power } => e(t[1]) * e(t[0]).powf(power),
            Self::Hurdle(b) => hurdle::variance(b, t),
            Self::ZeroInflatedNegativeBinomial => {
                let (pi, mu, alpha) = (sigmoid(t[0]), e(t[1]), e(t[2]));
                (1.0 - pi) * mu * (1.0 + mu * (pi + alpha))
            }
            Self::Logistic => e(2.0 * t[1]) * std::f64::consts::PI.powi(2) / 3.0,
            Self::LogLogistic => {
                // e^{2μ} (2b / sin 2b - b² / sin² b), finite for s < 1/2.
                let b = std::f64::consts::PI * e(t[1]);
                if 2.0 * b < std::f64::consts::PI {
                    (2.0 * t[0]).exp() * (2.0 * b / (2.0 * b).sin() - (b / b.sin()).powi(2))
                } else {
                    f64::NAN
                }
            }
            Self::InverseGaussian => e(3.0 * t[0] - t[1]),
            Self::Lomax => {
                let (alpha, sigma) = (e(t[0]), e(t[1]));
                if alpha > 2.0 {
                    sigma * sigma * alpha / ((alpha - 1.0).powi(2) * (alpha - 2.0))
                } else {
                    f64::NAN
                }
            }
            Self::Gumbel => e(2.0 * t[1]) * std::f64::consts::PI.powi(2) / 6.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claims_sum_midpoint_rule_matches_the_exact_sum() {
        // λ ≈ 16 000: the window is wider than CLAIM_TERMS, so the midpoint rule runs.
        let tw = Tweedie::new(1.5, &[10.0, -4.0]);
        assert!(24.0 * tw.lambda.sqrt() > CLAIM_TERMS, "{}", tw.lambda);
        let y = tw.mu * 1.01;
        let h = |n: f64| gamma_q(n * tw.shape, y / tw.scale);
        let exact: f64 = (1..100_000)
            .map(|n| {
                let n = n as f64;
                (-tw.lambda + n * tw.lambda.ln() - lgamma(n + 1.0)).exp() * h(n)
            })
            .sum();
        let approx = tw.claims_sum(h);
        assert!((approx - exact).abs() < 1e-10, "{approx} vs {exact}");
        // Total mass at the largest λ the clamps allow (~6e19).
        let big = Tweedie::new(1.5, &[CLAMP, -CLAMP]);
        let mass = big.claims_sum(|_| 1.0);
        assert!((mass - 1.0).abs() < 1e-10, "{mass} at λ = {}", big.lambda);
    }

    #[test]
    fn extreme_parameters_end_every_search() {
        // NaN parameters used to cost a full series per evaluation, thousands of
        // times per quantile; huge counts made `n + 1 == n` loops spin forever.
        let nan = [f64::NAN, f64::NAN, f64::NAN];
        for d in [
            Distribution::Gamma,
            Distribution::Tweedie { power: 1.5 },
            Distribution::Beta,
            Distribution::StudentT { df: 3.0 },
        ] {
            assert!(d.quantile(0.5, &nan).is_nan(), "{d:?}");
        }
        for d in ALL {
            let _ = d.quantile(0.5, &nan); // returns
        }
        // The largest Tweedie mean and smallest dispersion: λ ≈ 1e19.
        let tw = Distribution::Tweedie { power: 1.5 };
        assert!(tw.cdf(1e13, &[CLAMP, -CLAMP, 0.0]).is_finite());
        let q = Distribution::Poisson.quantile(0.5, &[CLAMP, 0.0, 0.0]);
        assert!((q / CLAMP.exp() - 1.0).abs() < 1e-6, "{q}");
    }

    /// Distributions with a point mass at zero.
    fn has_atom(d: &Distribution) -> bool {
        matches!(d, Distribution::Tweedie { .. } | Distribution::Hurdle(_))
    }

    const ALL: [Distribution; 20] = [
        Distribution::Normal,
        Distribution::LogNormal,
        Distribution::Laplace,
        Distribution::StudentT { df: 3.0 },
        Distribution::Poisson,
        Distribution::NegativeBinomial,
        Distribution::Exponential,
        Distribution::Gamma,
        Distribution::Weibull,
        Distribution::Beta,
        Distribution::ZeroInflatedPoisson,
        Distribution::Logistic,
        Distribution::LogLogistic,
        Distribution::InverseGaussian,
        Distribution::Lomax,
        Distribution::Gumbel,
        Distribution::ZeroInflatedNegativeBinomial,
        Distribution::Tweedie { power: 1.5 },
        Distribution::Hurdle(Positive::Gamma),
        Distribution::Hurdle(Positive::LogNormal),
    ];

    #[test]
    fn quantile_inverts_cdf() {
        let thetas: [&[f64]; 3] = [&[0.3, -0.4, 0.2], &[1.2, 0.5, -0.3], &[-0.7, 0.1, 0.4]];
        for d in ALL {
            for t in thetas {
                let t = &t[..d.n_params()];
                for p in [0.001, 0.05, 0.3, 0.5, 0.8, 0.975, 0.9999] {
                    let q = d.quantile(p, t);
                    assert!(q.is_finite(), "{d:?} {t:?} {p}: {q}");
                    if has_atom(&d) && d.cdf(0.0, t) >= p {
                        // Point mass at zero.
                        assert_eq!(q, 0.0, "{d:?} {p}");
                    } else if d.is_discrete() {
                        assert_eq!(q, q.floor());
                        assert!(d.cdf(q, t) >= p - 1e-12, "{d:?} {p}");
                        assert!(q == 0.0 || d.cdf(q - 1.0, t) < p, "{d:?} {p}");
                    } else {
                        let c = d.cdf(q, t);
                        assert!((c - p).abs() < 1e-9 * p.max(1e-3), "{d:?} {t:?} {p}: {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn log_survival_matches_the_cdf_and_stays_finite_in_the_tail() {
        let thetas: [&[f64]; 3] = [&[0.3, -0.4, 0.2], &[1.2, 0.5, -0.3], &[-0.7, 0.1, 0.4]];
        for d in ALL.iter().filter(|d| !d.is_discrete()) {
            for t in thetas {
                let t = &t[..d.n_params()];
                for p in [0.01, 0.3, 0.5, 0.9, 0.999] {
                    if has_atom(d) && d.cdf(0.0, t) >= p {
                        continue; // inside the point mass at zero
                    }
                    let q = d.quantile(p, t);
                    let ls = d.log_sf(q, t);
                    assert!((ls - (1.0 - p).ln()).abs() < 1e-7, "{d:?} {t:?} {p}: {ls}");
                }
                // Far in the right tail: 1 - cdf underflows, log_sf does not.
                let far = d.quantile(1.0 - 1e-12, t);
                let far = if matches!(d, Distribution::Beta) {
                    far
                } else {
                    far + 10.0 * (far - d.quantile(0.5, t)).abs()
                };
                let ls = d.log_sf(far, t);
                assert!(ls.is_finite() && ls < -20.0, "{d:?} {t:?}: {ls}");
                // The censored gradient is that of -log S.
                let mut g = [0.0; MAX_PARAMS];
                let y = d.quantile(0.7, t);
                d.grad_interval(y, f64::INFINITY, t, &mut g[..t.len()]);
                for j in 0..t.len() {
                    let mut tp = t.to_vec();
                    tp[j] += 1e-4;
                    let mut tm = t.to_vec();
                    tm[j] -= 1e-4;
                    let inf = f64::INFINITY;
                    let num = (d.nll_interval(y, inf, &tp) - d.nll_interval(y, inf, &tm)) / 2e-4;
                    assert!((g[j] - num).abs() < 1e-5 * num.abs().max(1.0), "{d:?} {j}");
                }
            }
        }
        // Closed form: exponential, -log S = y / scale.
        let mut g = [0.0];
        Distribution::Exponential.grad_interval(2.0, f64::INFINITY, &[0.5], &mut g);
        assert!((g[0] + 2.0 * (-0.5f64).exp()).abs() < 1e-8);
    }

    #[test]
    fn negative_binomial_cdf_tends_to_poisson() {
        // alpha -> 0 (r -> inf): the incomplete beta was 3e-4 off at r = 3e12.
        let mu = 2.9_f64;
        for alpha in [1e-13_f64, 1e-9] {
            for k in [0.0, 2.0, 5.0, 12.0] {
                let nb = Distribution::NegativeBinomial.cdf(k, &[mu.ln(), alpha.ln()]);
                let po = poisson_cdf(k, mu);
                assert!((nb - po).abs() < 1e-8 * po, "{alpha} {k}: {nb} vs {po}");
            }
        }
        // Both formulas agree where they meet.
        let r = 1.0001e4;
        for k in [0.0, 3.0, 9.0] {
            let sum = nbinom_cdf(k, mu, r);
            let beta = beta_inc(r, k + 1.0, r / (r + mu));
            assert!((sum - beta).abs() < 1e-10, "{k}: {sum} vs {beta}");
        }
    }

    #[test]
    fn natural_gradient_ridge_is_relative() {
        // The natural gradient of a normal location is the residual whatever
        // the scale (an absolute ridge of 1e-6 shrank it 100x at sigma = 1e4).
        let mut out = [0.0; 2];
        for sigma in [1e-4_f64, 1.0, 1e4, 1e8] {
            Distribution::Normal.natural_grad(3.0 * sigma, &[0.0, sigma.ln()], &mut out);
            assert!(
                (out[0] + 3.0 * sigma).abs() < 1e-5 * sigma,
                "{sigma}: {out:?}"
            );
            assert!((out[1] + 4.0).abs() < 1e-5, "{sigma}: {out:?}");
        }
    }

    #[test]
    fn cdf_matches_numerical_integration_of_the_density() {
        // ∫ exp(-nll) up to the median-ish quantile equals the cdf there.
        let t = [0.4_f64, -0.3, 0.2];
        for d in ALL {
            let t = &t[..d.n_params()];
            if d.is_discrete() {
                let k = d.quantile(0.6, t);
                let total: f64 = (0..=k as usize).map(|j| (-d.nll(j as f64, t)).exp()).sum();
                assert!((total - d.cdf(k, t)).abs() < 1e-10, "{d:?}");
                continue;
            }
            let (a, b) = (d.quantile(1e-7, t), d.quantile(0.6, t));
            let a = if matches!(d, Distribution::Beta) {
                1e-9
            } else {
                a
            };
            let steps = 200_000;
            let h = (b - a) / steps as f64;
            let integral: f64 = (0..steps)
                .map(|i| (-d.nll(a + (i as f64 + 0.5) * h, t)).exp())
                .sum::<f64>()
                * h;
            let expected = d.cdf(b, t) - d.cdf(a, t);
            assert!(
                (integral - expected).abs() < 2e-4,
                "{d:?}: {integral} vs {expected}"
            );
        }
    }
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
            (
                Distribution::ZeroInflatedPoisson,
                vec![-0.4, 0.6],
                vec![0.0, 1.0, 4.0],
            ),
            (
                Distribution::ZeroInflatedNegativeBinomial,
                vec![-0.4, 0.9, -0.5],
                vec![0.0, 1.0, 7.0],
            ),
            (
                Distribution::Tweedie { power: 1.5 },
                vec![0.3, -0.2],
                vec![0.0, 0.7, 3.0],
            ),
            (
                Distribution::Tweedie { power: 1.2 },
                vec![1.5, 0.4],
                vec![0.0, 0.2, 12.0],
            ),
            (
                Distribution::Logistic,
                vec![0.3, -0.2],
                vec![-2.0, 0.5, 3.0],
            ),
            (
                Distribution::LogLogistic,
                vec![0.3, -0.7],
                vec![0.2, 1.0, 5.0],
            ),
            (
                Distribution::InverseGaussian,
                vec![0.4, 0.9],
                vec![0.3, 1.5, 6.0],
            ),
            (Distribution::Lomax, vec![0.8, 0.2], vec![0.0, 0.7, 30.0]),
            (Distribution::Gumbel, vec![0.5, -0.3], vec![-1.0, 0.5, 4.0]),
            (
                Distribution::Hurdle(Positive::Gamma),
                vec![-0.6, 0.7, 0.2],
                vec![0.0, 0.4, 3.0],
            ),
            (
                Distribution::Hurdle(Positive::LogNormal),
                vec![0.4, 0.3, -0.2],
                vec![0.0, 0.8, 4.0],
            ),
        ]
    }

    /// Closed-form CRPS against the quantile representation, and CRPS against
    /// `E|Y - y| - E|Y - Y'| / 2` for the numerical ones (normal, by symmetry).
    #[test]
    fn crps_closed_forms_match_the_quantile_integral() {
        let numeric = |d: &Distribution, y: f64, t: &[f64]| {
            // Tweedie quantiles are root searches: fewer levels.
            let m = if has_atom(d) { 1_500 } else { 20_000 };
            let mut acc = 0.0;
            for i in 0..m {
                let u = (i as f64 + 0.5) / m as f64;
                let q = d.quantile(u, t);
                acc += (if y < q { 1.0 } else { 0.0 } - u) * (q - y);
            }
            2.0 * acc / m as f64
        };
        let cases = [
            (Distribution::Normal, vec![0.3, -0.2], vec![-2.0, 0.1, 1.5]),
            (
                Distribution::LogNormal,
                vec![0.2, -0.5],
                vec![0.3, 1.0, 4.0],
            ),
            (Distribution::Laplace, vec![0.3, 0.1], vec![-2.0, 0.3, 2.0]),
            (
                Distribution::Logistic,
                vec![0.3, -0.2],
                vec![-2.0, 0.5, 3.0],
            ),
            (Distribution::Exponential, vec![0.4], vec![0.0, 0.5, 4.0]),
            (Distribution::Gamma, vec![0.7, 0.2], vec![0.2, 1.5, 6.0]),
            (
                Distribution::Hurdle(Positive::Gamma),
                vec![-0.6, 0.7, 0.2],
                vec![0.0, 0.4, 3.0],
            ),
            (
                Distribution::Hurdle(Positive::LogNormal),
                vec![0.4, 0.3, -0.2],
                vec![0.0, 0.8, 4.0],
            ),
        ];
        for (d, t, ys) in cases {
            for y in ys {
                let (closed, num) = (d.crps(y, &t), numeric(&d, y, &t));
                assert!(
                    (closed - num).abs() < 2e-3 * (1.0 + num.abs()),
                    "{d:?} y={y}: {closed} vs {num}"
                );
            }
        }
        // The default rule is accurate for the numerical families too.
        for (d, t, ys) in all() {
            for y in ys {
                let (fast, fine) = (d.crps(y, &t), numeric(&d, y, &t));
                assert!(fast >= 0.0, "{d:?}");
                assert!(
                    (fast - fine).abs() < 0.02 * (1.0 + fine.abs()),
                    "{d:?} y={y}: {fast} vs {fine}"
                );
            }
        }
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
                Distribution::ZeroInflatedPoisson,
                vec![-0.4, 0.6],
                Box::new(|r: &mut Rng| {
                    let pi = 1.0 / (1.0 + 0.4f64.exp());
                    if r.next_f64() < pi {
                        return 0.0;
                    }
                    // Knuth's Poisson sampler.
                    let limit = (-(0.6f64.exp())).exp();
                    let (mut k, mut p) = (0.0, r.next_f64());
                    while p > limit {
                        k += 1.0;
                        p *= r.next_f64();
                    }
                    k
                }),
            ),
            (
                Distribution::LogLogistic,
                vec![0.3, -0.7],
                Box::new(|r: &mut Rng| {
                    let u = r.next_f64().clamp(1e-300, 1.0 - 1e-16);
                    (0.3 + (-0.7f64).exp() * (u / (1.0 - u)).ln()).exp()
                }),
            ),
            (
                Distribution::InverseGaussian,
                vec![0.4, 0.9],
                Box::new(|r: &mut Rng| {
                    // Michael, Schucany & Haas (1976).
                    let (mu, lam) = (0.4f64.exp(), 0.9f64.exp());
                    let v = r.normal().powi(2);
                    let x = mu + mu * mu * v / (2.0 * lam)
                        - mu / (2.0 * lam) * (4.0 * mu * lam * v + mu * mu * v * v).sqrt();
                    if r.next_f64() <= mu / (mu + x) {
                        x
                    } else {
                        mu * mu / x
                    }
                }),
            ),
            (
                Distribution::Lomax,
                vec![0.8, 0.2],
                Box::new(|r: &mut Rng| {
                    let (alpha, sigma) = (0.8f64.exp(), 0.2f64.exp());
                    sigma * ((1.0 - r.next_f64()).powf(-1.0 / alpha) - 1.0)
                }),
            ),
            (
                Distribution::Gumbel,
                vec![0.5, -0.3],
                Box::new(|r: &mut Rng| {
                    let u = r.next_f64().clamp(1e-300, 1.0 - 1e-16);
                    0.5 - (-0.3f64).exp() * (-u.ln()).ln()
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
            (
                Distribution::Tweedie { power: 1.5 },
                vec![0.4, -0.3],
                Box::new(|r: &mut Rng| {
                    // p = 1.5: Poisson(λ) exponential claims (gamma shape 1).
                    let (mu, phi) = (0.4f64.exp(), (-0.3f64).exp());
                    let lam = mu.sqrt() / (phi * 0.5);
                    let scale = phi * 0.5 * mu.sqrt();
                    let limit = (-lam).exp();
                    let (mut total, mut p) = (0.0, r.next_f64());
                    while p > limit {
                        total -= scale * (1.0 - r.next_f64()).ln();
                        p *= r.next_f64();
                    }
                    total
                }),
            ),
            (
                Distribution::ZeroInflatedNegativeBinomial,
                vec![-0.4, 0.9, 0.5f64.ln()],
                Box::new(|r: &mut Rng| {
                    let pi = 1.0 / (1.0 + 0.4f64.exp());
                    if r.next_f64() < pi {
                        return 0.0;
                    }
                    // NB(μ, α = 1/2) = sum of r = 2 geometric failure counts
                    // with success probability r / (r + μ).
                    let q = 2.0 / (2.0 + 0.9f64.exp());
                    let geo = |r: &mut Rng| ((1.0 - r.next_f64()).ln() / (1.0 - q).ln()).floor();
                    geo(r) + geo(r)
                }),
            ),
            (
                Distribution::Hurdle(Positive::LogNormal),
                vec![-0.4, 0.3, -0.2],
                Box::new(|r: &mut Rng| {
                    let pi = 1.0 / (1.0 + 0.4f64.exp());
                    if r.next_f64() < pi {
                        0.0
                    } else {
                        (0.3 + (-0.2f64).exp() * r.normal()).exp()
                    }
                }),
            ),
        ];
        for (d, t, sampler) in cases {
            let n = 200_000;
            let p = d.n_params();
            let mut acc = [0.0; MAX_PARAMS * MAX_PARAMS];
            let mut g = [0.0; MAX_PARAMS];
            for _ in 0..n {
                let y = sampler(&mut rng);
                d.grad(y, &t, &mut g[..p]);
                for i in 0..p {
                    for j in 0..p {
                        acc[i * p + j] += g[i] * g[j];
                    }
                }
            }
            let mut f = [0.0; MAX_PARAMS * MAX_PARAMS];
            d.fisher(1.0, &t, &mut f[..p * p]);
            // Only I(log μ) and the zero cross terms are exact for the Tweedie.
            let exact = |i: usize| !matches!(d, Distribution::Tweedie { .. }) || i < 3;
            for i in (0..p * p).filter(|&i| exact(i)) {
                let mc = acc[i] / n as f64;
                assert!(
                    (mc - f[i]).abs() < 0.05 * (1.0 + f[i].abs()),
                    "{d:?} F[{i}]: mc {mc} vs {}",
                    f[i]
                );
            }
        }
    }

    #[test]
    fn tweedie_density_integrates_to_one_with_the_right_moments() {
        for (power, t) in [(1.5, [0.3, -0.2]), (1.2, [1.5, 0.4]), (1.8, [-0.5, 0.6])] {
            let d = Distribution::Tweedie { power };
            let p0 = (-d.nll(0.0, &t)).exp();
            assert!((p0 - d.cdf(0.0, &t)).abs() < 1e-14);
            // y = top v^4 removes the y^(shape - 1) singularity at 0.
            let top = d.quantile(1.0 - 1e-13, &t);
            let steps = 40_000;
            let h = 1.0 / steps as f64;
            let (mut mass, mut m1, mut m2) = (p0, 0.0, 0.0);
            for i in 0..steps {
                let v = (i as f64 + 0.5) * h;
                let y = top * v.powi(4);
                let f = (-d.nll(y, &t)).exp() * 4.0 * top * v.powi(3) * h;
                mass += f;
                m1 += f * y;
                m2 += f * y * y;
            }
            let (mean, var) = (d.mean(&t), d.variance(&t));
            assert!((mass - 1.0).abs() < 1e-4, "{power}: mass {mass}");
            assert!(
                (m1 / mean - 1.0).abs() < 1e-3,
                "{power}: mean {m1} vs {mean}"
            );
            assert!(((m2 - m1 * m1) / var - 1.0).abs() < 5e-3, "{power}: var");
            // The cdf is the integral of the density (plus the atom).
            let q = d.quantile(0.7, &t);
            let n = 20_000;
            let part: f64 = (0..n)
                .map(|i| {
                    let v = (i as f64 + 0.5) / n as f64;
                    (-d.nll(q * v.powi(4), &t)).exp() * 4.0 * q * v.powi(3) / n as f64
                })
                .sum();
            assert!((p0 + part - 0.7).abs() < 1e-4, "{power}: {}", p0 + part);
        }
    }
}
