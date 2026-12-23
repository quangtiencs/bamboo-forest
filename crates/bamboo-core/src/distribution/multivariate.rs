//! Multivariate normal and Student-t distributions for multi-output probabilistic
//! regression.
//!
//! `θ = (μ, L)`: the location `μ ∈ R^d` and the lower-triangular Cholesky factor
//! `L` of the precision (inverse scale) matrix, `Σ⁻¹ = L Lᵀ`, with the logarithm of
//! its diagonal (NGBoost's `MultivariateNormal` parameterisation). Every `θ` is a
//! valid distribution, and the score is simple in the whitened residual
//! `z = Lᵀ (y − μ)`:
//!
//! * normal: `−log p = d/2 log 2π − Σ log L_ii + |z|² / 2`;
//! * Student-t with `ν` degrees of freedom:
//!   `−log p = c(ν, d) − Σ log L_ii + (ν + d)/2 · log(1 + |z|²/ν)`.
//!
//! The Fisher information is block diagonal (location / Cholesky factor). With
//! `M = L⁻ᵀ`, `Σ = M Mᵀ` and `c = (ν + d)/(ν + d + 2)` (`c = 1` for the normal),
//! it is `c Σ⁻¹` for `μ` and, for entries `L_ij`, `L_kl` (`i ≥ j`, `k ≥ l`),
//! `c (δ_jl Σ_ik + M_il M_kj) − (1 − c) M_ij M_kl` (the moments of a uniform
//! vector on the sphere give the Student-t case, Lange, Little & Taylor 1989). The
//! natural gradient of `μ` has the closed form `(w / c)(μ − y)` (`w = 1` for the
//! normal, `(ν + d)/(ν + |z|²)` for the Student-t); the one of `L` solves a
//! `d(d+1)/2` system per row.

use super::special::lgamma;

const LN_PI: f64 = 1.144_729_885_849_400_2;
const CLAMP: f64 = 30.0;

/// Family of a multivariate distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MvFamily {
    Normal,
    StudentT { df: f64 },
}

/// A `dim`-dimensional normal or Student-t distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multivariate {
    pub family: MvFamily,
    pub dim: usize,
}

/// Index of `L_ij` (`j ≤ i`) among the factor parameters (lower triangle, row-major).
#[inline]
fn tri(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Cholesky factor (lower, row-major) of the symmetric positive-definite `a`,
/// with jitter added to the diagonal until it succeeds.
pub(crate) fn cholesky(a: &[f64], d: usize) -> Vec<f64> {
    let scale = (0..d).map(|i| a[i * d + i].abs()).fold(0.0, f64::max);
    let mut jitter = 0.0;
    loop {
        let mut l = vec![0.0; d * d];
        let mut ok = true;
        'outer: for i in 0..d {
            for j in 0..=i {
                let mut s = a[i * d + j] + if i == j { jitter } else { 0.0 };
                for k in 0..j {
                    s -= l[i * d + k] * l[j * d + k];
                }
                if i == j {
                    if s <= 0.0 || !s.is_finite() {
                        ok = false;
                        break 'outer;
                    }
                    l[i * d + i] = s.sqrt();
                } else {
                    l[i * d + j] = s / l[j * d + j];
                }
            }
        }
        if ok {
            return l;
        }
        jitter = if jitter == 0.0 {
            1e-10 * scale.max(1e-300)
        } else {
            jitter * 10.0
        };
        if jitter > 1e300 {
            let mut eye = vec![0.0; d * d];
            (0..d).for_each(|i| eye[i * d + i] = 1.0);
            return eye;
        }
    }
}

/// Inverse of the lower-triangular `l` (lower, row-major).
fn lower_inverse(l: &[f64], d: usize) -> Vec<f64> {
    let mut inv = vec![0.0; d * d];
    for j in 0..d {
        inv[j * d + j] = 1.0 / l[j * d + j];
        for i in j + 1..d {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * d + k] * inv[k * d + j];
            }
            inv[i * d + j] = -s / l[i * d + i];
        }
    }
    inv
}

/// Solve `a x = b` for the symmetric positive-definite `a` (n × n).
fn spd_solve(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let l = cholesky(a, n);
    let mut x = b.to_vec();
    for i in 0..n {
        let mut s = x[i];
        for k in 0..i {
            s -= l[i * n + k] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in i + 1..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

impl Multivariate {
    /// Number of parameters, `d + d(d+1)/2`.
    pub fn n_params(&self) -> usize {
        self.dim + self.dim * (self.dim + 1) / 2
    }

    /// `(ν + d)/(ν + d + 2)` (1 for the normal).
    fn c(&self) -> f64 {
        match self.family {
            MvFamily::Normal => 1.0,
            MvFamily::StudentT { df } => {
                let a = df + self.dim as f64;
                a / (a + 2.0)
            }
        }
    }

    /// Factor `L` (lower, row-major `d × d`) from `θ`.
    fn factor(&self, t: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..i {
                l[i * d + j] = t[d + tri(i, j)];
            }
            l[i * d + i] = t[d + tri(i, i)].clamp(-CLAMP, CLAMP).exp();
        }
        l
    }

    /// Residual `r = y − μ`, whitened residual `z = Lᵀ r` and `L`.
    fn whiten(&self, y: &[f64], t: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d = self.dim;
        let l = self.factor(t);
        let r: Vec<f64> = (0..d).map(|i| y[i] - t[i]).collect();
        let z: Vec<f64> = (0..d)
            .map(|j| (j..d).map(|i| l[i * d + j] * r[i]).sum())
            .collect();
        (r, z, l)
    }

    /// Score weight `w` of the whitened residual.
    fn weight(&self, z2: f64) -> f64 {
        match self.family {
            MvFamily::Normal => 1.0,
            MvFamily::StudentT { df } => (df + self.dim as f64) / (df + z2),
        }
    }

    /// Negative log-likelihood of the outcome `y` (length `d`).
    pub fn nll(&self, y: &[f64], t: &[f64]) -> f64 {
        let d = self.dim;
        let (_, z, _) = self.whiten(y, t);
        let z2: f64 = z.iter().map(|v| v * v).sum();
        let log_det: f64 = (0..d).map(|i| t[d + tri(i, i)].clamp(-CLAMP, CLAMP)).sum();
        let df_ = d as f64;
        match self.family {
            MvFamily::Normal => 0.5 * df_ * super::LN_2PI - log_det + 0.5 * z2,
            MvFamily::StudentT { df } => {
                lgamma(0.5 * df) - lgamma(0.5 * (df + df_)) + 0.5 * df_ * (df.ln() + LN_PI)
                    - log_det
                    + 0.5 * (df + df_) * (z2 / df).ln_1p()
            }
        }
    }

    /// Gradient of [`Self::nll`] with respect to `θ`.
    pub fn grad(&self, y: &[f64], t: &[f64], g: &mut [f64]) {
        let d = self.dim;
        let (r, z, l) = self.whiten(y, t);
        let w = self.weight(z.iter().map(|v| v * v).sum());
        for i in 0..d {
            // −w L z
            g[i] = -w * (0..=i).map(|j| l[i * d + j] * z[j]).sum::<f64>();
        }
        for i in 0..d {
            for j in 0..i {
                g[d + tri(i, j)] = w * z[j] * r[i];
            }
            g[d + tri(i, i)] = w * z[i] * r[i] * l[i * d + i] - 1.0;
        }
    }

    /// Fisher information of the factor parameters (`q × q`, `q = d(d+1)/2`).
    fn factor_fisher(&self, l: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let q = d * (d + 1) / 2;
        let c = self.c();
        // M = L⁻ᵀ (upper), Σ = M Mᵀ.
        let li = lower_inverse(l, d);
        let m = |a: usize, b: usize| li[b * d + a];
        let mut sigma = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..d {
                sigma[a * d + b] = (a.max(b)..d).map(|k| m(a, k) * m(b, k)).sum();
            }
        }
        let mut f = vec![0.0; q * q];
        for i in 0..d {
            for j in 0..=i {
                let ji = if i == j { l[i * d + i] } else { 1.0 };
                for k in 0..d {
                    for ll in 0..=k {
                        let jk = if k == ll { l[k * d + k] } else { 1.0 };
                        let mut v = c * m(i, ll) * m(k, j) - (1.0 - c) * m(i, j) * m(k, ll);
                        if j == ll {
                            v += c * sigma[i * d + k];
                        }
                        f[tri(i, j) * q + tri(k, ll)] = ji * jk * v;
                    }
                }
            }
        }
        f
    }

    /// Full Fisher information (`p × p`, row-major).
    pub fn fisher(&self, t: &[f64], f: &mut [f64]) {
        let d = self.dim;
        let p = self.n_params();
        let q = p - d;
        f[..p * p].iter_mut().for_each(|v| *v = 0.0);
        let l = self.factor(t);
        let c = self.c();
        for a in 0..d {
            for b in 0..d {
                // c L Lᵀ
                f[a * p + b] = c
                    * (0..=a.min(b))
                        .map(|k| l[a * d + k] * l[b * d + k])
                        .sum::<f64>();
            }
        }
        let ff = self.factor_fisher(&l);
        for a in 0..q {
            for b in 0..q {
                f[(d + a) * p + d + b] = ff[a * q + b];
            }
        }
    }

    /// Natural gradient `F⁻¹ ∇` (small ridge on the factor block).
    pub fn natural_grad(&self, y: &[f64], t: &[f64], out: &mut [f64]) {
        let d = self.dim;
        let q = self.n_params() - d;
        let (r, z, l) = self.whiten(y, t);
        let w = self.weight(z.iter().map(|v| v * v).sum());
        let c = self.c();
        for i in 0..d {
            out[i] = -(w / c) * r[i];
        }
        let mut g = vec![0.0; q];
        for i in 0..d {
            for j in 0..i {
                g[tri(i, j)] = w * z[j] * r[i];
            }
            g[tri(i, i)] = w * z[i] * r[i] * l[i * d + i] - 1.0;
        }
        let mut f = self.factor_fisher(&l);
        let ridge = 1e-6 * (0..q).map(|a| f[a * q + a]).sum::<f64>() / q as f64;
        for a in 0..q {
            f[a * q + a] += ridge.max(1e-12);
        }
        out[d..d + q].copy_from_slice(&spd_solve(&f, &g, q));
    }

    /// Marginal fit (row-major `n × d` targets): sample mean and covariance for the
    /// normal, a few EM iterations for the Student-t.
    pub fn init(&self, y: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let n = (y.len() / d).max(1);
        let rows = || y.chunks(d);
        let mut w = vec![1.0; n];
        let mut mu = vec![0.0; d];
        let mut s = vec![0.0; d * d];
        let iters = match self.family {
            MvFamily::Normal => 1,
            MvFamily::StudentT { .. } => 50,
        };
        for _ in 0..iters {
            let sw: f64 = w.iter().sum();
            mu.iter_mut().for_each(|v| *v = 0.0);
            for (row, &wi) in rows().zip(&w) {
                for a in 0..d {
                    mu[a] += wi * row[a] / sw;
                }
            }
            s.iter_mut().for_each(|v| *v = 0.0);
            for (row, &wi) in rows().zip(&w) {
                for a in 0..d {
                    for b in 0..d {
                        s[a * d + b] += wi * (row[a] - mu[a]) * (row[b] - mu[b]) / n as f64;
                    }
                }
            }
            let tr = (0..d).map(|a| s[a * d + a]).sum::<f64>() / d as f64;
            for a in 0..d {
                s[a * d + a] += 1e-9 * tr.max(1e-12) + 1e-12;
            }
            if let MvFamily::StudentT { df } = self.family {
                // Mahalanobis distances under the current scale.
                let ls = cholesky(&s, d);
                let lsi = lower_inverse(&ls, d);
                for (row, wi) in rows().zip(w.iter_mut()) {
                    let mut q = 0.0;
                    for a in 0..d {
                        let v: f64 = (0..=a).map(|k| lsi[a * d + k] * (row[k] - mu[k])).sum();
                        q += v * v;
                    }
                    *wi = (df + d as f64) / (df + q);
                }
            }
        }
        // Σ = Ls Lsᵀ  =>  Σ⁻¹ = Ls⁻ᵀ Ls⁻¹; L = chol(Σ⁻¹).
        let ls = cholesky(&s, d);
        let lsi = lower_inverse(&ls, d);
        let mut prec = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..d {
                prec[a * d + b] = (a.max(b)..d).map(|k| lsi[k * d + a] * lsi[k * d + b]).sum();
            }
        }
        let l = cholesky(&prec, d);
        let mut t = mu;
        t.resize(self.n_params(), 0.0);
        for i in 0..d {
            for j in 0..i {
                t[d + tri(i, j)] = l[i * d + j];
            }
            t[d + tri(i, i)] = l[i * d + i].ln();
        }
        t
    }

    /// Scale matrix `Σ = (L Lᵀ)⁻¹` (row-major `d × d`).
    pub fn scale_matrix(&self, t: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let li = lower_inverse(&self.factor(t), d);
        let mut s = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..d {
                s[a * d + b] = (a.max(b)..d).map(|k| li[k * d + a] * li[k * d + b]).sum();
            }
        }
        s
    }

    /// Mean vector (NaN for a Student-t with `ν ≤ 1`).
    pub fn mean(&self, t: &[f64]) -> Vec<f64> {
        match self.family {
            MvFamily::StudentT { df } if df <= 1.0 => vec![f64::NAN; self.dim],
            _ => t[..self.dim].to_vec(),
        }
    }

    /// Covariance matrix (row-major `d × d`; NaN for a Student-t with `ν ≤ 2`).
    pub fn covariance(&self, t: &[f64]) -> Vec<f64> {
        let s = self.scale_matrix(t);
        match self.family {
            MvFamily::Normal => s,
            MvFamily::StudentT { df } if df > 2.0 => {
                s.iter().map(|v| v * df / (df - 2.0)).collect()
            }
            MvFamily::StudentT { .. } => vec![f64::NAN; s.len()],
        }
    }

    /// Natural parameters: `μ`, then the lower triangle of the scale matrix
    /// (covariance for the normal), row-major.
    pub fn natural_params(&self, t: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let s = self.scale_matrix(t);
        let mut out = t[..d].to_vec();
        for i in 0..d {
            for j in 0..=i {
                out.push(s[i * d + j]);
            }
        }
        out
    }

    /// Names of [`Self::natural_params`].
    pub fn param_names(&self) -> Vec<String> {
        let d = self.dim;
        let m = match self.family {
            MvFamily::Normal => "cov",
            MvFamily::StudentT { .. } => "scale",
        };
        let mut out: Vec<String> = (0..d).map(|i| format!("loc[{i}]")).collect();
        for i in 0..d {
            for j in 0..=i {
                out.push(format!("{m}[{i},{j}]"));
            }
        }
        out
    }

    /// Draw one outcome (tests and simulation).
    #[cfg(test)]
    pub fn sample(&self, t: &[f64], rng: &mut crate::rng::Rng) -> Vec<f64> {
        let d = self.dim;
        let li = lower_inverse(&self.factor(t), d);
        let g: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        let scale = match self.family {
            MvFamily::Normal => 1.0,
            MvFamily::StudentT { df } => {
                // chi-square(df) as a sum of squares (integer df in tests).
                let s: f64 = (0..df as usize).map(|_| rng.normal().powi(2)).sum();
                (df / s).sqrt()
            }
        };
        // y = μ + L⁻ᵀ g · scale
        (0..d)
            .map(|a| t[a] + scale * (a..d).map(|k| li[k * d + a] * g[k]).sum::<f64>())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn cases() -> Vec<(Multivariate, Vec<f64>)> {
        let t3 = vec![0.5, -1.0, 2.0, 0.2, 0.4, -0.3, -0.5, 0.7, 0.1];
        vec![
            (
                Multivariate {
                    family: MvFamily::Normal,
                    dim: 3,
                },
                t3.clone(),
            ),
            (
                Multivariate {
                    family: MvFamily::StudentT { df: 5.0 },
                    dim: 3,
                },
                t3,
            ),
            (
                Multivariate {
                    family: MvFamily::StudentT { df: 4.0 },
                    dim: 2,
                },
                vec![1.0, 0.0, -0.2, 0.6, 0.3],
            ),
        ]
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(5);
        for (m, t) in cases() {
            let p = m.n_params();
            for _ in 0..5 {
                let y = m.sample(&t, &mut rng);
                let mut g = vec![0.0; p];
                m.grad(&y, &t, &mut g);
                for k in 0..p {
                    let h = 1e-6;
                    let (mut a, mut b) = (t.clone(), t.clone());
                    a[k] += h;
                    b[k] -= h;
                    let fd = (m.nll(&y, &a) - m.nll(&y, &b)) / (2.0 * h);
                    assert!(
                        (fd - g[k]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{m:?} {k}: {fd} {}",
                        g[k]
                    );
                }
            }
        }
    }

    #[test]
    fn density_integrates_to_one() {
        // 2-D grid integration of exp(-nll).
        for (m, t) in cases().into_iter().filter(|(m, _)| m.dim == 2) {
            let (h, mut s) = (0.02, 0.0);
            for a in -1000..1000 {
                for b in -1000..1000 {
                    let y = [t[0] + a as f64 * h, t[1] + b as f64 * h];
                    s += (-m.nll(&y, &t)).exp() * h * h;
                }
            }
            assert!((s - 1.0).abs() < 2e-3, "{m:?}: {s}");
        }
    }

    #[test]
    fn fisher_matches_monte_carlo() {
        let mut rng = Rng::new(9);
        for (m, t) in cases() {
            let p = m.n_params();
            let n = 200_000;
            let mut acc = vec![0.0; p * p];
            let mut g = vec![0.0; p];
            for _ in 0..n {
                let y = m.sample(&t, &mut rng);
                m.grad(&y, &t, &mut g);
                for a in 0..p {
                    for b in 0..p {
                        acc[a * p + b] += g[a] * g[b] / n as f64;
                    }
                }
            }
            let mut f = vec![0.0; p * p];
            m.fisher(&t, &mut f);
            for i in 0..p * p {
                assert!(
                    (acc[i] - f[i]).abs() < 0.05 * (1.0 + f[i].abs()),
                    "{m:?} F[{i}]: mc {} vs {}",
                    acc[i],
                    f[i]
                );
            }
        }
    }

    #[test]
    fn natural_gradient_solves_the_fisher_system() {
        let mut rng = Rng::new(2);
        for (m, t) in cases() {
            let p = m.n_params();
            let y = m.sample(&t, &mut rng);
            let (mut g, mut ng, mut f) = (vec![0.0; p], vec![0.0; p], vec![0.0; p * p]);
            m.grad(&y, &t, &mut g);
            m.natural_grad(&y, &t, &mut ng);
            m.fisher(&t, &mut f);
            for a in 0..p {
                let fx: f64 = (0..p).map(|b| f[a * p + b] * ng[b]).sum();
                assert!(
                    (fx - g[a]).abs() < 1e-4 * (1.0 + g[a].abs()),
                    "{m:?} {a}: {fx} {}",
                    g[a]
                );
            }
        }
    }

    #[test]
    fn init_recovers_mean_and_covariance() {
        let mut rng = Rng::new(4);
        for (m, t) in cases() {
            let d = m.dim;
            let y: Vec<f64> = (0..40_000).flat_map(|_| m.sample(&t, &mut rng)).collect();
            let t0 = m.init(&y);
            let (s, s0) = (m.scale_matrix(&t), m.scale_matrix(&t0));
            for a in 0..d {
                assert!((t0[a] - t[a]).abs() < 0.05, "{m:?} mu {a}");
            }
            for i in 0..d * d {
                assert!(
                    (s0[i] - s[i]).abs() < 0.05 * (1.0 + s[i].abs()),
                    "{m:?} S {i}: {} {}",
                    s0[i],
                    s[i]
                );
            }
        }
    }
}
