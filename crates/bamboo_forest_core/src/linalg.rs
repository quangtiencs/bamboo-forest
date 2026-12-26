//! Small dense linear algebra (std only).
//!
//! * [`symmetric_eigen`]: every eigenpair of a small symmetric matrix (cyclic
//!   Jacobi rotations), e.g. the Rayleigh–Ritz projections of a Krylov method.
//! * [`top_eigenpairs`]: the largest eigenpairs of a large symmetric positive
//!   semi-definite operator known only through products with blocks of vectors
//!   (block Krylov subspaces with restarts and Rayleigh–Ritz extraction).

use crate::parallel;
use crate::rng::Rng;

/// Eigen-decomposition of the symmetric `n x n` matrix `a` (row-major; only its
/// symmetric part is used) by cyclic Jacobi rotations. Returns the eigenvalues
/// in decreasing order (ties keep their index order) and the matching
/// orthonormal eigenvectors as the columns of a row-major `n x n` matrix.
///
/// Jacobi converges quadratically and is accurate for small eigenvalues; its
/// cost, `O(n³)` per sweep, suits the matrices of a few hundred rows that
/// Rayleigh–Ritz extraction produces.
pub fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(a.len(), n * n, "symmetric_eigen: a must be n x n");
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = m.iter().map(|x| x * x).sum();
    for _sweep in 0..100 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += m[p * n + q] * m[p * n + q];
            }
        }
        if off == 0.0 || off <= 1e-32 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                // tan of the rotation angle that zeroes a[p][q] (the smaller root).
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    sign / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * akp - s * akq;
                    m[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * apk - s * aqk;
                    m[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m[j * n + j].total_cmp(&m[i * n + i]).then(i.cmp(&j)));
    let values = order.iter().map(|&i| m[i * n + i]).collect();
    let mut vectors = vec![0.0; n * n];
    for (k, &src) in order.iter().enumerate() {
        for i in 0..n {
            vectors[i * n + k] = v[i * n + src];
        }
    }
    (values, vectors)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// Rows per block of the parallel reductions. Fixed, so that sums (one partial
/// per block, added in block order) do not depend on the number of threads.
const ROWS: usize = 4096;

/// Row-parallel products of tall vectors (length `n`), deterministic whatever
/// the number of threads.
struct Tall {
    n: usize,
    threads: usize,
}

impl Tall {
    fn blocks(&self) -> usize {
        self.n.div_ceil(ROWS)
    }

    fn range(&self, block: usize) -> std::ops::Range<usize> {
        block * ROWS..((block + 1) * ROWS).min(self.n)
    }

    /// `Σ_blocks f(rows of the block)`, `m` sums, added in block order.
    fn reduce(&self, m: usize, f: impl Fn(std::ops::Range<usize>) -> Vec<f64> + Sync) -> Vec<f64> {
        let parts = parallel::map_indexed(self.blocks(), self.threads, |b| f(self.range(b)));
        let mut out = vec![0.0; m];
        for part in parts {
            for (o, v) in out.iter_mut().zip(part) {
                *o += v;
            }
        }
        out
    }

    /// `y = Σ_a coef[a] xs[a]` (rows in parallel).
    fn combine(&self, xs: &[&[f64]], coef: &[f64], y: &mut [f64]) {
        parallel::for_each_chunk_mut(y, ROWS, self.threads, |b, chunk| {
            let r = self.range(b);
            for (x, &c) in xs.iter().zip(coef) {
                if c != 0.0 {
                    axpy(chunk, c, &x[r.clone()]);
                }
            }
        });
    }

    /// `basisᵀ x`.
    fn project(&self, basis: &[&[f64]], x: &[f64]) -> Vec<f64> {
        self.reduce(basis.len(), |r| {
            basis
                .iter()
                .map(|b| dot(&b[r.clone()], &x[r.clone()]))
                .collect()
        })
    }

    fn norm(&self, x: &[f64]) -> f64 {
        self.reduce(1, |r| vec![dot(&x[r.clone()], &x[r])])[0].sqrt()
    }

    /// Orthogonalise `x` against `basis` (unit, orthogonal vectors) twice
    /// (classical Gram–Schmidt with reorthogonalisation) and normalise it.
    /// Returns `false` (and leaves `x` unusable) when `x` lies in their span.
    fn orthonormalize(&self, x: &mut [f64], basis: &[&[f64]]) -> bool {
        let before = self.norm(x);
        if before == 0.0 || !before.is_finite() {
            return false;
        }
        for _ in 0..2 {
            let c: Vec<f64> = self.project(basis, x).iter().map(|v| -v).collect();
            self.combine(basis, &c, x);
        }
        let after = self.norm(x);
        if after <= 1e-10 * before {
            return false;
        }
        x.iter_mut().for_each(|v| *v /= after);
        true
    }
}

/// Options of [`top_eigenpairs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EigenOptions {
    /// Extra vectors per block beyond the requested eigenpairs (they speed up
    /// convergence when eigenvalues cluster).
    pub oversample: usize,
    /// Blocks per Krylov subspace (the subspace holds `depth` blocks).
    pub depth: usize,
    /// Most restarts.
    pub max_restarts: usize,
    /// Convergence: every residual `‖A u − θ u‖` at most `tol` times the
    /// largest Ritz value.
    pub tol: f64,
    /// Seed of the random starting block.
    pub seed: u64,
    /// Threads of the vector operations (the result does not depend on it).
    pub threads: usize,
}

impl Default for EigenOptions {
    fn default() -> Self {
        Self {
            oversample: 10,
            depth: 4,
            max_restarts: 50,
            tol: 1e-9,
            seed: 0,
            threads: 1,
        }
    }
}

/// A linear operator applied to a block of vectors (each of length `n`).
pub type BlockOperator<'a> = dyn Fn(&[Vec<f64>]) -> Vec<Vec<f64>> + 'a;

/// Largest eigenpairs of a symmetric positive semi-definite operator.
#[derive(Debug, Clone, PartialEq)]
pub struct EigenPairs {
    /// Eigenvalues, decreasing.
    pub values: Vec<f64>,
    /// Unit eigenvectors (`values.len()` vectors of length `n`).
    pub vectors: Vec<Vec<f64>>,
    /// Largest residual `‖A u − θ u‖` of the returned pairs.
    pub residual: f64,
}

/// The `k` largest eigenpairs of the symmetric positive semi-definite `n x n`
/// operator `apply` (which maps a block of vectors to their products), on the
/// orthogonal complement of the unit vectors `deflate` (which must span an
/// invariant subspace, e.g. known eigenvectors).
///
/// Block Krylov iteration: a block of `k + oversample` vectors grows a subspace
/// `[X, AX, …, A^(depth-1) X]` (orthonormalised twice against everything
/// before), Rayleigh–Ritz extracts the best approximations it holds, and the
/// leading Ritz vectors restart the next round until every residual is small
/// (Golub & Van Loan, *Matrix Computations*, §10.3; Musco & Musco, *Randomized
/// block Krylov methods*, NeurIPS 2015). Deterministic: the starting block is
/// drawn from `opts.seed` and every reduction adds fixed blocks of rows in a
/// fixed order, whatever `opts.threads`.
///
/// Returns fewer than `k` pairs when the complement has a smaller dimension.
pub fn top_eigenpairs(
    n: usize,
    k: usize,
    deflate: &[&[f64]],
    apply: &BlockOperator<'_>,
    opts: &EigenOptions,
) -> EigenPairs {
    let room = n.saturating_sub(deflate.len());
    let p = (k + opts.oversample).min(room);
    if k == 0 || p == 0 {
        return EigenPairs {
            values: vec![],
            vectors: vec![],
            residual: 0.0,
        };
    }
    let tall = Tall {
        n,
        threads: opts.threads.max(1),
    };
    let mut rng = Rng::new(opts.seed);
    let mut block: Vec<Vec<f64>> = (0..p)
        .map(|_| (0..n).map(|_| rng.normal()).collect())
        .collect();
    let mut best = EigenPairs {
        values: vec![],
        vectors: vec![],
        residual: f64::INFINITY,
    };
    for _round in 0..=opts.max_restarts {
        // Basis Q and its image AQ.
        let mut q: Vec<Vec<f64>> = Vec::new();
        let mut aq: Vec<Vec<f64>> = Vec::new();
        let mut current = block;
        for _ in 0..opts.depth.max(1) {
            let mut kept = Vec::new();
            for mut x in current {
                let ok = {
                    let basis: Vec<&[f64]> = deflate
                        .iter()
                        .copied()
                        .chain(q.iter().map(Vec::as_slice))
                        .chain(kept.iter().map(Vec::as_slice))
                        .collect();
                    tall.orthonormalize(&mut x, &basis)
                };
                if ok {
                    kept.push(x);
                }
            }
            if kept.is_empty() {
                break;
            }
            let image = apply(&kept);
            q.extend(kept);
            aq.extend(image.iter().cloned());
            current = image;
        }
        let s = q.len();
        // Rayleigh–Ritz: H = Qᵀ A Q.
        let h = tall.reduce(s * s, |r| {
            let mut part = vec![0.0; s * s];
            for a in 0..s {
                for b in 0..s {
                    part[a * s + b] = dot(&q[a][r.clone()], &aq[b][r.clone()]);
                }
            }
            part
        });
        let (theta, w) = symmetric_eigen(&h, s);
        let m = p.min(s);
        let qs: Vec<&[f64]> = q.iter().map(Vec::as_slice).collect();
        let aqs: Vec<&[f64]> = aq.iter().map(Vec::as_slice).collect();
        let mut vectors = Vec::with_capacity(m);
        let mut images = Vec::with_capacity(m);
        for j in 0..m {
            let coef: Vec<f64> = (0..s).map(|a| w[a * s + j]).collect();
            let mut u = vec![0.0; n];
            let mut au = vec![0.0; n];
            tall.combine(&qs, &coef, &mut u);
            tall.combine(&aqs, &coef, &mut au);
            vectors.push(u);
            images.push(au);
        }
        let kk = k.min(m);
        let scale = theta
            .first()
            .copied()
            .unwrap_or(0.0)
            .abs()
            .max(f64::MIN_POSITIVE);
        let residual = (0..kk)
            .map(|j| {
                let (au, u, t) = (&images[j], &vectors[j], theta[j]);
                tall.reduce(1, |r| {
                    vec![r.map(|i| (au[i] - t * u[i]).powi(2)).sum::<f64>()]
                })[0]
                    .sqrt()
            })
            .fold(0.0, f64::max);
        best = EigenPairs {
            values: theta[..kk].to_vec(),
            vectors: vectors[..kk].to_vec(),
            residual,
        };
        // The subspace already spans the whole complement: Rayleigh–Ritz is exact.
        if residual <= opts.tol * scale || s >= room {
            break;
        }
        block = vectors;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
        (0..n).map(|i| dot(&a[i * n..(i + 1) * n], x)).collect()
    }

    #[test]
    fn jacobi_diagonalizes() {
        let mut rng = Rng::new(3);
        let n = 12;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = rng.normal();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let (vals, vecs) = symmetric_eigen(&a, n);
        assert!(vals.windows(2).all(|w| w[0] >= w[1]));
        for k in 0..n {
            let v: Vec<f64> = (0..n).map(|i| vecs[i * n + k]).collect();
            let av = matmul(&a, n, &v);
            for i in 0..n {
                assert!((av[i] - vals[k] * v[i]).abs() < 1e-10);
            }
            assert!((dot(&v, &v) - 1.0).abs() < 1e-12);
        }
        assert_eq!(symmetric_eigen(&[], 0), (vec![], vec![]));
        assert_eq!(symmetric_eigen(&[2.0], 1), (vec![2.0], vec![1.0]));
    }

    #[test]
    fn krylov_finds_the_top_of_a_psd_matrix() {
        // A = B Bᵀ / m with a known constant eigenvector removed by deflation.
        let mut rng = Rng::new(7);
        let (n, r) = (80, 30);
        let b: Vec<f64> = (0..n * r).map(|_| rng.normal()).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..r).map(|l| b[i * r + l] * b[j * r + l]).sum::<f64>() / r as f64;
            }
        }
        let (all, vecs) = symmetric_eigen(&a, n);
        let apply = |xs: &[Vec<f64>]| xs.iter().map(|x| matmul(&a, n, x)).collect::<Vec<_>>();
        let opts = EigenOptions {
            oversample: 4,
            depth: 3,
            ..Default::default()
        };
        let top = top_eigenpairs(n, 5, &[], &apply, &opts);
        for j in 0..5 {
            assert!((top.values[j] - all[j]).abs() < 1e-8, "{j}");
        }
        assert!(top.residual < 1e-8);
        // Deflating the leading eigenvector shifts the spectrum by one.
        let v0: Vec<f64> = (0..n).map(|i| vecs[i * n]).collect();
        let rest = top_eigenpairs(n, 3, &[&v0], &apply, &opts);
        for j in 0..3 {
            assert!((rest.values[j] - all[j + 1]).abs() < 1e-8, "{j}");
            assert!(dot(&rest.vectors[j], &v0).abs() < 1e-10);
        }
        // Same seed, same result.
        assert_eq!(top, top_eigenpairs(n, 5, &[], &apply, &opts));
        // A rank-deficient complement returns what exists.
        let tiny = top_eigenpairs(3, 5, &[], &apply_small, &opts);
        assert_eq!(tiny.values.len(), 3);
    }

    #[test]
    fn threads_do_not_change_the_result() {
        // Several blocks of rows: a diagonal operator with a known spectrum.
        let n = 3 * ROWS + 17;
        let diag: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + (i % 997) as f64)).collect();
        let apply = |xs: &[Vec<f64>]| {
            xs.iter()
                .map(|x| x.iter().zip(&diag).map(|(a, d)| a * d).collect())
                .collect::<Vec<Vec<f64>>>()
        };
        let one = EigenOptions {
            threads: 1,
            tol: 1e-6,
            ..Default::default()
        };
        let a = top_eigenpairs(n, 3, &[], &apply, &one);
        let b = top_eigenpairs(n, 3, &[], &apply, &EigenOptions { threads: 4, ..one });
        assert_eq!(a, b);
        assert!((a.values[0] - 1.0).abs() < 1e-6, "{:?}", a.values);
    }

    fn apply_small(xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        xs.iter()
            .map(|x| vec![3.0 * x[0], 2.0 * x[1], x[2]])
            .collect()
    }
}
