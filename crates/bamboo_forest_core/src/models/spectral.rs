//! Spectral embeddings of the forest kernel: the encoder of random forest
//! autoencoders (Vu, Kapar, Wright & Watson, *Autoencoding Random Forests*,
//! NeurIPS 2025).
//!
//! A fitted tree model and its `n` training rows define the kernel
//!
//! ```text
//! k(x, x') = (1/B) Σ_b 1[x and x' share a leaf of tree b] / n_b(x)
//! ```
//!
//! with `n_b(x)` the number of training rows in the leaf of `x` in tree `b`.
//! On the training rows, `K = (1/B) Σ_b S_b` where `S_b` replaces a vector by
//! its mean over each leaf of tree `b`: an orthogonal projection, so `K` is
//! symmetric, positive semi-definite, doubly stochastic, with eigenvalues in
//! `[0, 1]` and the constant vector as an eigenvector of eigenvalue one.
//!
//! The diffusion map keeps the `d` leading eigenpairs `K v_k = λ_k v_k` after the
//! constant one: `Z = √n V Λ^t` (`t`: the diffusion time). They are found by a
//! block Krylov method ([`crate::linalg::top_eigenpairs`]) that only multiplies
//! by `K` through leaf means, `O(n B)` per vector: the dense `n x n` matrix is
//! never formed.
//!
//! New rows are embedded by the Nyström extension `z(x) = k(x, ·) Z Λ⁻¹`, which
//! reduces to an average over the trees of one vector per leaf,
//! `mean(Z over the leaf's training rows) / λ`: a forest prediction with `d`
//! outputs. It returns the training embedding exactly on the training rows
//! (`K Z Λ⁻¹ = Z`). A leaf no training row reaches (possible when the rows
//! differ from those the trees grew on) is skipped; a row reaching only such
//! leaves gets NaN. Components beyond the kernel's rank (few distinct rows,
//! few or shallow trees) are zero, with eigenvalue 0.

use crate::data::Dataset;
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::io::Model;
use crate::linalg::{EigenOptions, top_eigenpairs};
use crate::parallel;

/// Spectral embedding hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralConfig {
    /// Dimension `d` of the embedding.
    pub n_components: usize,
    /// Diffusion time `t` (eigenvalues raised to `t`; 0 keeps the plain
    /// eigenvectors).
    pub diffusion_time: f64,
    /// Seed of the eigensolver's starting block.
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for SpectralConfig {
    fn default() -> Self {
        Self {
            n_components: 2,
            diffusion_time: 1.0,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted spectral embedding of a tree model's kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct ForestSpectralEmbedding {
    /// The tree model whose leaves define the kernel (a forest, booster,
    /// probabilistic regressor or random trees embedding).
    pub source: Box<Model>,
    pub diffusion_time: f64,
    /// `λ_1 ≥ … ≥ λ_d`, the kernel's leading eigenvalues after the constant one.
    pub eigenvalues: Vec<f64>,
    /// Per tree, `n_leaves x (1 + d)` row-major: the number of training rows in
    /// the leaf, then its Nyström vector (zeros for an empty leaf, which
    /// [`ForestSpectralEmbedding::transform`] skips).
    pub leaf_values: Vec<Vec<f64>>,
}

/// Rows per parallel chunk.
const CHUNK: usize = 1024;

/// Eigenvalues at most this are zero (the kernel's eigenvalues lie in `[0, 1]`).
const RANK_TOL: f64 = 1e-10;

/// Leaf index of every (row, tree) of `model`, row-major `n x n_trees`, and the
/// number of leaves of each tree.
fn source_leaves(model: &Model, ds: &Dataset<'_>, n_jobs: i32) -> Result<(Vec<u32>, Vec<usize>)> {
    use crate::tree::TreeModel;
    let counts = |trees: &[TreeModel]| trees.iter().map(TreeModel::n_leaves).collect();
    Ok(match model {
        Model::Forest(m) => (m.apply(ds, n_jobs)?, counts(&m.trees)),
        Model::Boost(m) => (m.apply(ds, n_jobs)?, counts(&m.trees)),
        Model::ProbReg(m) => (m.apply(ds, n_jobs)?, counts(&m.trees)),
        Model::Arf(m) => (m.apply(ds, n_jobs)?, counts(&m.trees)),
        Model::Embedding(m) => {
            ds.check_schema(&m.specs)?;
            (super::leaf_indices(&m.trees, ds, n_jobs), counts(&m.trees))
        }
        _ => return Err(unsupported_source(model)),
    })
}

fn unsupported_source(model: &Model) -> BambooForestError {
    BambooForestError::InvalidParameter(format!(
        "spectral embeddings need a random forest, booster, probabilistic regressor, \
         adversarial random forest or random trees embedding, not a '{}' model",
        crate::api::kind(model)
    ))
}

/// `K X` for a block of vectors: the average over trees of each vector's mean
/// over the leaf of every row. Trees are taken in groups (bounded memory for the
/// leaf means) and added to each row in tree order, so the result does not
/// depend on the number of threads.
struct Kernel<'a> {
    leaves: &'a [u32],
    n_leaves: &'a [usize],
    /// `1 / rows in the leaf` per tree (0 for empty leaves).
    inv_counts: Vec<Vec<f64>>,
    n: usize,
    threads: usize,
}

impl Kernel<'_> {
    fn apply(&self, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (n, p, b) = (self.n, xs.len(), self.n_leaves.len());
        let mut x = vec![0.0; n * p];
        for (c, col) in xs.iter().enumerate() {
            for (i, v) in col.iter().enumerate() {
                x[i * p + c] = *v;
            }
        }
        let mut out = vec![0.0; n * p];
        let group = (2 * self.threads).max(1);
        for g in (0..b).step_by(group) {
            let width = group.min(b - g);
            let means: Vec<Vec<f64>> = parallel::map_indexed(width, self.threads, |t| {
                let tree = g + t;
                let mut m = vec![0.0; self.n_leaves[tree] * p];
                for i in 0..n {
                    let l = self.leaves[i * b + tree] as usize;
                    for (acc, v) in m[l * p..(l + 1) * p].iter_mut().zip(&x[i * p..(i + 1) * p]) {
                        *acc += v;
                    }
                }
                for (l, w) in self.inv_counts[tree].iter().enumerate() {
                    m[l * p..(l + 1) * p].iter_mut().for_each(|v| *v *= w);
                }
                m
            });
            parallel::for_each_chunk_mut(&mut out, CHUNK * p, self.threads, |ci, chunk| {
                for (j, row) in chunk.chunks_mut(p).enumerate() {
                    let i = ci * CHUNK + j;
                    for (t, m) in means.iter().enumerate() {
                        let l = self.leaves[i * b + g + t] as usize;
                        for (o, v) in row.iter_mut().zip(&m[l * p..(l + 1) * p]) {
                            *o += v;
                        }
                    }
                }
            });
        }
        let scale = 1.0 / b as f64;
        (0..p)
            .map(|c| (0..n).map(|i| out[i * p + c] * scale).collect())
            .collect()
    }
}

impl ForestSpectralEmbedding {
    /// Embed the rows of `ds` (normally the rows `source` was trained on) by the
    /// diffusion map of `source`'s kernel.
    pub fn fit(source: &Model, ds: &Dataset<'_>, cfg: &SpectralConfig) -> Result<Self> {
        let d = cfg.n_components;
        ensure_param!(d >= 1, "n_components must be >= 1");
        ensure_param!(
            cfg.diffusion_time.is_finite() && cfg.diffusion_time >= 0.0,
            "diffusion_time must be finite and >= 0, got {}",
            cfg.diffusion_time
        );
        let n = ds.n_rows();
        ensure_data!(
            n >= d + 2,
            "a spectral embedding with n_components={d} needs at least {} samples, got n_samples={n}",
            d + 2
        );
        let (leaves, n_leaves) = source_leaves(source, ds, cfg.n_jobs)?;
        let b = n_leaves.len();
        ensure_param!(b >= 1, "the source model has no trees");
        let mut counts: Vec<Vec<f64>> = n_leaves.iter().map(|&l| vec![0.0; l]).collect();
        for row in leaves.chunks(b) {
            for (c, &l) in counts.iter_mut().zip(row) {
                c[l as usize] += 1.0;
            }
        }
        let inv_counts = counts
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 })
                    .collect()
            })
            .collect();
        let kernel = Kernel {
            leaves: &leaves,
            n_leaves: &n_leaves,
            inv_counts,
            n,
            threads: parallel::resolve_threads(cfg.n_jobs),
        };
        let constant = vec![1.0 / (n as f64).sqrt(); n];
        let opts = EigenOptions {
            seed: cfg.seed,
            threads: kernel.threads,
            ..EigenOptions::default()
        };
        let pairs = top_eigenpairs(n, d, &[&constant], &|xs| kernel.apply(xs), &opts);
        // Components beyond the kernel's rank (e.g. few distinct rows) have no
        // Nyström extension: they get eigenvalue 0 and a zero column.
        let mut values = pairs.values;
        values.resize(d, 0.0);
        values
            .iter_mut()
            .filter(|v| **v <= RANK_TOL)
            .for_each(|v| *v = 0.0);
        let scale = (n as f64).sqrt();
        // Z = √n V Λ^t, each eigenvector's sign fixed by its largest entry.
        let z: Vec<Vec<f64>> = values
            .iter()
            .enumerate()
            .map(|(k, &lambda)| {
                if lambda == 0.0 {
                    return vec![0.0; n];
                }
                let v = &pairs.vectors[k];
                let peak = v
                    .iter()
                    .copied()
                    .reduce(|a, x| if x.abs() > a.abs() { x } else { a })
                    .unwrap_or(1.0);
                let s = if peak < 0.0 { -scale } else { scale } * lambda.powf(cfg.diffusion_time);
                v.iter().map(|x| s * x).collect()
            })
            .collect();
        let leaf_values = (0..b)
            .map(|tree| {
                let w = d + 1;
                let mut sums = vec![0.0; n_leaves[tree] * w];
                for i in 0..n {
                    let l = leaves[i * b + tree] as usize;
                    for (k, zk) in z.iter().enumerate() {
                        sums[l * w + 1 + k] += zk[i];
                    }
                }
                for (l, &c) in counts[tree].iter().enumerate() {
                    sums[l * w] = c;
                    if c > 0.0 {
                        for (k, &lambda) in values.iter().enumerate() {
                            if lambda > 0.0 {
                                sums[l * w + 1 + k] /= c * lambda;
                            }
                        }
                    }
                }
                sums
            })
            .collect();
        Ok(Self {
            source: Box::new(source.clone()),
            diffusion_time: cfg.diffusion_time,
            eigenvalues: values,
            leaf_values,
        })
    }

    /// Assemble a loaded model, checking that its parts agree.
    pub fn from_parts(
        source: Model,
        diffusion_time: f64,
        eigenvalues: Vec<f64>,
        leaf_values: Vec<Vec<f64>>,
    ) -> Result<Self> {
        let n_leaves: Vec<usize> = match &source {
            Model::Forest(m) => m.trees.iter().map(|t| t.n_leaves()).collect(),
            Model::Boost(m) => m.trees.iter().map(|t| t.n_leaves()).collect(),
            Model::ProbReg(m) => m.trees.iter().map(|t| t.n_leaves()).collect(),
            Model::Arf(m) => m.trees.iter().map(|t| t.n_leaves()).collect(),
            Model::Embedding(m) => m.trees.iter().map(|t| t.n_leaves()).collect(),
            other => return Err(unsupported_source(other)),
        };
        let d = eigenvalues.len();
        let ok = d >= 1
            && n_leaves.len() == leaf_values.len()
            && n_leaves
                .iter()
                .zip(&leaf_values)
                .all(|(&l, v)| v.len() == l * (d + 1));
        if !ok {
            return Err(BambooForestError::Format(
                "spectral embedding: leaf values do not match the source trees".into(),
            ));
        }
        Ok(Self {
            source: Box::new(source),
            diffusion_time,
            eigenvalues,
            leaf_values,
        })
    }

    /// Dimension of the embedding.
    pub fn n_components(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Features of the source model.
    pub fn specs(&self) -> &[crate::data::FeatureSpec] {
        self.source.specs()
    }

    /// Embedding of every row, row-major `n x n_components`.
    pub fn transform(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let (leaves, _) = source_leaves(&self.source, ds, n_jobs)?;
        let (d, b) = (self.n_components(), self.leaf_values.len());
        let mut out = vec![0.0; ds.n_rows() * d];
        let threads = parallel::resolve_threads(n_jobs);
        parallel::for_each_chunk_mut(&mut out, CHUNK * d, threads, |ci, chunk| {
            for (j, row) in chunk.chunks_mut(d).enumerate() {
                let i = ci * CHUNK + j;
                let mut used = 0usize;
                for (tree, values) in self.leaf_values.iter().enumerate() {
                    let l = leaves[i * b + tree] as usize;
                    let leaf = &values[l * (d + 1)..(l + 1) * (d + 1)];
                    if leaf[0] <= 0.0 {
                        continue;
                    }
                    used += 1;
                    for (o, x) in row.iter_mut().zip(&leaf[1..]) {
                        *o += x;
                    }
                }
                let w = if used > 0 {
                    1.0 / used as f64
                } else {
                    f64::NAN
                };
                row.iter_mut().for_each(|o| *o *= w);
            }
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{ColumnData, NumericView};
    use crate::linalg::symmetric_eigen;
    use crate::models::embedding::{EmbeddingConfig, RandomTreesEmbedding};
    use crate::rng::Rng;

    fn blobs(n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = Rng::new(seed);
        (0..3)
            .map(|j| {
                (0..n)
                    .map(|i| {
                        let shift = if j > 0 {
                            0.0
                        } else if i % 2 == 0 {
                            3.0
                        } else {
                            -3.0
                        };
                        rng.normal() + shift
                    })
                    .collect()
            })
            .collect()
    }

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

    fn source(ds: &Dataset<'_>, n_trees: usize) -> Model {
        let cfg = EmbeddingConfig {
            n_trees,
            max_depth: 4,
            n_jobs: 1,
            ..Default::default()
        };
        Model::Embedding(RandomTreesEmbedding::fit(ds, &cfg).unwrap())
    }

    #[test]
    fn matches_a_dense_eigendecomposition_and_extends_exactly() {
        let n = 120;
        let cols = blobs(n, 1);
        let ds = dataset(&cols);
        let src = source(&ds, 20);
        let cfg = SpectralConfig {
            n_components: 3,
            diffusion_time: 2.0,
            n_jobs: 1,
            ..Default::default()
        };
        let m = ForestSpectralEmbedding::fit(&src, &ds, &cfg).unwrap();
        // Dense kernel from the leaves.
        let (leaves, n_leaves) = source_leaves(&src, &ds, 1).unwrap();
        let b = n_leaves.len();
        let mut count = vec![vec![0.0; 0]; b];
        for (t, c) in count.iter_mut().enumerate() {
            *c = vec![0.0; n_leaves[t]];
            for i in 0..n {
                c[leaves[i * b + t] as usize] += 1.0;
            }
        }
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = (0..b)
                    .filter(|&t| leaves[i * b + t] == leaves[j * b + t])
                    .map(|t| 1.0 / count[t][leaves[i * b + t] as usize])
                    .sum::<f64>()
                    / b as f64;
            }
        }
        let (vals, _) = symmetric_eigen(&k, n);
        assert!((vals[0] - 1.0).abs() < 1e-10);
        for (a, e) in m.eigenvalues.iter().zip(&vals[1..]) {
            assert!((a - e).abs() < 1e-8, "{a} {e}");
        }
        // Nyström on the training rows returns Z, and Z = √n V Λ^t has
        // Zᵀ Z = n Λ^(2t) and zero mean.
        let z = m.transform(&ds, 1).unwrap();
        let d = 3;
        for a in 0..d {
            let mean: f64 = (0..n).map(|i| z[i * d + a]).sum::<f64>() / n as f64;
            assert!(mean.abs() < 1e-8);
            for c in 0..d {
                let g: f64 = (0..n).map(|i| z[i * d + a] * z[i * d + c]).sum();
                let expect = if a == c {
                    n as f64 * m.eigenvalues[a].powi(4)
                } else {
                    0.0
                };
                assert!((g - expect).abs() < 1e-6 * n as f64, "{a} {c} {g} {expect}");
            }
            // K Z = Z Λ: the training embedding satisfies the eigen equation.
            for i in 0..n {
                let kz: f64 = (0..n).map(|j| k[i * n + j] * z[j * d + a]).sum();
                assert!((kz - m.eigenvalues[a] * z[i * d + a]).abs() < 1e-7);
            }
        }
        // The first component separates the two blobs.
        let left: f64 = (0..n).step_by(2).map(|i| z[i * d]).sum();
        let right: f64 = (1..n).step_by(2).map(|i| z[i * d]).sum();
        assert!((left > 0.0) != (right > 0.0), "{left} {right}");
    }

    #[test]
    fn deterministic_and_validated() {
        let n = 300;
        let cols = blobs(n, 2);
        let ds = dataset(&cols);
        let src = source(&ds, 30);
        let cfg = SpectralConfig {
            n_components: 4,
            n_jobs: 1,
            ..Default::default()
        };
        let a = ForestSpectralEmbedding::fit(&src, &ds, &cfg).unwrap();
        let par = SpectralConfig {
            n_jobs: 4,
            ..cfg.clone()
        };
        let b = ForestSpectralEmbedding::fit(&src, &ds, &par).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.transform(&ds, 1).unwrap(), b.transform(&ds, 3).unwrap());
        // Round trip through the parts.
        let c = ForestSpectralEmbedding::from_parts(
            (*a.source).clone(),
            a.diffusion_time,
            a.eigenvalues.clone(),
            a.leaf_values.clone(),
        )
        .unwrap();
        assert_eq!(a, c);
        let bad = |c: SpectralConfig| ForestSpectralEmbedding::fit(&src, &ds, &c).is_err();
        assert!(bad(SpectralConfig {
            n_components: 0,
            ..cfg.clone()
        }));
        assert!(bad(SpectralConfig {
            diffusion_time: -1.0,
            ..cfg.clone()
        }));
        // One tree of depth 1 has two leaves: a kernel of rank 2, one
        // non-constant direction; the second component is zero.
        let stump = Model::Embedding(
            RandomTreesEmbedding::fit(
                &ds,
                &EmbeddingConfig {
                    n_trees: 1,
                    max_depth: 1,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let two = SpectralConfig {
            n_components: 2,
            ..cfg
        };
        let m = ForestSpectralEmbedding::fit(&stump, &ds, &two).unwrap();
        assert!(
            m.eigenvalues[0] > 0.5 && m.eigenvalues[1] == 0.0,
            "{:?}",
            m.eigenvalues
        );
        let z = m.transform(&ds, 1).unwrap();
        assert!(z.chunks(2).all(|r| r[1] == 0.0 && r[0] != 0.0));
    }
}
