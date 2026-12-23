//! The user-facing model families.

pub mod boosting;
pub mod cat_encoding;
pub mod density;
pub mod embedding;
pub mod encoder;
pub mod forest;
pub mod isolation;
pub mod probreg;

use crate::data::Dataset;
use crate::parallel;
use crate::tree::TreeModel;

/// Rows per parallel prediction chunk.
const PREDICT_CHUNK: usize = 2048;

/// SHAP values of `init + scale * Σ_trees tree(x)` for every row of `ds`:
/// row-major `n x (n_columns + 1) x k`, the last column holding the expected value
/// so that every row sums to the model's raw output. `feature_map` maps tree
/// features to the `n_columns` output columns (identity when `None`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn shap_values(
    trees: &[TreeModel],
    ds: &Dataset<'_>,
    k: usize,
    init: &[f64],
    scale: f64,
    n_columns: usize,
    feature_map: Option<&[usize]>,
    n_jobs: i32,
) -> Vec<f64> {
    use crate::tree::shap::{ShapScratch, TreeExplainer};
    let explainers: Vec<TreeExplainer<'_>> = trees.iter().map(TreeExplainer::new).collect();
    let mut bias = init.to_vec();
    for e in &explainers {
        for (b, v) in bias.iter_mut().zip(e.expected_value()) {
            *b += scale * v;
        }
    }
    let width = (n_columns + 1) * k;
    let mut out = vec![0.0; ds.n_rows() * width];
    let threads = parallel::resolve_threads(n_jobs);
    const CHUNK: usize = 64;
    parallel::for_each_chunk_mut(&mut out, CHUNK * width, threads, |ci, chunk| {
        let mut scratch = ShapScratch::default();
        for (j, phi) in chunk.chunks_mut(width).enumerate() {
            let row = ci * CHUNK + j;
            for e in &explainers {
                e.explain(ds, row, feature_map, scale, phi, &mut scratch);
            }
            phi[n_columns * k..].copy_from_slice(&bias);
        }
    });
    out
}

/// Interventional SHAP values of `init + scale * Σ_trees tree(x)` against the
/// rows of `background` (layout of [`shap_values`]): the average over reference
/// rows `z` of the Shapley values of `S ↦ f(x_S, z_{~S})`. The last column holds
/// the mean prediction over the background, so every row sums to `f(x)`.
/// Costs `O(rows x background rows x tree nodes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shap_interventional(
    trees: &[TreeModel],
    ds: &Dataset<'_>,
    background: &Dataset<'_>,
    k: usize,
    init: &[f64],
    scale: f64,
    n_columns: usize,
    feature_map: Option<&[usize]>,
    n_jobs: i32,
) -> Vec<f64> {
    use crate::tree::shap::{InterventionalScratch, TreeExplainer};
    let explainers: Vec<TreeExplainer<'_>> = trees.iter().map(TreeExplainer::new).collect();
    let n_bg = background.n_rows();
    let inv = 1.0 / n_bg.max(1) as f64;
    let mut bias = init.to_vec();
    for (e, t) in explainers.iter().zip(trees) {
        for z in 0..n_bg {
            let v = t.leaf_value(e.leaf_of(background, z));
            for (b, x) in bias.iter_mut().zip(v) {
                *b += scale * inv * x;
            }
        }
    }
    let width = (n_columns + 1) * k;
    let mut out = vec![0.0; ds.n_rows() * width];
    let threads = parallel::resolve_threads(n_jobs);
    const CHUNK: usize = 8;
    parallel::for_each_chunk_mut(&mut out, CHUNK * width, threads, |ci, chunk| {
        let mut scratch = InterventionalScratch::default();
        for (j, phi) in chunk.chunks_mut(width).enumerate() {
            let row = ci * CHUNK + j;
            for e in &explainers {
                for z in 0..n_bg {
                    e.explain_interventional(
                        ds,
                        row,
                        background,
                        z,
                        feature_map,
                        scale * inv,
                        phi,
                        &mut scratch,
                    );
                }
            }
            phi[n_columns * k..].copy_from_slice(&bias);
        }
    });
    out
}

/// Signature shared by [`shap_values`] and [`shap_interactions`].
pub(crate) type ShapFn =
    fn(&[TreeModel], &Dataset<'_>, usize, &[f64], f64, usize, Option<&[usize]>, i32) -> Vec<f64>;

/// SHAP values, or SHAP interaction values when `interactions`.
pub(crate) fn shap_fn(interactions: bool) -> ShapFn {
    if interactions {
        shap_interactions
    } else {
        shap_values
    }
}

/// SHAP interaction values, row-major `n x (n_columns + 1) x (n_columns + 1) x k`.
/// Off-diagonal entries split each pairwise interaction in two halves (`Φ_ij =
/// Φ_ji`), the diagonal holds the main effects `φ_i - Σ_j Φ_ij`, and the
/// bottom-right entry the expected value: every row sums to the raw output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shap_interactions(
    trees: &[TreeModel],
    ds: &Dataset<'_>,
    k: usize,
    init: &[f64],
    scale: f64,
    n_columns: usize,
    feature_map: Option<&[usize]>,
    n_jobs: i32,
) -> Vec<f64> {
    use crate::tree::shap::{ShapScratch, TreeExplainer};
    let explainers: Vec<TreeExplainer<'_>> = trees.iter().map(TreeExplainer::new).collect();
    let mut bias = init.to_vec();
    for e in &explainers {
        for (b, v) in bias.iter_mut().zip(e.expected_value()) {
            *b += scale * v;
        }
    }
    let m = n_columns + 1;
    let width = m * m * k;
    let mut out = vec![0.0; ds.n_rows() * width];
    let threads = parallel::resolve_threads(n_jobs);
    const CHUNK: usize = 16;
    parallel::for_each_chunk_mut(&mut out, CHUNK * width, threads, |ci, chunk| {
        let mut scratch = ShapScratch::default();
        let mut phi = vec![0.0; n_columns * k];
        let mut tmp = vec![0.0; n_columns * k];
        let mut inter = vec![0.0; n_columns * n_columns * k];
        for (r, row_out) in chunk.chunks_mut(width).enumerate() {
            let row = ci * CHUNK + r;
            phi.iter_mut().for_each(|v| *v = 0.0);
            inter.iter_mut().for_each(|v| *v = 0.0);
            for e in &explainers {
                e.explain(ds, row, feature_map, scale, &mut phi, &mut scratch);
                e.explain_interactions(
                    ds,
                    row,
                    feature_map,
                    scale,
                    n_columns,
                    &mut inter,
                    &mut tmp,
                    &mut scratch,
                );
            }
            for i in 0..n_columns {
                for o in 0..k {
                    let mut off = 0.0;
                    for j in (0..n_columns).filter(|&j| j != i) {
                        let v = inter[(i * n_columns + j) * k + o];
                        row_out[(i * m + j) * k + o] = v;
                        off += v;
                    }
                    row_out[(i * m + i) * k + o] = phi[i * k + o] - off;
                }
            }
            row_out[(n_columns * m + n_columns) * k..].copy_from_slice(&bias);
        }
    });
    out
}

/// `out[i*k..] = init + Σ_trees leaf(i)` for every row of `ds`, parallel over rows.
pub(crate) fn sum_trees(
    trees: &[TreeModel],
    ds: &Dataset<'_>,
    k: usize,
    init: &[f64],
    n_jobs: i32,
) -> Vec<f64> {
    let n = ds.n_rows();
    let mut out = vec![0.0; n * k];
    let threads = parallel::resolve_threads(n_jobs);
    parallel::for_each_chunk_mut(&mut out, PREDICT_CHUNK * k, threads, |ci, chunk| {
        let start = ci * PREDICT_CHUNK;
        for (j, row_out) in chunk.chunks_mut(k).enumerate() {
            row_out.copy_from_slice(init);
            for t in trees {
                t.accumulate(ds, start + j, row_out);
            }
        }
    });
    out
}

/// Leaf index of every (row, tree), row-major `n x n_trees`.
pub(crate) fn leaf_indices(trees: &[TreeModel], ds: &Dataset<'_>, n_jobs: i32) -> Vec<u32> {
    let n = ds.n_rows();
    let t = trees.len().max(1);
    let mut out = vec![0u32; n * trees.len()];
    let threads = parallel::resolve_threads(n_jobs);
    parallel::for_each_chunk_mut(&mut out, PREDICT_CHUNK * t, threads, |ci, chunk| {
        let start = ci * PREDICT_CHUNK;
        for (j, row_out) in chunk.chunks_mut(t).enumerate() {
            for (o, tree) in row_out.iter_mut().zip(trees) {
                *o = tree.leaf_index(ds, start + j) as u32;
            }
        }
    });
    out
}

/// Gain importances normalised per tree, averaged, and normalised to sum to one.
pub(crate) fn gain_importances(trees: &[TreeModel], n_features: usize) -> Vec<f64> {
    let mut total = vec![0.0; n_features];
    let mut tmp = vec![0.0; n_features];
    for t in trees {
        tmp.iter_mut().for_each(|v| *v = 0.0);
        t.add_gain_importance(&mut tmp);
        let s: f64 = tmp.iter().sum();
        if s > 0.0 {
            for (a, b) in total.iter_mut().zip(&tmp) {
                *a += b / s;
            }
        }
    }
    let s: f64 = total.iter().sum();
    if s > 0.0 {
        total.iter_mut().for_each(|v| *v /= s);
    }
    total
}
