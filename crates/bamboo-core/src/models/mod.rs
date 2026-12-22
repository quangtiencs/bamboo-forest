//! The user-facing model families.

pub mod boosting;
pub mod cat_encoding;
pub mod density;
pub mod embedding;
pub mod forest;
pub mod isolation;
pub mod probreg;

use crate::data::Dataset;
use crate::parallel;
use crate::tree::TreeModel;

/// Rows per parallel prediction chunk.
const PREDICT_CHUNK: usize = 2048;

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
