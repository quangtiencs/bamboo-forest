//! The user-facing model families.

pub mod arf;
pub mod boosting;
pub mod cat_encoding;
pub mod causal;
pub mod density;
pub mod embedding;
pub mod encoder;
pub mod forest;
pub(crate) mod grf;
pub mod isolation;
pub(crate) mod ordered;
pub mod probreg;
pub mod spectral;
pub mod survival;

use crate::data::Dataset;
use crate::error::{BambooForestError, Result};
use crate::parallel;
use crate::tree::TreeModel;

/// Rows per parallel prediction chunk.
const PREDICT_CHUNK: usize = 2048;

/// SHAP values need every split to read one feature (TreeSHAP follows a feature
/// down both branches of the splits on it).
pub(crate) fn check_axis_aligned(trees: &[TreeModel]) -> Result<()> {
    if trees.iter().any(TreeModel::has_oblique) {
        return Err(BambooForestError::Unsupported(
            "SHAP values of a model with oblique splits (TreeSHAP needs splits on one feature)"
                .into(),
        ));
    }
    Ok(())
}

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

/// Shift per-tree leaf indices (`n x n_trees`, from [`leaf_indices`]) to global
/// one-hot columns: tree `j`'s leaves come after the leaves of trees `0..j`.
/// Returns the total number of columns.
pub(crate) fn leaf_columns(trees: &[TreeModel], leaves: &mut [u32]) -> usize {
    let t = trees.len().max(1);
    let mut offsets = Vec::with_capacity(trees.len());
    let mut acc = 0usize;
    for tree in trees {
        offsets.push(acc as u32);
        acc += tree.n_leaves();
    }
    for row in leaves.chunks_mut(t) {
        for (v, off) in row.iter_mut().zip(&offsets) {
            *v += off;
        }
    }
    acc
}

/// Total number of leaves.
pub(crate) fn n_leaves(trees: &[TreeModel]) -> usize {
    trees.iter().map(TreeModel::n_leaves).sum()
}

/// Proximities (Breiman 2001): the fraction of the `t` trees in which row `i` of
/// `a` and row `j` of `b` share a leaf, row-major `n_a x n_b`. `a` and `b` are
/// leaf indices `n x t` (from [`leaf_indices`]). Rows of `b` are bucketed by
/// leaf per tree, so the cost is the number of co-occurring pairs.
#[cfg(test)]
pub(crate) fn proximity(a: &[u32], b: &[u32], t: usize, n_jobs: i32) -> Vec<f64> {
    proximity_masked(a, b, t, None, None, n_jobs)
}

/// Out-of-bag membership of rows: bit `j` of `bits[row * words + j / 64]` is set
/// when the row was out of bag in tree `j`.
pub(crate) struct OobMask {
    pub bits: Vec<u64>,
    pub words: usize,
}

impl OobMask {
    #[inline]
    pub(crate) fn get(&self, row: usize, tree: usize) -> bool {
        self.bits[row * self.words + tree / 64] >> (tree % 64) & 1 == 1
    }

    fn row(&self, row: usize) -> &[u64] {
        &self.bits[row * self.words..(row + 1) * self.words]
    }
}

/// Proximities restricted to trees where the rows are out of bag: for rows `i`
/// of `a` and `r` of `b`, shared leaves over the trees where `i` is out of bag
/// (`oob_a`) and `r` too (`oob_b`, when given), divided by the number of such
/// trees (NaN when there is none). Without masks: [`proximity`].
pub(crate) fn proximity_masked(
    a: &[u32],
    b: &[u32],
    t: usize,
    oob_a: Option<&OobMask>,
    oob_b: Option<&OobMask>,
    n_jobs: i32,
) -> Vec<f64> {
    let (n_a, n_b) = (a.len() / t.max(1), b.len() / t.max(1));
    // Per tree: rows of `b` (out of bag in that tree) sorted by leaf, and each
    // leaf's range.
    let in_b = |r: usize, j: usize| oob_b.is_none_or(|m| m.get(r, j));
    let buckets: Vec<(Vec<u32>, Vec<usize>)> = (0..t)
        .map(|j| {
            let n_leaf = (0..n_b)
                .map(|r| b[r * t + j] as usize + 1)
                .max()
                .unwrap_or(0);
            let mut start = vec![0usize; n_leaf + 1];
            for r in (0..n_b).filter(|&r| in_b(r, j)) {
                start[b[r * t + j] as usize + 1] += 1;
            }
            for l in 0..n_leaf {
                start[l + 1] += start[l];
            }
            let mut fill = start.clone();
            let mut rows = vec![0u32; start[n_leaf]];
            for r in (0..n_b).filter(|&r| in_b(r, j)) {
                let l = b[r * t + j] as usize;
                rows[fill[l]] = r as u32;
                fill[l] += 1;
            }
            (rows, start)
        })
        .collect();
    let mut out = vec![0.0; n_a * n_b];
    let tf = t.max(1) as f64;
    let threads = parallel::resolve_threads(n_jobs);
    const CHUNK: usize = 64;
    parallel::for_each_chunk_mut(&mut out, CHUNK * n_b.max(1), threads, |ci, chunk| {
        for (k, row_out) in chunk.chunks_mut(n_b.max(1)).enumerate() {
            let i = ci * CHUNK + k;
            for (j, (rows, start)) in buckets.iter().enumerate() {
                if oob_a.is_some_and(|m| !m.get(i, j)) {
                    continue;
                }
                let l = a[i * t + j] as usize;
                if l + 1 < start.len() {
                    for &r in &rows[start[l]..start[l + 1]] {
                        row_out[r as usize] += 1.0;
                    }
                }
            }
            // Integer counts, then one division: exact fractions (1 on the diagonal).
            match (oob_a, oob_b) {
                (None, _) => row_out.iter_mut().for_each(|v| *v /= tf),
                (Some(ma), None) => {
                    let d: u32 = ma.row(i).iter().map(|w| w.count_ones()).sum();
                    row_out.iter_mut().for_each(|v| *v /= d as f64);
                }
                (Some(ma), Some(mb)) => {
                    let ri = ma.row(i);
                    for (r, v) in row_out.iter_mut().enumerate() {
                        let d: u32 = ri
                            .iter()
                            .zip(mb.row(r))
                            .map(|(x, y)| (x & y).count_ones())
                            .sum();
                        *v /= d as f64;
                    }
                }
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

#[cfg(test)]
mod tests {
    #[test]
    fn masked_proximity_matches_brute_force() {
        let mut rng = crate::rng::Rng::new(8);
        let (n, m, t): (usize, usize, usize) = (70, 40, 130);
        let a: Vec<u32> = (0..n * t).map(|_| rng.below(4) as u32).collect();
        let b: Vec<u32> = (0..m * t).map(|_| rng.below(4) as u32).collect();
        let words = t.div_ceil(64);
        let mut bits = vec![0u64; n * words];
        let mut oob = vec![false; n * t];
        for i in 0..n {
            for j in 0..t {
                if rng.next_f64() < 0.37 {
                    bits[i * words + j / 64] |= 1 << (j % 64);
                    oob[i * t + j] = true;
                }
            }
        }
        let mask = super::OobMask { bits, words };
        // Rows of `a` against themselves: both out of bag.
        let p = super::proximity_masked(&a, &a, t, Some(&mask), Some(&mask), 3);
        for i in 0..n {
            for r in 0..n {
                let both: Vec<usize> = (0..t)
                    .filter(|&j| oob[i * t + j] && oob[r * t + j])
                    .collect();
                let same = both
                    .iter()
                    .filter(|&&j| a[i * t + j] == a[r * t + j])
                    .count();
                let want = same as f64 / both.len() as f64;
                assert!((p[i * n + r] - want).abs() < 1e-12, "{i} {r}");
            }
            assert_eq!(p[i * n + i], 1.0);
        }
        // Against other rows: only the row of `a` must be out of bag.
        let p = super::proximity_masked(&a, &b, t, Some(&mask), None, 2);
        for i in 0..n {
            let trees: Vec<usize> = (0..t).filter(|&j| oob[i * t + j]).collect();
            for r in 0..m {
                let same = trees
                    .iter()
                    .filter(|&&j| a[i * t + j] == b[r * t + j])
                    .count();
                assert!((p[i * m + r] - same as f64 / trees.len() as f64).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn proximity_counts_shared_leaves() {
        // 3 rows x 2 trees against 2 rows x 2 trees.
        let a = [0, 1, 0, 2, 3, 2];
        let b = [0, 2, 3, 1];
        let p = super::proximity(&a, &b, 2, 2);
        assert_eq!(p, vec![0.5, 0.5, 1.0, 0.0, 0.5, 0.5]);
        // Brute force on random leaves, several threads.
        let mut rng = crate::rng::Rng::new(3);
        let (n, m, t) = (150, 90, 7);
        let a: Vec<u32> = (0..n * t).map(|_| rng.below(5) as u32).collect();
        let b: Vec<u32> = (0..m * t).map(|_| rng.below(6) as u32).collect();
        let p = super::proximity(&a, &b, t, 4);
        for i in 0..n {
            for j in 0..m {
                let same = (0..t).filter(|&k| a[i * t + k] == b[j * t + k]).count();
                assert_eq!(p[i * m + j], same as f64 / t as f64);
            }
        }
    }
}
