//! Gradient histograms.
//!
//! For each feature and bin the histogram stores, for `K` outputs,
//! `[g_0 .. g_{K-1}, h_0 .. h_{K-1}, count]` (stride `2K + 1`).

use super::learner::Gradients;
use crate::binning::{BinColumn, BinnedMatrix};
use crate::collective::Reducer;
use crate::parallel;

/// Histograms of a node for a subset of the features.
#[derive(Debug, Clone)]
pub struct Histogram {
    pub k: usize,
    /// `per_feature[f]` is `Some(n_bins[f] * (2K+1) values)` for computed features.
    pub per_feature: Vec<Option<Vec<f64>>>,
}

impl Histogram {
    /// Entry stride.
    #[inline]
    pub fn stride(&self) -> usize {
        2 * self.k + 1
    }

    /// Histogram of feature `f`, if computed.
    pub fn feature(&self, f: usize) -> Option<&[f64]> {
        self.per_feature[f].as_deref()
    }

    /// True when all features listed in `features` are available.
    pub fn has_all(&self, features: &[usize]) -> bool {
        features.iter().all(|&f| self.per_feature[f].is_some())
    }

    /// `self - other` for features present in both (sibling via subtraction trick).
    pub fn subtract(&self, other: &Histogram) -> Histogram {
        let per_feature = self
            .per_feature
            .iter()
            .zip(&other.per_feature)
            .map(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => Some(a.iter().zip(b).map(|(x, y)| x - y).collect()),
                _ => None,
            })
            .collect();
        Histogram {
            k: self.k,
            per_feature,
        }
    }
}

/// Sum histograms across workers in one reduction (nothing when `red` is not
/// distributed). Every worker holds the same features, so the layouts agree.
pub fn reduce(hists: &mut [Histogram], red: &dyn Reducer) {
    if !red.is_distributed() {
        return;
    }
    let len: usize = hists
        .iter()
        .flat_map(|h| h.per_feature.iter().flatten())
        .map(Vec::len)
        .sum();
    let mut buf = Vec::with_capacity(len);
    for h in hists.iter() {
        h.per_feature
            .iter()
            .flatten()
            .for_each(|v| buf.extend_from_slice(v));
    }
    red.sum(&mut buf);
    let mut at = 0;
    for h in hists.iter_mut() {
        for v in h.per_feature.iter_mut().flatten() {
            let n = v.len();
            v.copy_from_slice(&buf[at..at + n]);
            at += n;
        }
    }
}

/// Gradients of `rows` gathered contiguously: `[g_0..g_{K-1}, h_0..h_{K-1}]` per row.
///
/// Building a histogram then reads the gradients sequentially once per feature,
/// instead of gathering them for every feature.
fn gather(rows: &[u32], g: &Gradients<'_>) -> Vec<f64> {
    let k = g.k;
    let mut out = Vec::with_capacity(rows.len() * 2 * k);
    if k == 1 {
        for &r in rows {
            out.push(g.grad[r as usize]);
            out.push(g.hess[r as usize]);
        }
    } else {
        for &r in rows {
            let r = r as usize;
            out.extend_from_slice(&g.grad[r * k..(r + 1) * k]);
            out.extend_from_slice(&g.hess[r * k..(r + 1) * k]);
        }
    }
    out
}

/// Single-output histogram of a u8 column: a 256-bin table indexed by the bin
/// byte needs no bounds checks in the hot loop.
fn accumulate_u8_k1(bins: &[u8], rows: &[u32], gh: &[f64], out: &mut [f64]) {
    let mut table = [[0.0f64; 3]; 256];
    for (&r, p) in rows.iter().zip(gh.chunks_exact(2)) {
        let cell = &mut table[usize::from(bins[r as usize])];
        cell[0] += p[0];
        cell[1] += p[1];
        cell[2] += 1.0;
    }
    for (dst, src) in out.chunks_exact_mut(3).zip(&table) {
        dst.copy_from_slice(src);
    }
}

fn accumulate<T: Copy + Into<usize>>(
    bins: &[T],
    rows: &[u32],
    gh: &[f64],
    k: usize,
    out: &mut [f64],
) {
    if k == 1 {
        for (&r, p) in rows.iter().zip(gh.chunks_exact(2)) {
            let b = bins[r as usize].into() * 3;
            out[b] += p[0];
            out[b + 1] += p[1];
            out[b + 2] += 1.0;
        }
    } else {
        let stride = 2 * k + 1;
        for (&r, p) in rows.iter().zip(gh.chunks_exact(2 * k)) {
            let b = bins[r as usize].into() * stride;
            for j in 0..2 * k {
                out[b + j] += p[j];
            }
            out[b + 2 * k] += 1.0;
        }
    }
}

fn feature_hist(
    bins: &BinnedMatrix,
    feature: usize,
    rows: &[u32],
    gh: &[f64],
    k: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; bins.n_bins[feature] * (2 * k + 1)];
    match &bins.columns[feature] {
        // The table costs a 6 KiB clear and copy: only worth it on large nodes
        // (deep forest trees are dominated by small ones).
        BinColumn::U8(v) if k == 1 && rows.len() >= 1024 => accumulate_u8_k1(v, rows, gh, &mut out),
        BinColumn::U8(v) => accumulate(v, rows, gh, k, &mut out),
        BinColumn::U16(v) => accumulate(v, rows, gh, k, &mut out),
    }
    out
}

/// Histogram of one feature over `rows`.
pub fn build_feature(
    bins: &BinnedMatrix,
    feature: usize,
    rows: &[u32],
    g: &Gradients<'_>,
) -> Vec<f64> {
    feature_hist(bins, feature, rows, &gather(rows, g), g.k)
}

/// Histograms of `features` over `rows`, parallel over features for large nodes.
pub fn build(
    bins: &BinnedMatrix,
    features: &[usize],
    rows: &[u32],
    g: &Gradients<'_>,
    threads: usize,
) -> Histogram {
    build_many(bins, features, &[rows], g, threads)
        .pop()
        .expect("one row set")
}

/// Histograms of `features` for several row sets at once (e.g. all nodes of a
/// level), parallel over features: one round of thread work for all sets.
pub fn build_many(
    bins: &BinnedMatrix,
    features: &[usize],
    row_sets: &[&[u32]],
    g: &Gradients<'_>,
    threads: usize,
) -> Vec<Histogram> {
    let total_rows: usize = row_sets.iter().map(|r| r.len()).sum();
    let work = total_rows.saturating_mul(features.len());
    let threads = if work < 1 << 16 { 1 } else { threads };
    let gathered: Vec<Vec<f64>> = row_sets.iter().map(|rows| gather(rows, g)).collect();
    let per_feature: Vec<Vec<Vec<f64>>> = parallel::map_indexed(features.len(), threads, |i| {
        row_sets
            .iter()
            .zip(&gathered)
            .map(|(rows, gh)| feature_hist(bins, features[i], rows, gh, g.k))
            .collect()
    });
    assemble(
        bins.n_features(),
        g.k,
        features,
        row_sets.len(),
        per_feature,
    )
}

/// Per-feature histograms of several row sets, indexed `[feature][set]`.
type PerFeature = Vec<Vec<Vec<f64>>>;

/// Gather per-feature results (`[feature][set]`) into one histogram per set.
fn assemble(
    n_features: usize,
    k: usize,
    features: &[usize],
    n_sets: usize,
    per_feature: PerFeature,
) -> Vec<Histogram> {
    let mut out: Vec<Histogram> = (0..n_sets)
        .map(|_| Histogram {
            k,
            per_feature: vec![None; n_features],
        })
        .collect();
    for (&f, sets) in features.iter().zip(per_feature) {
        for (h, hist) in out.iter_mut().zip(sets) {
            h.per_feature[f] = Some(hist);
        }
    }
    out
}

/// Histograms of both children of several nodes: the child holding `small_sets[i]`
/// is accumulated from its rows, its sibling is `parents[i]` minus it. Both happen
/// in the same parallel pass over features. Returns `(small, sibling)` per node.
pub fn build_children(
    bins: &BinnedMatrix,
    features: &[usize],
    small_sets: &[&[u32]],
    parents: &[Histogram],
    g: &Gradients<'_>,
    threads: usize,
) -> Vec<(Histogram, Histogram)> {
    let total_rows: usize = small_sets.iter().map(|r| r.len()).sum();
    let work = (total_rows + 256 * small_sets.len()).saturating_mul(features.len());
    let threads = if work < 1 << 16 { 1 } else { threads };
    let gathered: Vec<Vec<f64>> = small_sets.iter().map(|rows| gather(rows, g)).collect();
    let per_feature: Vec<Vec<(Vec<f64>, Vec<f64>)>> =
        parallel::map_indexed(features.len(), threads, |i| {
            let f = features[i];
            small_sets
                .iter()
                .zip(&gathered)
                .zip(parents)
                .map(|((rows, gh), parent)| {
                    let small = feature_hist(bins, f, rows, gh, g.k);
                    let p = parent.feature(f).expect("parent histogram has the feature");
                    let big = p.iter().zip(&small).map(|(a, b)| a - b).collect();
                    (small, big)
                })
                .collect()
        });
    let (smalls, bigs): (PerFeature, PerFeature) = per_feature
        .into_iter()
        .map(|sets| sets.into_iter().unzip())
        .unzip();
    let n = small_sets.len();
    let smalls = assemble(bins.n_features(), g.k, features, n, smalls);
    let bigs = assemble(bins.n_features(), g.k, features, n, bigs);
    smalls.into_iter().zip(bigs).collect()
}
