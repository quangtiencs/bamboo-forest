//! Gradient histograms.
//!
//! For each feature and bin the histogram stores, for `K` outputs,
//! `[g_0 .. g_{K-1}, h_0 .. h_{K-1}, count]` (stride `2K + 1`).

use super::learner::Gradients;
use crate::binning::{BinColumn, BinnedMatrix};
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

fn accumulate<T: Copy + Into<usize>>(bins: &[T], rows: &[u32], g: &Gradients<'_>, out: &mut [f64]) {
    let k = g.k;
    if k == 1 {
        for &r in rows {
            let r = r as usize;
            let b = bins[r].into() * 3;
            out[b] += g.grad[r];
            out[b + 1] += g.hess[r];
            out[b + 2] += 1.0;
        }
    } else {
        let stride = 2 * k + 1;
        for &r in rows {
            let r = r as usize;
            let b = bins[r].into() * stride;
            let gr = &g.grad[r * k..(r + 1) * k];
            let hr = &g.hess[r * k..(r + 1) * k];
            for j in 0..k {
                out[b + j] += gr[j];
                out[b + k + j] += hr[j];
            }
            out[b + 2 * k] += 1.0;
        }
    }
}

/// Histogram of one feature over `rows`.
pub fn build_feature(
    bins: &BinnedMatrix,
    feature: usize,
    rows: &[u32],
    g: &Gradients<'_>,
) -> Vec<f64> {
    let mut out = vec![0.0; bins.n_bins[feature] * (2 * g.k + 1)];
    match &bins.columns[feature] {
        BinColumn::U8(v) => accumulate(v, rows, g, &mut out),
        BinColumn::U16(v) => accumulate(v, rows, g, &mut out),
    }
    out
}

/// Histograms of `features` over `rows`, parallel over features for large nodes.
pub fn build(
    bins: &BinnedMatrix,
    features: &[usize],
    rows: &[u32],
    g: &Gradients<'_>,
    threads: usize,
) -> Histogram {
    let work = rows.len().saturating_mul(features.len());
    let threads = if work < 1 << 16 { 1 } else { threads };
    let computed = parallel::map_indexed(features.len(), threads, |i| {
        build_feature(bins, features[i], rows, g)
    });
    let mut per_feature: Vec<Option<Vec<f64>>> = vec![None; bins.n_features()];
    for (&f, h) in features.iter().zip(computed) {
        per_feature[f] = Some(h);
    }
    Histogram {
        k: g.k,
        per_feature,
    }
}
