//! Point masses: values repeated in a large share of the rows.
//!
//! Zero-inflated features (counts, amounts, sensor readings at rest) hold one value
//! in most rows. Quantile edges then collapse onto that value and are de-duplicated:
//! with 70 % zeros, 70 % of the bin budget is lost and the non-zero part gets ~30 %
//! of `max_bins`, while zero shares a bin with its neighbours.
//!
//! Before running the binning method, every value holding at least one bin's share
//! of the rows (`count * max_bins >= n`) is set apart as an *atom* and gets a bin of
//! its own; the method then places the remaining `max_bins - 2 * atoms` bins on the
//! other values only. A split can therefore isolate the zeros (`x <= 0` against
//! `x > 0`, and `x < 0` against `x >= 0`), and the continuous part keeps its full
//! resolution. A feature without atoms is binned exactly as by the method alone.

/// Strictly increasing edges of `values` (non-missing, sorted in place) with at most
/// `max_bins` bins, atoms in bins of their own and `method` binning the rest.
pub fn edges(
    values: &mut [f64],
    max_bins: usize,
    method: impl Fn(&mut [f64], usize) -> Vec<f64>,
) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut distinct: Vec<f64> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    for &v in values.iter() {
        if distinct.last() == Some(&v) {
            *counts.last_mut().expect("non-empty") += 1;
        } else {
            distinct.push(v);
            counts.push(1);
        }
    }
    let m = distinct.len();
    // Every distinct value gets its own bin anyway.
    if m <= max_bins {
        return method(values, max_bins);
    }
    let n = values.len();
    let mut atoms: Vec<usize> = (0..m)
        .filter(|&i| counts[i] >= 2 && counts[i] * max_bins >= n)
        .collect();
    // Keep at least two bins for the other values: the heaviest atoms win.
    let max_atoms = max_bins.saturating_sub(2) / 2;
    if atoms.len() > max_atoms {
        atoms.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        atoms.truncate(max_atoms);
        atoms.sort_unstable();
    }
    if atoms.is_empty() {
        return method(values, max_bins);
    }
    let mut is_atom = vec![false; m];
    for &a in &atoms {
        is_atom[a] = true;
    }
    let mut rest: Vec<f64> = Vec::with_capacity(n);
    for i in (0..m).filter(|&i| !is_atom[i]) {
        rest.extend(std::iter::repeat_n(distinct[i], counts[i]));
    }
    // Cut `c` separates distinct[c - 1] from distinct[c].
    let mut cuts: Vec<usize> = Vec::new();
    if !rest.is_empty() {
        for e in method(&mut rest, max_bins - 2 * atoms.len()) {
            let c = distinct.partition_point(|&d| d <= e);
            if c > 0 && c < m {
                cuts.push(c);
            }
        }
    }
    for &a in &atoms {
        if a > 0 {
            cuts.push(a);
        }
        if a + 1 < m {
            cuts.push(a + 1);
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts.iter()
        .map(|&c| super::quantile::midpoint(distinct[c - 1], distinct[c]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::{FeatureBins, quantile};

    fn zero_inflated(n: usize, zeros: f64) -> Vec<f64> {
        let mut rng = crate::rng::Rng::new(3);
        (0..n)
            .map(|_| {
                if rng.next_f64() < zeros {
                    0.0
                } else {
                    rng.next_f64() * 100.0 + 0.01
                }
            })
            .collect()
    }

    #[test]
    fn zeros_get_their_own_bin_and_the_rest_keeps_the_budget() {
        let mut v = zero_inflated(20_000, 0.7);
        let plain = quantile::edges(&mut v.clone(), 64);
        let e = edges(&mut v, 64, quantile::edges);
        assert!(e.windows(2).all(|w| w[0] < w[1]));
        assert!(e.len() < 64);
        // Quantiles spend ~70 % of the budget on zero; atoms spend one edge.
        assert!(plain.len() < 25, "{}", plain.len());
        assert!(e.len() >= 60, "{}", e.len());
        // Zero alone in the first bin.
        assert_eq!(FeatureBins::bin_numerical(&e, 0.0), 0);
        assert_eq!(FeatureBins::bin_numerical(&e, 0.01), 1);
    }

    #[test]
    fn atoms_inside_the_range_are_isolated_on_both_sides() {
        let mut v: Vec<f64> = (0..1000).map(|i| i as f64 - 500.0).collect();
        v.extend(std::iter::repeat_n(0.0, 3000));
        let e = edges(&mut v, 16, quantile::edges);
        let b = FeatureBins::bin_numerical(&e, 0.0);
        assert_eq!(FeatureBins::bin_numerical(&e, -1.0), b - 1);
        assert_eq!(FeatureBins::bin_numerical(&e, 1.0), b + 1);
        assert!(e.len() < 16);
    }

    #[test]
    fn no_atom_means_no_change() {
        let mut v: Vec<f64> = (0..5000).map(|i| ((i * 7919) % 5000) as f64).collect();
        let plain = quantile::edges(&mut v.clone(), 32);
        assert_eq!(edges(&mut v, 32, quantile::edges), plain);
    }

    #[test]
    fn many_atoms_keep_the_heaviest() {
        // 50 values, each 2 % of the rows: all are atoms for 255 bins, too many for 8.
        let mut v: Vec<f64> = (0..5000).map(|i| (i % 50) as f64).collect();
        v.extend((0..200).map(|i| 1000.0 + i as f64));
        let e = edges(&mut v, 8, quantile::edges);
        assert!(e.len() < 8 && e.windows(2).all(|w| w[0] < w[1]));
    }
}
