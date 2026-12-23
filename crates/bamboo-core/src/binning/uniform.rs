//! Equal-width binning (scikit-learn `KBinsDiscretizer(strategy="uniform")`).
//!
//! Edges split `[min, max]` into `max_bins` intervals of the same width; an edge is
//! moved to the midpoint between the two distinct values around it, and empty
//! intervals are merged, so no bin is empty. With at most `max_bins` distinct values
//! the edges are the midpoints between them.

use super::quantile::midpoint;

/// Strictly increasing edges from non-missing `values` (sorted in place).
pub fn edges(values: &mut [f64], max_bins: usize) -> Vec<f64> {
    let distinct = super::sorted_distinct(values);
    let m = distinct.len();
    if m <= max_bins {
        return distinct.windows(2).map(|w| midpoint(w[0], w[1])).collect();
    }
    let (lo, hi) = (distinct[0], distinct[m - 1]);
    let raw: Vec<f64> = (1..max_bins)
        .map(|k| lo + (hi - lo) * (k as f64 / max_bins as f64))
        .collect();
    super::snap(&distinct, &raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_widths() {
        let mut v: Vec<f64> = (0..=100).map(f64::from).collect();
        let e = edges(&mut v, 4);
        assert_eq!(e, vec![25.5, 50.5, 75.5]);
    }

    #[test]
    fn empty_intervals_are_merged() {
        let mut v = vec![0.0, 0.1, 0.2, 100.0, 0.3, 0.4];
        let e = edges(&mut v, 4);
        assert_eq!(e.len(), 1);
        assert!((e[0] - 50.2).abs() < 1e-9);
    }
}
