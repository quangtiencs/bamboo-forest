//! Quantile binning, following scikit-learn's `HistGradientBoosting` binner.
//!
//! * If a feature has at most `max_bins` distinct values, edges are the midpoints
//!   between consecutive distinct values (splits are then exact).
//! * Otherwise edges are the `max_bins - 1` inner percentiles (midpoint
//!   interpolation), de-duplicated.

/// Compute strictly increasing bin edges from non-missing `values` (sorted in place).
pub fn edges(values: &mut [f64], max_bins: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut distinct: Vec<f64> = Vec::new();
    for &v in values.iter() {
        if distinct.last() != Some(&v) {
            distinct.push(v);
        }
    }
    let mut out = Vec::new();
    if distinct.len() <= max_bins {
        for w in distinct.windows(2) {
            out.push(midpoint(w[0], w[1]));
        }
        return out;
    }
    let n = values.len();
    for k in 1..max_bins {
        let q = k as f64 / max_bins as f64;
        let pos = q * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        // numpy "midpoint" interpolation.
        let e = if lo == hi {
            values[lo]
        } else {
            midpoint(values[lo], values[hi])
        };
        if out.last().is_none_or(|&last| e > last) && e < distinct[distinct.len() - 1] {
            out.push(e);
        }
    }
    out
}

pub(crate) fn midpoint(a: f64, b: f64) -> f64 {
    let m = a + (b - a) * 0.5;
    // Guard against rounding making the edge equal to b (would merge two values).
    if m >= b { a } else { m }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn few_distinct_values_give_midpoints() {
        let mut v = vec![3.0, 1.0, 2.0, 2.0];
        assert_eq!(edges(&mut v, 255), vec![1.5, 2.5]);
    }

    #[test]
    fn many_values_respect_max_bins() {
        let mut v: Vec<f64> = (0..10_000).map(|i| i as f64).collect();
        let e = edges(&mut v, 16);
        assert_eq!(e.len(), 15);
        assert!(e.windows(2).all(|w| w[0] < w[1]));
    }
}
