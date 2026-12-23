//! CatBoost-style `GreedyLogSum` binning.
//!
//! Starting from a single bin, repeatedly split the bin whose best split increases
//! `sum(log(bin_weight))` the most, where splits may only fall between distinct
//! values. This yields balanced bins while never separating equal values.

use std::collections::BinaryHeap;

#[derive(Debug, PartialEq)]
struct Candidate {
    gain: f64,
    lo: usize,  // first distinct-value index of the bin
    hi: usize,  // one past the last distinct-value index
    cut: usize, // split: [lo, cut) | [cut, hi)
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then(other.lo.cmp(&self.lo))
    }
}

/// Best cut of the bin `[lo, hi)` given prefix counts, or `None` if it has one value.
fn best_cut(prefix: &[f64], lo: usize, hi: usize) -> Option<Candidate> {
    if hi - lo < 2 {
        return None;
    }
    let total = prefix[hi] - prefix[lo];
    let half = prefix[lo] + total / 2.0;
    // First cut position whose left weight reaches half the bin weight.
    let p = prefix[lo + 1..hi].partition_point(|&c| c < half) + lo + 1;
    let mut best: Option<Candidate> = None;
    for cut in [p.saturating_sub(1), p, p + 1] {
        if cut <= lo || cut >= hi {
            continue;
        }
        let l = prefix[cut] - prefix[lo];
        let r = prefix[hi] - prefix[cut];
        let gain = l.ln() + r.ln() - total.ln();
        if best.as_ref().is_none_or(|b| gain > b.gain) {
            best = Some(Candidate { gain, lo, hi, cut });
        }
    }
    best
}

/// Compute strictly increasing bin edges from non-missing `values` (sorted in place).
pub fn edges(values: &mut [f64], max_bins: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut distinct: Vec<f64> = Vec::new();
    let mut prefix: Vec<f64> = vec![0.0];
    for &v in values.iter() {
        if distinct.last() == Some(&v) {
            *prefix.last_mut().expect("non-empty") += 1.0;
        } else {
            distinct.push(v);
            let last = *prefix.last().expect("non-empty");
            prefix.push(last + 1.0);
        }
    }
    let m = distinct.len();
    let mut cuts = Vec::new();
    let mut heap = BinaryHeap::new();
    if let Some(c) = best_cut(&prefix, 0, m) {
        heap.push(c);
    }
    while cuts.len() + 1 < max_bins {
        let Some(c) = heap.pop() else { break };
        cuts.push(c.cut);
        if let Some(l) = best_cut(&prefix, c.lo, c.cut) {
            heap.push(l);
        }
        if let Some(r) = best_cut(&prefix, c.cut, c.hi) {
            heap.push(r);
        }
    }
    cuts.sort_unstable();
    cuts.iter()
        .map(|&c| {
            let (a, b) = (distinct[c - 1], distinct[c]);
            let mid = a + (b - a) * 0.5;
            if mid >= b { a } else { mid }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_bins() {
        let mut v: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        let e = edges(&mut v, 4);
        assert_eq!(e.len(), 3);
        assert!((e[1] - 499.5).abs() < 1.0);
    }

    #[test]
    fn never_splits_equal_values() {
        let mut v = vec![1.0; 100];
        v.extend([2.0, 3.0]);
        let e = edges(&mut v, 10);
        assert_eq!(e, vec![1.5, 2.5]);
    }
}
