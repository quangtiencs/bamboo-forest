//! One-dimensional k-means binning (scikit-learn
//! `KBinsDiscretizer(strategy="kmeans")`).
//!
//! Lloyd iterations on the weighted distinct values, from centres at the
//! quantiles; a cluster is an interval, so every iteration costs `O(k log m)` with
//! prefix sums. Edges lie halfway between consecutive centres, moved to the
//! midpoint between the two distinct values around them. Clusters follow the
//! density of the values (dense regions get narrow bins) while large gaps are kept
//! as boundaries, unlike quantiles.

use super::quantile::midpoint;

const MAX_ITER: usize = 100;

/// Strictly increasing edges from non-missing `values` (sorted in place).
pub fn edges(values: &mut [f64], max_bins: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    values.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut distinct: Vec<f64> = Vec::new();
    let mut w: Vec<f64> = vec![0.0]; // prefix counts
    let mut wx: Vec<f64> = vec![0.0]; // prefix sums of values
    for &v in values.iter() {
        if distinct.last() == Some(&v) {
            *w.last_mut().expect("non-empty") += 1.0;
            *wx.last_mut().expect("non-empty") += v;
        } else {
            distinct.push(v);
            w.push(w[w.len() - 1] + 1.0);
            wx.push(wx[wx.len() - 1] + v);
        }
    }
    let m = distinct.len();
    if m <= max_bins {
        return distinct.windows(2).map(|w| midpoint(w[0], w[1])).collect();
    }
    let total = w[m];
    // Centres at the weighted quantiles (i + 0.5) / k.
    let mut centres: Vec<f64> = (0..max_bins)
        .map(|i| {
            let target = (i as f64 + 0.5) / max_bins as f64 * total;
            let p = w[1..].partition_point(|&c| c < target).min(m - 1);
            distinct[p]
        })
        .collect();
    centres.dedup();
    let scale = (distinct[m - 1] - distinct[0]).abs().max(f64::MIN_POSITIVE);
    for _ in 0..MAX_ITER {
        // Cluster i holds the values in (b[i - 1], b[i]].
        let mut next = Vec::with_capacity(centres.len());
        let mut start = 0;
        for i in 0..centres.len() {
            let end = if i + 1 < centres.len() {
                let b = 0.5 * (centres[i] + centres[i + 1]);
                distinct.partition_point(|&d| d <= b)
            } else {
                m
            };
            let cw = w[end] - w[start];
            if cw > 0.0 {
                next.push((wx[end] - wx[start]) / cw);
            }
            start = end;
        }
        let moved = next.len() != centres.len()
            || next
                .iter()
                .zip(&centres)
                .any(|(a, b)| (a - b).abs() > 1e-12 * scale);
        centres = next;
        if !moved {
            break;
        }
    }
    let raw: Vec<f64> = centres.windows(2).map(|c| 0.5 * (c[0] + c[1])).collect();
    super::snap(&distinct, &raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_clusters() {
        let mut v: Vec<f64> = (0..100).map(|i| i as f64 * 0.01).collect();
        v.extend((0..100).map(|i| 50.0 + i as f64 * 0.01));
        v.extend((0..100).map(|i| 100.0 + i as f64 * 0.01));
        let e = edges(&mut v, 3);
        assert_eq!(e.len(), 2);
        assert!(e[0] > 0.99 && e[0] < 50.0, "{e:?}");
        assert!(e[1] > 50.99 && e[1] < 100.0, "{e:?}");
    }

    #[test]
    fn edges_increase() {
        let mut rng = crate::rng::Rng::new(1);
        let mut v: Vec<f64> = (0..5000).map(|_| rng.next_f64().powi(3) * 1e3).collect();
        let e = edges(&mut v, 64);
        assert!(!e.is_empty() && e.len() < 64);
        assert!(e.windows(2).all(|w| w[0] < w[1]));
    }
}
