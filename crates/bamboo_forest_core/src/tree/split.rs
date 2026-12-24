//! Split search on gradient histograms.
//!
//! Gain of a split with children `L`, `R` of a node `P` (Newton form, Chen & Guestrin 2016):
//! `score(L) + score(R) - score(P)` with `score(S) = Σ_k T(G_k)^2 / (H_k + λ2)` and
//! `T` the L1 soft-threshold. With `g = -y, h = 1` this is the variance (or, on
//! one-hot targets, Gini) reduction times the node size.

use super::bitset::Bitset;
use super::config::{Bounds, Splitter, TreeConfig};
use super::oblique::Projection;
use crate::rng::Rng;

/// L1 soft-threshold.
#[inline]
pub fn soft_threshold(g: f64, l1: f64) -> f64 {
    if l1 == 0.0 {
        g
    } else if g > l1 {
        g - l1
    } else if g < -l1 {
        g + l1
    } else {
        0.0
    }
}

/// Node score `Σ_k T(G_k)^2 / (H_k + λ2)` from an entry `[g.., h.., count]`.
#[inline]
pub fn score(entry: &[f64], k: usize, l1: f64, l2: f64) -> f64 {
    let mut s = 0.0;
    for j in 0..k {
        let h = entry[k + j] + l2;
        if h > 0.0 {
            let g = soft_threshold(entry[j], l1);
            s += g * g / h;
        }
    }
    s
}

/// Newton leaf values `-T(G_k) / (H_k + λ2)` from an entry.
pub fn leaf_values(entry: &[f64], k: usize, l1: f64, l2: f64, out: &mut [f64]) {
    for j in 0..k {
        let h = entry[k + j] + l2;
        out[j] = if h > 0.0 {
            -soft_threshold(entry[j], l1) / h
        } else {
            0.0
        };
    }
}

/// Newton leaf value of a single output, `-T(G) / (H + λ2)`.
#[inline]
pub fn leaf_value_1(g: f64, h: f64, l1: f64, l2: f64) -> f64 {
    let h = h + l2;
    if h > 0.0 {
        -soft_threshold(g, l1) / h
    } else {
        0.0
    }
}

/// Score of a single-output leaf forced to value `w`:
/// `-(2 (G w + λ1 |w|) + (H + λ2) w²)`, equal to [`score`] at the optimal `w`.
#[inline]
pub fn score_at(g: f64, h: f64, w: f64, l1: f64, l2: f64) -> f64 {
    -(2.0 * (g * w + l1 * w.abs()) + (h + l2) * w * w)
}

/// Monotone-constrained gain of a single-output split: children values are
/// clamped to `bounds`; `None` when their order violates constraint `c`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn constrained_gain(
    (gl, hl): (f64, f64),
    (gr, hr): (f64, f64),
    parent_score: f64,
    c: i8,
    bounds: Bounds,
    l1: f64,
    l2: f64,
) -> Option<f64> {
    let wl = bounds.clamp(leaf_value_1(gl, hl, l1, l2));
    let wr = bounds.clamp(leaf_value_1(gr, hr, l1, l2));
    if (c > 0 && wl > wr) || (c < 0 && wl < wr) {
        return None;
    }
    Some(score_at(gl, hl, wl, l1, l2) + score_at(gr, hr, wr, l1, l2) - parent_score)
}

/// Score of a single-output node whose value is clamped to `bounds`.
#[inline]
pub fn bounded_score(g: f64, h: f64, bounds: Bounds, l1: f64, l2: f64) -> f64 {
    score_at(g, h, bounds.clamp(leaf_value_1(g, h, l1, l2)), l1, l2)
}

/// Which bins go left.
#[derive(Debug, Clone, PartialEq)]
pub enum CandidateKind {
    /// Bins `0..=bin` go left.
    Numerical { bin: usize },
    /// Bins in the set go left.
    Categorical { bins_left: Bitset },
    /// Rows whose projection is at most the threshold go left (`feature` is the
    /// projection's first feature).
    Oblique(Box<Projection>),
}

/// A candidate split of a node.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub feature: usize,
    pub kind: CandidateKind,
    pub default_left: bool,
    pub gain: f64,
}

impl Candidate {
    /// Does bin `b` (of this candidate's feature, `missing` = missing bin) go left?
    #[inline]
    pub fn bin_goes_left(&self, b: usize, missing: usize) -> bool {
        if b == missing {
            return self.default_left;
        }
        match &self.kind {
            CandidateKind::Numerical { bin } => b <= *bin,
            CandidateKind::Categorical { bins_left } => bins_left.contains(b),
            CandidateKind::Oblique(_) => {
                debug_assert!(
                    false,
                    "an oblique candidate does not split one feature's bins"
                );
                self.default_left
            }
        }
    }
}

/// Static context for split search.
#[derive(Debug)]
pub struct SplitContext<'a> {
    pub cfg: &'a TreeConfig,
    pub k: usize,
}

impl SplitContext<'_> {
    #[inline]
    fn stride(&self) -> usize {
        2 * self.k + 1
    }

    /// Parent score: [`score`], or the clamped single-output score under bounds.
    fn parent_score(&self, total: &[f64], bounds: Bounds) -> f64 {
        if self.k == 1 && !bounds.is_none() {
            bounded_score(total[0], total[1], bounds, self.cfg.l1, self.cfg.l2)
        } else {
            score(total, self.k, self.cfg.l1, self.cfg.l2)
        }
    }

    /// Gain of `left` vs `total` if the split satisfies the constraints
    /// (`c`: monotone constraint of the feature, `bounds`: the node's value range).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &self,
        left: &[f64],
        total: &[f64],
        parent_score: f64,
        right: &mut [f64],
        c: i8,
        bounds: Bounds,
    ) -> Option<f64> {
        let k = self.k;
        let cfg = self.cfg;
        for i in 0..right.len() {
            right[i] = total[i] - left[i];
        }
        let (nl, nr) = (left[2 * k], right[2 * k]);
        if nl < cfg.min_samples_leaf as f64 || nr < cfg.min_samples_leaf as f64 {
            return None;
        }
        if left[k] < cfg.min_hessian_leaf || right[k] < cfg.min_hessian_leaf {
            return None;
        }
        if k == 1 && (c != 0 || !bounds.is_none()) {
            return constrained_gain(
                (left[0], left[1]),
                (right[0], right[1]),
                parent_score,
                c,
                bounds,
                cfg.l1,
                cfg.l2,
            );
        }
        let gain = score(left, k, cfg.l1, cfg.l2) + score(right, k, cfg.l1, cfg.l2) - parent_score;
        Some(gain)
    }

    /// Best split of feature `f` given its histogram, the node totals and the
    /// range the node's value is clamped to by monotone constraints.
    pub fn best_for_feature(
        &self,
        f: usize,
        is_categorical: bool,
        hist: &[f64],
        total: &[f64],
        bounds: Bounds,
        rng: &mut Rng,
    ) -> Option<Candidate> {
        if is_categorical {
            self.best_categorical(f, hist, total, bounds, rng)
        } else {
            self.best_numerical(f, hist, total, bounds, rng)
        }
    }

    fn best_numerical(
        &self,
        f: usize,
        hist: &[f64],
        total: &[f64],
        bounds: Bounds,
        rng: &mut Rng,
    ) -> Option<Candidate> {
        if self.k == 1 && self.cfg.splitter == Splitter::Best {
            return self.best_numerical_k1(f, hist, total, bounds);
        }
        let c = self.cfg.monotone_of(f);
        let s = self.stride();
        let k = self.k;
        let nb = hist.len() / s;
        let m = nb - 1;
        let miss = &hist[m * s..(m + 1) * s];
        let has_missing = miss[2 * k] > 0.0;
        let parent = self.parent_score(total, bounds);
        let first = (0..m).find(|&b| hist[b * s + 2 * k] > 0.0)?;
        let last = (0..m).rev().find(|&b| hist[b * s + 2 * k] > 0.0)?;
        if first == last {
            return None;
        }
        let (lo, hi) = match self.cfg.splitter {
            Splitter::Best => (first, last - 1),
            Splitter::Random => {
                let t = first + rng.below(last - first);
                (t, t)
            }
        };
        let mut acc = vec![0.0; s];
        let mut with_miss = vec![0.0; s];
        let mut right = vec![0.0; s];
        for b in 0..lo {
            for i in 0..s {
                acc[i] += hist[b * s + i];
            }
        }
        let mut best: Option<Candidate> = None;
        for b in lo..=hi {
            for i in 0..s {
                acc[i] += hist[b * s + i];
            }
            if hist[b * s + 2 * k] == 0.0 && self.cfg.splitter == Splitter::Best {
                continue; // same partition as the previous non-empty bin
            }
            let mut consider = |left: &[f64], default_left: bool, best: &mut Option<Candidate>| {
                if let Some(gain) = self.eval(left, total, parent, &mut right, c, bounds)
                    && best.as_ref().is_none_or(|b| gain > b.gain)
                {
                    *best = Some(Candidate {
                        feature: f,
                        kind: CandidateKind::Numerical { bin: b },
                        default_left,
                        gain,
                    });
                }
            };
            if has_missing {
                consider(&acc, false, &mut best);
                for i in 0..s {
                    with_miss[i] = acc[i] + miss[i];
                }
                consider(&with_miss, true, &mut best);
            } else {
                // No missing values seen: send them to the larger child.
                let default_left = acc[2 * k] >= total[2 * k] - acc[2 * k];
                consider(&acc, default_left, &mut best);
            }
        }
        best
    }

    /// Allocation-free scan for a single output (the common boosting case).
    fn best_numerical_k1(
        &self,
        f: usize,
        hist: &[f64],
        total: &[f64],
        bounds: Bounds,
    ) -> Option<Candidate> {
        let cfg = self.cfg;
        let c = cfg.monotone_of(f);
        let constrained = c != 0 || !bounds.is_none();
        let (l1, l2) = (cfg.l1, cfg.l2);
        let min_leaf = cfg.min_samples_leaf as f64;
        let sc = |g: f64, h: f64| {
            let h = h + l2;
            if h > 0.0 {
                let t = soft_threshold(g, l1);
                t * t / h
            } else {
                0.0
            }
        };
        let nb = hist.len() / 3;
        let m = nb - 1;
        let (mg, mh, mc) = (hist[3 * m], hist[3 * m + 1], hist[3 * m + 2]);
        let has_missing = mc > 0.0;
        let (tg, th, tc) = (total[0], total[1], total[2]);
        let parent = if constrained {
            bounded_score(tg, th, bounds, l1, l2)
        } else {
            sc(tg, th)
        };
        let gain_of = |gl: f64, hl: f64, gr: f64, hr: f64| -> Option<f64> {
            if constrained {
                constrained_gain((gl, hl), (gr, hr), parent, c, bounds, l1, l2)
            } else {
                Some(sc(gl, hl) + sc(gr, hr) - parent)
            }
        };
        let last = (0..m).rev().find(|&b| hist[3 * b + 2] > 0.0)?;
        let (mut gl, mut hl, mut cl) = (0.0, 0.0, 0.0);
        let mut best_gain = f64::NEG_INFINITY;
        let mut best_bin = usize::MAX;
        let mut best_left = false;
        let mut seen = false;
        for b in 0..last {
            let c = hist[3 * b + 2];
            if c == 0.0 {
                continue;
            }
            gl += hist[3 * b];
            hl += hist[3 * b + 1];
            cl += c;
            seen = true;
            // Missing values to the right (or no missing values).
            let (gr, hr, cr) = (tg - gl, th - hl, tc - cl);
            if cl >= min_leaf
                && cr >= min_leaf
                && hl >= cfg.min_hessian_leaf
                && hr >= cfg.min_hessian_leaf
                && let Some(gain) = gain_of(gl, hl, gr, hr)
                && gain > best_gain
            {
                best_gain = gain;
                best_bin = b;
                best_left = if has_missing { false } else { cl >= cr };
            }
            if has_missing {
                let (g2, h2, c2) = (gl + mg, hl + mh, cl + mc);
                let (gr, hr, cr) = (tg - g2, th - h2, tc - c2);
                if c2 >= min_leaf
                    && cr >= min_leaf
                    && h2 >= cfg.min_hessian_leaf
                    && hr >= cfg.min_hessian_leaf
                    && let Some(gain) = gain_of(g2, h2, gr, hr)
                    && gain > best_gain
                {
                    best_gain = gain;
                    best_bin = b;
                    best_left = true;
                }
            }
        }
        (seen && best_bin != usize::MAX).then_some(Candidate {
            feature: f,
            kind: CandidateKind::Numerical { bin: best_bin },
            default_left: best_left,
            gain: best_gain,
        })
    }

    fn best_categorical(
        &self,
        f: usize,
        hist: &[f64],
        total: &[f64],
        bounds: Bounds,
        rng: &mut Rng,
    ) -> Option<Candidate> {
        let s = self.stride();
        let k = self.k;
        let nb = hist.len() / s;
        let m = nb - 1;
        let miss = &hist[m * s..(m + 1) * s];
        let has_missing = miss[2 * k] > 0.0;
        let parent = self.parent_score(total, bounds);
        let present: Vec<usize> = (0..m).filter(|&b| hist[b * s + 2 * k] > 0.0).collect();
        if present.len() < 2 {
            return None;
        }
        // Candidate left sets.
        let mut sets: Vec<Vec<usize>> = Vec::new();
        if present.len() <= self.cfg.max_cat_onehot {
            sets.extend(present.iter().map(|&b| vec![b]));
        } else {
            // Sort categories by smoothed gradient ratio on the most discriminative output.
            let j = (0..k)
                .max_by(|&a, &b| {
                    let spread = |j: usize| {
                        let ratios: Vec<f64> = present
                            .iter()
                            .map(|&c| hist[c * s + j] / (hist[c * s + k + j] + self.cfg.cat_smooth))
                            .collect();
                        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
                        ratios.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>()
                    };
                    spread(a).total_cmp(&spread(b)).then(b.cmp(&a))
                })
                .unwrap_or(0);
            let mut order = present.clone();
            order.sort_by(|&a, &b| {
                let ra = hist[a * s + j] / (hist[a * s + k + j] + self.cfg.cat_smooth);
                let rb = hist[b * s + j] / (hist[b * s + k + j] + self.cfg.cat_smooth);
                ra.total_cmp(&rb).then(a.cmp(&b))
            });
            match self.cfg.splitter {
                Splitter::Best => {
                    for p in 1..order.len() {
                        sets.push(order[..p].to_vec());
                    }
                }
                Splitter::Random => {
                    let p = 1 + rng.below(order.len() - 1);
                    sets.push(order[..p].to_vec());
                }
            }
        }
        if self.cfg.splitter == Splitter::Random && sets.len() > 1 {
            let i = rng.below(sets.len());
            sets = vec![sets.swap_remove(i)];
        }
        let mut left = vec![0.0; s];
        let mut right = vec![0.0; s];
        let mut best: Option<Candidate> = None;
        for set in sets {
            left.iter_mut().for_each(|x| *x = 0.0);
            for &b in &set {
                for i in 0..s {
                    left[i] += hist[b * s + i];
                }
            }
            let options: &[bool] = if has_missing {
                &[false, true]
            } else {
                &[false]
            };
            for &missing_left in options {
                let mut l = left.clone();
                if missing_left {
                    for i in 0..s {
                        l[i] += miss[i];
                    }
                }
                let default_left = if has_missing {
                    missing_left
                } else {
                    l[2 * k] >= total[2 * k] - l[2 * k]
                };
                if let Some(gain) = self.eval(&l, total, parent, &mut right, 0, bounds)
                    && best.as_ref().is_none_or(|c| gain > c.gain)
                {
                    let mut bins_left = Bitset::with_capacity(nb);
                    for &b in &set {
                        bins_left.insert(b);
                    }
                    best = Some(Candidate {
                        feature: f,
                        kind: CandidateKind::Categorical { bins_left },
                        default_left,
                        gain,
                    });
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numerical_split_separates_targets() {
        // 4 value bins + missing; k = 1; g = -y, h = 1.
        // y: bin0 -> 0, bin1 -> 0, bin2 -> 10, bin3 -> 10.
        let hist = [
            0.0, 1.0, 1.0, 0.0, 1.0, 1.0, -10.0, 1.0, 1.0, -10.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        ];
        let total = [-20.0, 4.0, 4.0];
        let cfg = TreeConfig::default();
        let ctx = SplitContext { cfg: &cfg, k: 1 };
        let c = ctx
            .best_for_feature(0, false, &hist, &total, Bounds::NONE, &mut Rng::new(0))
            .unwrap();
        assert_eq!(c.kind, CandidateKind::Numerical { bin: 1 });
        assert!((c.gain - 100.0).abs() < 1e-9);
    }
}
