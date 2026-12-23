//! CatBoost's ordered boosting (Prokhorenkova et al., *CatBoost: unbiased boosting
//! with categorical features*, NeurIPS 2018).
//!
//! Plain boosting computes the gradient of every row from a model that was fitted
//! on that very row, so the gradients used to choose splits are biased towards
//! the training data (*prediction shift*). Ordered boosting draws random
//! permutations of the rows and, for each, keeps *supporting models* `A_j` fitted
//! only on the first `2^j` rows of the permutation. The row at position `p ≥ 1`
//! takes its gradient from `A_{⌊log2 p⌋}`, which never saw it (position 0 from the
//! base score), and the tree structure is chosen on these gradients. Every
//! iteration then updates each `A_j` with the new structure: leaf values are
//! Newton steps over the gradients of its own prefix, applied to the rows it
//! serves (positions below `2^{j+1}`), so a permutation costs about `4 n` stored
//! scores and `6 n` gradient evaluations per iteration. The final model's leaf
//! values come, as in CatBoost, from ordinary gradients of all rows.

use crate::objective::Loss;
use crate::rng::Rng;
use crate::tree::split;

/// One permutation and its supporting models.
struct Permutation {
    /// `order[p]` is the row at position `p`.
    order: Vec<u32>,
    /// Targets and weights in position order.
    y: Vec<f64>,
    w: Option<Vec<f64>>,
    /// `levels[j]`: scores of `A_j` at positions `0..min(2^{j+1}, n)`, `k` per row.
    levels: Vec<Vec<f64>>,
}

/// Supporting models of every permutation.
pub(crate) struct OrderedState {
    k: usize,
    tw: usize,
    base: Vec<f64>,
    perms: Vec<Permutation>,
}

impl OrderedState {
    /// `n_permutations` random permutations of the `n` rows, every supporting model
    /// starting at `base` (the initial score, `k` values).
    pub fn new(
        y: &[f64],
        w: Option<&[f64]>,
        base: &[f64],
        tw: usize,
        n_permutations: usize,
        rng: &mut Rng,
    ) -> Self {
        let k = base.len();
        let n = y.len() / tw;
        let n_levels = if n <= 1 {
            0
        } else {
            (usize::BITS - (n - 1).leading_zeros()) as usize
        };
        let perms = (0..n_permutations)
            .map(|_| {
                let mut order: Vec<u32> = (0..n as u32).collect();
                rng.shuffle(&mut order);
                let y = order
                    .iter()
                    .flat_map(|&r| y[r as usize * tw..(r as usize + 1) * tw].iter().copied())
                    .collect();
                let w = w.map(|w| order.iter().map(|&r| w[r as usize]).collect());
                let levels = (0..n_levels)
                    .map(|j| {
                        let len = (1usize << (j + 1)).min(n);
                        (0..len).flat_map(|_| base.iter().copied()).collect()
                    })
                    .collect();
                Permutation {
                    order,
                    y,
                    w,
                    levels,
                }
            })
            .collect();
        Self {
            k,
            tw,
            base: base.to_vec(),
            perms,
        }
    }

    /// Number of permutations.
    pub fn len(&self) -> usize {
        self.perms.len()
    }

    /// Ordered gradients and hessians (row order) from permutation `r`.
    pub fn gradients(&self, r: usize, loss: Loss, grad: &mut [f64], hess: &mut [f64]) {
        let k = self.k;
        let perm = &self.perms[r];
        let n = perm.order.len();
        let mut scores = Vec::with_capacity(n * k);
        scores.extend_from_slice(&self.base);
        for p in 1..n {
            let j = (usize::BITS - 1 - p.leading_zeros()) as usize;
            scores.extend_from_slice(&perm.levels[j][p * k..(p + 1) * k]);
        }
        let (mut g, mut h) = (vec![0.0; n * k], vec![0.0; n * k]);
        loss.gradients(&perm.y, &scores, perm.w.as_deref(), &mut g, &mut h);
        for (p, &row) in perm.order.iter().enumerate() {
            let row = row as usize;
            grad[row * k..(row + 1) * k].copy_from_slice(&g[p * k..(p + 1) * k]);
            hess[row * k..(row + 1) * k].copy_from_slice(&h[p * k..(p + 1) * k]);
        }
    }

    /// Add the tree `leaf_of` (leaf of every row, `n_leaves` leaves) to every
    /// supporting model, with Newton leaf values over each model's prefix.
    pub fn update(
        &mut self,
        loss: Loss,
        leaf_of: &[u32],
        n_leaves: usize,
        l1: f64,
        l2: f64,
        learning_rate: f64,
    ) {
        let (k, tw) = (self.k, self.tw);
        for perm in &mut self.perms {
            for (j, level) in perm.levels.iter_mut().enumerate() {
                let m = 1usize << j;
                let (mut g, mut h) = (vec![0.0; m * k], vec![0.0; m * k]);
                loss.gradients(
                    &perm.y[..m * tw],
                    &level[..m * k],
                    perm.w.as_ref().map(|w| &w[..m]),
                    &mut g,
                    &mut h,
                );
                // Entries [G_1..G_k, H_1..H_k, count] per leaf.
                let width = 2 * k + 1;
                let mut acc = vec![0.0; n_leaves * width];
                for p in 0..m {
                    let leaf = leaf_of[perm.order[p] as usize] as usize;
                    let e = &mut acc[leaf * width..(leaf + 1) * width];
                    for c in 0..k {
                        e[c] += g[p * k + c];
                        e[k + c] += h[p * k + c];
                    }
                    e[2 * k] += 1.0;
                }
                let mut values = vec![0.0; n_leaves * k];
                for (leaf, e) in acc.chunks(width).enumerate() {
                    split::leaf_values(e, k, l1, l2, &mut values[leaf * k..(leaf + 1) * k]);
                }
                for (p, s) in level.chunks_mut(k).enumerate() {
                    let leaf = leaf_of[perm.order[p] as usize] as usize;
                    for c in 0..k {
                        s[c] += learning_rate * values[leaf * k + c];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supporting_models_never_see_the_rows_they_score() {
        // Squared error, one leaf, base 0: A_j is lr * mean(y of the first 2^j rows
        // of the permutation) after one update, and the ordered "prediction" of a
        // row at position p uses only rows before it.
        let n = 37;
        let y: Vec<f64> = (0..n).map(|i| (i * i % 11) as f64).collect();
        let mut rng = Rng::new(2);
        let mut st = OrderedState::new(&y, None, &[0.0], 1, 1, &mut rng);
        st.update(Loss::SquaredError, &vec![0; n], 1, 0.0, 0.0, 1.0);
        let (mut g, mut h) = (vec![0.0; n], vec![0.0; n]);
        st.gradients(0, Loss::SquaredError, &mut g, &mut h);
        let order = &st.perms[0].order;
        for p in 0..n {
            let row = order[p] as usize;
            let pred = if p == 0 {
                0.0
            } else {
                let m = 1usize << (usize::BITS - 1 - p.leading_zeros());
                assert!(m <= p);
                (0..m).map(|q| y[order[q] as usize]).sum::<f64>() / m as f64
            };
            // Squared error gradient: f - y.
            assert!((g[row] - (pred - y[row])).abs() < 1e-12, "position {p}");
            assert_eq!(h[row], 1.0);
        }
    }
}
