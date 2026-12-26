//! Shared machinery of generalized random forests (Athey, Tibshirani & Wager,
//! *Generalized random forests*, Annals of Statistics 2019), used by causal and
//! survival forests.
//!
//! * Every tree is grown on a subsample drawn without replacement
//!   (`sample_fraction` of the rows). With `ci_group_size = ℓ > 1`, trees come in
//!   groups of `ℓ` whose subsamples are drawn from one half-sample of the data
//!   (the "little bags" of Sexton & Laake 2009), so that the spread of the group
//!   means estimates the variance of a prediction ([`little_bags_variance`]).
//! * Honest trees (Wager & Athey 2018): the subsample is split in two; the first
//!   part (`honest_fraction` of it) chooses the splits, the second fills the
//!   leaves. Leaves that no estimation row reaches are pruned away (the split
//!   above them is removed, the sibling taking over the region).
//! * Splits are chosen on the binned features by a [`Criterion`], from
//!   statistics that may depend on the node (a causal forest relabels the rows
//!   of every node, a survival forest scores log-rank statistics on the node's
//!   event times). Numerical features try every threshold, with missing values
//!   sent to either side; categories are sorted by the criterion's key.
//! * The forest weight of training row `i` at a point `x` is
//!   `α_i(x) = (1/B) Σ_b ω_i 1{i ∈ L_b(x)} / Σ_{j ∈ L_b(x)} ω_j` over the
//!   estimation rows of the leaves `L_b(x)` that `x` reaches.

use crate::binning::{BinnedMatrix, FeatureBins};
use crate::distribution::special::norm_cdf;
use crate::rng::Rng;
use crate::tree::learner::to_split;
use crate::tree::split::{Candidate, CandidateKind};
use crate::tree::{Bitset, Node, Tree};

/// A split criterion computed from per-bin statistics.
///
/// Statistics are vectors of [`Criterion::width`] values with the number of
/// rows first: a node's histogram holds one vector per bin, summed over its rows.
pub(crate) trait Criterion: Sync {
    /// Statistics of the node, computed before its histograms.
    type State;
    /// Length of a statistics vector (the row count first).
    fn width(&self) -> usize;
    /// State of the node holding `rows`, `None` when it must not be split.
    fn state(&self, rows: &[u32]) -> Option<Self::State>;
    /// Add row `row` to a statistics vector.
    fn add(&self, state: &Self::State, row: usize, slot: &mut [f64]);
    /// Gain of the split into `left` and `right`, `None` when it breaks a
    /// constraint (too few rows, events, treated or control rows...).
    fn gain(&self, state: &Self::State, left: &[f64], right: &[f64]) -> Option<f64>;
    /// Key sorting the categories of a categorical feature.
    fn key(&self, state: &Self::State, slot: &[f64]) -> f64;
}

/// What a tree is grown from.
pub(crate) struct Growth<'a> {
    pub bins: &'a BinnedMatrix,
    pub features: &'a [FeatureBins],
    /// Minimum number of rows in a child (nodes smaller than twice this stay
    /// leaves).
    pub min_samples_leaf: usize,
    /// Candidate features per node (resolved count).
    pub max_features: usize,
}

/// Estimation rows of every leaf of a tree (CSR layout): leaf `l` holds
/// `rows[offsets[l]..offsets[l + 1]]`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LeafRows {
    pub offsets: Vec<u32>,
    pub rows: Vec<u32>,
}

impl LeafRows {
    /// Group `(leaf, row)` pairs by leaf.
    pub fn new(n_leaves: usize, pairs: &[(usize, u32)]) -> Self {
        let mut offsets = vec![0u32; n_leaves + 1];
        for &(l, _) in pairs {
            offsets[l + 1] += 1;
        }
        for l in 0..n_leaves {
            offsets[l + 1] += offsets[l];
        }
        let mut next: Vec<u32> = offsets.clone();
        let mut rows = vec![0u32; pairs.len()];
        for &(l, r) in pairs {
            rows[next[l] as usize] = r;
            next[l] += 1;
        }
        Self { offsets, rows }
    }

    /// Rows of leaf `l`.
    pub fn leaf(&self, l: usize) -> &[u32] {
        &self.rows[self.offsets[l] as usize..self.offsets[l + 1] as usize]
    }

    /// Number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
}

/// How the trees draw their rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sampling {
    pub sample_fraction: f64,
    pub ci_group_size: usize,
    /// Share of the subsample that chooses the splits (honest trees), `None`
    /// to use the whole subsample for both.
    pub honest_fraction: Option<f64>,
}

impl Sampling {
    /// Rows of one tree, from the seeds of its group and its own: the rows that
    /// choose the splits and the rows that fill the leaves.
    pub fn tree_rows(&self, n: usize, group_seed: u64, tree_seed: u64) -> (Vec<u32>, Vec<u32>) {
        let pool: Vec<usize> = if self.ci_group_size > 1 {
            Rng::new(group_seed).sample_indices(n, n / 2)
        } else {
            (0..n).collect()
        };
        let m = ((n as f64) * self.sample_fraction).round() as usize;
        let m = m.clamp(1, pool.len().max(1));
        let mut rng = Rng::new(tree_seed);
        let mut rows: Vec<u32> = rng
            .sample_indices(pool.len(), m)
            .into_iter()
            .map(|i| pool[i] as u32)
            .collect();
        match self.honest_fraction {
            Some(f) => {
                let k = ((rows.len() as f64) * f).round() as usize;
                let k = k.clamp(1, rows.len().saturating_sub(1).max(1));
                let est = rows.split_off(k);
                (rows, est)
            }
            None => (rows.clone(), rows),
        }
    }
}

/// Seeds of the groups and of the trees (`n_trees` a multiple of the group size).
pub(crate) fn seeds(seed: u64, n_trees: usize, group: usize) -> (Vec<u64>, Vec<u64>) {
    let mut master = Rng::new(seed);
    let groups = (0..n_trees.div_ceil(group.max(1)))
        .map(|_| master.next_u64())
        .collect();
    let trees = (0..n_trees).map(|_| master.next_u64()).collect();
    (groups, trees)
}

/// Membership of the training rows in the subsample of each tree: bit `b` of
/// `bits[row * words + b / 64]` is set when tree `b` used the row.
pub(crate) struct InSample {
    bits: Vec<u64>,
    words: usize,
}

impl InSample {
    pub fn new(n: usize, n_trees: usize, rows_of: impl Fn(usize) -> Vec<u32>) -> Self {
        let words = n_trees.div_ceil(64).max(1);
        let mut bits = vec![0u64; n * words];
        for b in 0..n_trees {
            for r in rows_of(b) {
                bits[r as usize * words + b / 64] |= 1 << (b % 64);
            }
        }
        Self { bits, words }
    }

    #[inline]
    pub fn contains(&self, row: usize, tree: usize) -> bool {
        self.bits[row * self.words + tree / 64] >> (tree % 64) & 1 == 1
    }
}

fn leaf_node(n: usize) -> Node {
    Node {
        split: None,
        left: 0,
        right: 0,
        leaf: 0,
        n_samples: n as u32,
        weight: n as f64,
        gain: 0.0,
    }
}

/// Which bins go left in a candidate found by [`best_split`].
enum Left {
    Below(usize),
    Prefix(Vec<usize>),
}

/// Best split of the node holding `rows`, if any has a positive gain.
fn best_split<C: Criterion>(
    g: &Growth<'_>,
    crit: &C,
    state: &C::State,
    rows: &[u32],
    rng: &mut Rng,
) -> Option<Candidate> {
    let w = crit.width();
    let features = rng.sample_indices(g.features.len(), g.max_features);
    let mut best: Option<(f64, usize, Left, bool)> = None;
    let mut left = vec![0.0; w];
    let mut l = vec![0.0; w];
    let mut r = vec![0.0; w];
    for f in features {
        let fb = &g.features[f];
        let nb = fb.n_bins();
        let miss = nb - 1;
        let mut hist = vec![0.0; nb * w];
        for &row in rows {
            let b = g.bins.get(row as usize, f);
            crit.add(state, row as usize, &mut hist[b * w..(b + 1) * w]);
        }
        let mut total = vec![0.0; w];
        for b in 0..nb {
            for (t, v) in total.iter_mut().zip(&hist[b * w..(b + 1) * w]) {
                *t += v;
            }
        }
        let missing = &hist[miss * w..];
        let has_missing = missing[0] > 0.0;
        let order: Vec<usize> = match fb {
            FeatureBins::Numerical { .. } => (0..miss).collect(),
            FeatureBins::Categorical { .. } => {
                let mut o: Vec<(f64, usize)> = (0..miss)
                    .filter(|&b| hist[b * w] > 0.0)
                    .map(|b| (crit.key(state, &hist[b * w..(b + 1) * w]), b))
                    .collect();
                o.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                o.into_iter().map(|(_, b)| b).collect()
            }
        };
        left.iter_mut().for_each(|v| *v = 0.0);
        for (pos, &b) in order.iter().enumerate().take(order.len().saturating_sub(1)) {
            let slot = &hist[b * w..(b + 1) * w];
            for (a, v) in left.iter_mut().zip(slot) {
                *a += v;
            }
            if slot[0] == 0.0 {
                continue; // same partition as the previous threshold
            }
            for missing_left in [false, true] {
                if missing_left && !has_missing {
                    continue;
                }
                for j in 0..w {
                    let lj = left[j] + if missing_left { missing[j] } else { 0.0 };
                    l[j] = lj;
                    r[j] = total[j] - lj;
                }
                if l[0] < g.min_samples_leaf as f64 || r[0] < g.min_samples_leaf as f64 {
                    continue;
                }
                let Some(gain) = crit.gain(state, &l, &r) else {
                    continue;
                };
                if gain.is_finite() && gain > 0.0 && best.as_ref().is_none_or(|bb| gain > bb.0) {
                    let side = match fb {
                        FeatureBins::Numerical { .. } => Left::Below(b),
                        FeatureBins::Categorical { .. } => Left::Prefix(order[..=pos].to_vec()),
                    };
                    // Without missing training values, unseen missing values
                    // follow the larger child.
                    let default_left = if has_missing {
                        missing_left
                    } else {
                        l[0] >= r[0]
                    };
                    best = Some((gain, f, side, default_left));
                }
            }
        }
    }
    let (gain, feature, side, default_left) = best?;
    let kind = match side {
        Left::Below(bin) => CandidateKind::Numerical { bin },
        Left::Prefix(bins) => {
            let mut set = Bitset::with_capacity(g.features[feature].n_bins());
            bins.into_iter().for_each(|b| set.insert(b));
            CandidateKind::Categorical { bins_left: set }
        }
    };
    Some(Candidate {
        feature,
        kind,
        default_left,
        gain,
    })
}

/// Grow one tree on `split_rows`, fill its leaves with `est_rows` and prune the
/// leaves that none of them reaches. Returns the tree (leaf values unset) and
/// the estimation rows of each leaf, or `None` when no estimation row is left.
pub(crate) fn grow<C: Criterion>(
    g: &Growth<'_>,
    crit: &C,
    split_rows: Vec<u32>,
    est_rows: &[u32],
    rng: &mut Rng,
) -> Option<(Tree, LeafRows)> {
    let mut nodes = vec![leaf_node(split_rows.len())];
    let mut stack = vec![(0usize, split_rows)];
    while let Some((id, rows)) = stack.pop() {
        if rows.len() < 2 * g.min_samples_leaf.max(1) {
            continue;
        }
        let Some(state) = crit.state(&rows) else {
            continue;
        };
        let Some(best) = best_split(g, crit, &state, &rows, rng) else {
            continue;
        };
        let split = to_split(&best, &g.features[best.feature]);
        let (l, r): (Vec<u32>, Vec<u32>) = rows
            .iter()
            .partition(|&&row| split.goes_left_binned(g.bins, row as usize));
        if l.is_empty() || r.is_empty() {
            continue;
        }
        let (li, ri) = (nodes.len(), nodes.len() + 1);
        nodes.push(leaf_node(l.len()));
        nodes.push(leaf_node(r.len()));
        nodes[id].split = Some(split);
        nodes[id].left = li as u32;
        nodes[id].right = ri as u32;
        nodes[id].gain = best.gain;
        stack.push((ri, r));
        stack.push((li, l));
    }
    prune_empty(&mut nodes, g.bins, est_rows);
    compact(&nodes, g.bins, est_rows)
}

/// Node reached by binned row `row` from the root.
fn route(nodes: &[Node], bins: &BinnedMatrix, row: usize) -> usize {
    let mut i = 0usize;
    while let Some(s) = &nodes[i].split {
        i = if s.goes_left_binned(bins, row) {
            nodes[i].left
        } else {
            nodes[i].right
        } as usize;
    }
    i
}

/// Remove, one at a time, the splits that isolate a leaf no estimation row
/// reaches: the parent takes the place of the leaf's sibling subtree.
fn prune_empty(nodes: &mut [Node], bins: &BinnedMatrix, est_rows: &[u32]) {
    loop {
        let mut count = vec![0usize; nodes.len()];
        est_rows
            .iter()
            .for_each(|&r| count[route(nodes, bins, r as usize)] += 1);
        let mut parent = vec![usize::MAX; nodes.len()];
        let mut stack = vec![0usize];
        let mut empty = Vec::new();
        while let Some(i) = stack.pop() {
            match &nodes[i].split {
                Some(_) => {
                    for c in [nodes[i].left as usize, nodes[i].right as usize] {
                        parent[c] = i;
                        stack.push(c);
                    }
                }
                None if count[i] == 0 && i != 0 => empty.push(i),
                None => {}
            }
        }
        if empty.is_empty() {
            return;
        }
        let mut changed = vec![false; nodes.len()];
        for leaf in empty {
            let p = parent[leaf];
            let sibling = if nodes[p].left as usize == leaf {
                nodes[p].right
            } else {
                nodes[p].left
            } as usize;
            if changed[p] || changed[sibling] {
                continue; // revisited in the next pass
            }
            nodes[p] = nodes[sibling].clone();
            changed[p] = true;
        }
    }
}

/// Copy of the reachable nodes (leaves numbered depth-first) and the estimation
/// rows of every leaf.
fn compact(nodes: &[Node], bins: &BinnedMatrix, est_rows: &[u32]) -> Option<(Tree, LeafRows)> {
    let mut out: Vec<Node> = Vec::new();
    let mut new_id = vec![usize::MAX; nodes.len()];
    let mut stack = vec![0usize];
    let mut order = Vec::new();
    while let Some(i) = stack.pop() {
        new_id[i] = order.len();
        order.push(i);
        if nodes[i].split.is_some() {
            stack.push(nodes[i].right as usize);
            stack.push(nodes[i].left as usize);
        }
    }
    let mut n_leaves = 0u32;
    for &i in &order {
        let mut node = nodes[i].clone();
        if node.split.is_some() {
            node.left = new_id[node.left as usize] as u32;
            node.right = new_id[node.right as usize] as u32;
        } else {
            node.leaf = n_leaves;
            n_leaves += 1;
        }
        out.push(node);
    }
    let tree = Tree {
        nodes: out,
        leaf_values: Vec::new(),
        n_outputs: 0,
    };
    let pairs: Vec<(usize, u32)> = est_rows
        .iter()
        .map(|&r| (tree.leaf_index_binned(bins, r as usize), r))
        .collect();
    if pairs.is_empty() {
        return None;
    }
    let rows = LeafRows::new(n_leaves as usize, &pairs);
    Some((tree, rows))
}

/// Variance of a forest average from the per-tree values `psi` (trees in
/// consecutive groups of `group`): the spread of the group means minus the share
/// of it due to the trees of a group (Athey, Tibshirani & Wager 2019, section
/// 4), kept non-negative by [`debias`]. NaN with groups of one tree.
pub(crate) fn little_bags_variance(psi: &[f64], group: usize) -> f64 {
    if group < 2 || psi.len() < 2 * group {
        return f64::NAN;
    }
    let n_groups = psi.len() / group;
    let used = n_groups * group;
    let mean = psi[..used].iter().sum::<f64>() / used as f64;
    let mut between = 0.0;
    let mut within = 0.0;
    for chunk in psi[..used].chunks(group) {
        let m = chunk.iter().sum::<f64>() / group as f64;
        between += (m - mean).powi(2);
        within += chunk.iter().map(|v| (v - m).powi(2)).sum::<f64>();
    }
    between /= n_groups as f64;
    within /= (n_groups * (group - 1)) as f64;
    debias(between, within / group as f64, n_groups)
}

/// `between - noise`, replaced by its posterior mean under a flat prior on
/// `[0, ∞)` (a normal likelihood with the standard error of a variance over
/// `n_groups` groups), so that small or negative differences stay positive.
pub(crate) fn debias(between: f64, noise: f64, n_groups: usize) -> f64 {
    let estimate = between - noise;
    let se = between.max(noise) * (2.0 / n_groups as f64).sqrt();
    if se.is_nan() || se <= 0.0 {
        return estimate.max(0.0);
    }
    let ratio = estimate / se;
    let tail = norm_cdf(ratio);
    if tail <= 0.0 {
        return 0.0;
    }
    let density = (-0.5 * ratio * ratio).exp() / (2.0 * std::f64::consts::PI).sqrt();
    estimate + se * density / tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_rows_group_pairs_by_leaf() {
        let rows = LeafRows::new(3, &[(2, 7), (0, 1), (2, 3), (0, 5)]);
        assert_eq!(rows.leaf(0), &[1, 5]);
        assert!(rows.leaf(1).is_empty());
        assert_eq!(rows.leaf(2), &[7, 3]);
        assert_eq!(rows.n_leaves(), 3);
    }

    #[test]
    fn subsamples_are_honest_and_stay_in_their_half_sample() {
        let s = Sampling {
            sample_fraction: 0.4,
            ci_group_size: 2,
            honest_fraction: Some(0.5),
        };
        let n = 1000;
        let (a_split, a_est) = s.tree_rows(n, 11, 1);
        let (b_split, b_est) = s.tree_rows(n, 11, 2);
        assert_eq!(a_split.len() + a_est.len(), 400);
        assert_eq!(a_split.len(), 200);
        let mut all: Vec<u32> = a_split.iter().chain(&a_est).copied().collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 400, "split and estimation rows are disjoint");
        // Both trees of the group draw from the same half-sample.
        let half: std::collections::HashSet<usize> =
            Rng::new(11).sample_indices(n, n / 2).into_iter().collect();
        for r in a_split.iter().chain(&a_est).chain(&b_split).chain(&b_est) {
            assert!(half.contains(&(*r as usize)));
        }
        let plain = Sampling {
            honest_fraction: None,
            ci_group_size: 1,
            ..s
        };
        let (x, y) = plain.tree_rows(n, 0, 3);
        assert_eq!(x, y);
    }

    #[test]
    fn little_bags_variance_matches_its_definition() {
        // Two groups of two trees: means 1.5 and 3.5 around 2.5.
        let v = little_bags_variance(&[1.0, 2.0, 3.0, 4.0], 2);
        let between: f64 = 1.0; // ((1.5-2.5)^2 + (3.5-2.5)^2) / 2
        let within: f64 = 0.5; // (0.25 * 4) / (2 * 1)
        let raw = between - within / 2.0;
        assert!(v >= raw && v < raw + 0.5, "{v}");
        assert!(little_bags_variance(&[1.0, 2.0, 3.0], 1).is_nan());
        // A clearly positive difference is barely moved by the correction.
        assert!((debias(10.0, 1.0, 1000) - 9.0).abs() < 1e-6);
        // A negative one becomes a small positive value.
        let small = debias(1.0, 2.0, 50);
        assert!(small > 0.0 && small < 1.0, "{small}");
    }
}
