//! Exact SHAP values of tree models (path-dependent TreeSHAP).
//!
//! Lundberg, Erion & Lee, *Consistent individualized feature attribution for tree
//! ensembles* (2018), Algorithm 2: polynomial-time exact Shapley values of
//! `f(S) = E[f(x) | x_S]` where the conditional expectation follows the tree's
//! training covers (number of training samples per node). For every row the
//! attributions plus the expected value add up to the tree's output.

use super::model::{Split, Tree, TreeModel};
use crate::data::Dataset;

/// One element of the TreeSHAP feature path.
#[derive(Debug, Clone, Copy, Default)]
struct PathElement {
    /// Model feature, `usize::MAX` for the root placeholder.
    feature: usize,
    zero_fraction: f64,
    one_fraction: f64,
    pweight: f64,
}

/// A tree in the uniform shape TreeSHAP walks: standard trees are used as they are,
/// oblivious trees are expanded into full binary trees.
#[derive(Debug)]
struct ShapNode<'a> {
    split: Option<&'a Split>,
    left: usize,
    right: usize,
    /// Training samples that reached the node.
    cover: f64,
    leaf: usize,
}

fn nodes_of(tree: &TreeModel) -> Vec<ShapNode<'_>> {
    match tree {
        TreeModel::Standard(t) => standard_nodes(t),
        TreeModel::Oblivious(t) => {
            let depth = t.splits.len();
            let mut nodes = Vec::with_capacity((2 << depth) - 1);
            // Leaf index bit `d` is 1 when going right at level `d`.
            fn rec<'a>(
                t: &'a super::model::ObliviousTree,
                d: usize,
                prefix: usize,
                nodes: &mut Vec<ShapNode<'a>>,
            ) -> usize {
                let id = nodes.len();
                let depth = t.splits.len();
                let cover: f64 = (0..1usize << (depth - d))
                    .map(|m| f64::from(t.leaf_counts[prefix | (m << d)]))
                    .sum();
                nodes.push(ShapNode {
                    split: None,
                    left: 0,
                    right: 0,
                    cover,
                    leaf: prefix,
                });
                if d < depth {
                    let l = rec(t, d + 1, prefix, nodes);
                    let r = rec(t, d + 1, prefix | (1 << d), nodes);
                    nodes[id].split = Some(&t.splits[d]);
                    nodes[id].left = l;
                    nodes[id].right = r;
                }
                id
            }
            rec(t, 0, 0, &mut nodes);
            nodes
        }
    }
}

fn standard_nodes(t: &Tree) -> Vec<ShapNode<'_>> {
    t.nodes
        .iter()
        .map(|n| ShapNode {
            split: n.split.as_ref(),
            left: n.left as usize,
            right: n.right as usize,
            cover: f64::from(n.n_samples),
            leaf: n.leaf as usize,
        })
        .collect()
}

fn max_depth(nodes: &[ShapNode<'_>], i: usize) -> usize {
    match nodes[i].split {
        None => 0,
        Some(_) => 1 + max_depth(nodes, nodes[i].left).max(max_depth(nodes, nodes[i].right)),
    }
}

/// Cover-weighted mean of the leaf values (the tree's expected output).
fn expected_value(nodes: &[ShapNode<'_>], tree: &TreeModel, out: &mut [f64]) {
    fn rec(nodes: &[ShapNode<'_>], tree: &TreeModel, i: usize, w: f64, out: &mut [f64]) {
        let n = &nodes[i];
        match n.split {
            None => {
                for (o, v) in out.iter_mut().zip(tree.leaf_value(n.leaf)) {
                    *o += w * v;
                }
            }
            Some(_) => {
                let (l, r) = (&nodes[n.left], &nodes[n.right]);
                let (fl, fr) = child_fractions(n, l, r);
                rec(nodes, tree, n.left, w * fl, out);
                rec(nodes, tree, n.right, w * fr, out);
            }
        }
    }
    rec(nodes, tree, 0, 1.0, out);
}

/// Fractions of a node's cover going left and right (halves when covers are missing).
fn child_fractions(n: &ShapNode<'_>, l: &ShapNode<'_>, r: &ShapNode<'_>) -> (f64, f64) {
    let total = l.cover + r.cover;
    if n.cover > 0.0 && total > 0.0 {
        (l.cover / total, r.cover / total)
    } else {
        (0.5, 0.5)
    }
}

fn extend(path: &mut [PathElement], depth: usize, zero: f64, one: f64, feature: usize) {
    path[depth] = PathElement {
        feature,
        zero_fraction: zero,
        one_fraction: one,
        pweight: if depth == 0 { 1.0 } else { 0.0 },
    };
    let d1 = (depth + 1) as f64;
    for i in (0..depth).rev() {
        path[i + 1].pweight += one * path[i].pweight * (i + 1) as f64 / d1;
        path[i].pweight = zero * path[i].pweight * (depth - i) as f64 / d1;
    }
}

fn unwind(path: &mut [PathElement], depth: usize, index: usize) {
    let one = path[index].one_fraction;
    let zero = path[index].zero_fraction;
    let d1 = (depth + 1) as f64;
    let mut next_one = path[depth].pweight;
    for i in (0..depth).rev() {
        if one != 0.0 {
            let tmp = path[i].pweight;
            path[i].pweight = next_one * d1 / ((i + 1) as f64 * one);
            next_one = tmp - path[i].pweight * zero * (depth - i) as f64 / d1;
        } else {
            path[i].pweight = path[i].pweight * d1 / (zero * (depth - i) as f64);
        }
    }
    for i in index..depth {
        path[i].feature = path[i + 1].feature;
        path[i].zero_fraction = path[i + 1].zero_fraction;
        path[i].one_fraction = path[i + 1].one_fraction;
    }
}

fn unwound_sum(path: &[PathElement], depth: usize, index: usize) -> f64 {
    let one = path[index].one_fraction;
    let zero = path[index].zero_fraction;
    let d1 = (depth + 1) as f64;
    let mut next_one = path[depth].pweight;
    let mut total = 0.0;
    for i in (0..depth).rev() {
        if one != 0.0 {
            let tmp = next_one * d1 / ((i + 1) as f64 * one);
            total += tmp;
            next_one = path[i].pweight - tmp * zero * (depth - i) as f64 / d1;
        } else if zero != 0.0 {
            total += path[i].pweight / zero * d1 / (depth - i) as f64;
        }
    }
    total
}

struct Walk<'a, 'd> {
    nodes: &'a [ShapNode<'a>],
    tree: &'a TreeModel,
    ds: &'a Dataset<'d>,
    row: usize,
    k: usize,
    /// Model feature -> output column (lets derived columns add to their source).
    feature_map: Option<&'a [usize]>,
    scale: f64,
    /// Interaction conditioning (Lundberg et al. 2018, Sec. 4.2): `1` keeps the
    /// column `cond_col` always present, `-1` always absent, `0` none.
    condition: i8,
    cond_col: usize,
}

impl Walk<'_, '_> {
    #[inline]
    fn col(&self, feature: usize) -> usize {
        self.feature_map.map_or(feature, |m| m[feature])
    }

    /// `path` holds the parent's path in `path[..=depth]`; this call works in the
    /// region after it, so the parent's copy is never modified.
    #[allow(clippy::too_many_arguments)]
    fn recurse(
        &self,
        i: usize,
        phi: &mut [f64],
        path: &mut [PathElement],
        depth: usize,
        zero: f64,
        one: f64,
        feature: usize,
        cond_fraction: f64,
    ) {
        // A branch that no coalition reaches (no training samples and not on the
        // row's path) has weight zero everywhere, and would divide 0 by 0 when
        // unwound: skip it.
        if (zero == 0.0 && one == 0.0) || cond_fraction == 0.0 {
            return;
        }
        let (parent, own) = path.split_at_mut(depth + 1);
        own[..=depth].copy_from_slice(parent);
        let path = own;
        // A conditioned feature never joins the path (callers compensate depth).
        let conditioned =
            self.condition != 0 && feature != usize::MAX && self.col(feature) == self.cond_col;
        if !conditioned {
            extend(path, depth, zero, one, feature);
        }
        let node = &self.nodes[i];
        let Some(split) = node.split else {
            let values = self.tree.leaf_value(node.leaf);
            for p in 1..=depth {
                let w = unwound_sum(path, depth, p);
                let el = path[p];
                let col = self.col(el.feature);
                let c = w * (el.one_fraction - el.zero_fraction) * self.scale * cond_fraction;
                for (j, v) in values.iter().enumerate().take(self.k) {
                    phi[col * self.k + j] += c * v;
                }
            }
            return;
        };
        let f = split.feature as usize;
        let goes_left = split.goes_left(self.ds.column(f), self.row);
        let (hot, cold) = if goes_left {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        let (fl, fr) = child_fractions(node, &self.nodes[node.left], &self.nodes[node.right]);
        let (hot_zero, cold_zero) = if goes_left { (fl, fr) } else { (fr, fl) };
        let mut incoming_zero = 1.0;
        let mut incoming_one = 1.0;
        // `depth + 1` is the children's depth; a conditioned split adds no element.
        let mut next = depth + 1;
        if let Some(p) = (1..=depth).find(|&p| path[p].feature == f) {
            incoming_zero = path[p].zero_fraction;
            incoming_one = path[p].one_fraction;
            unwind(path, depth, p);
            next -= 1;
        }
        let (mut hot_cond, mut cold_cond) = (cond_fraction, cond_fraction);
        if self.condition != 0 && self.col(f) == self.cond_col {
            if self.condition > 0 {
                cold_cond = 0.0;
            } else {
                hot_cond *= hot_zero;
                cold_cond *= cold_zero;
            }
            next -= 1;
        }
        self.recurse(
            hot,
            phi,
            path,
            next,
            hot_zero * incoming_zero,
            incoming_one,
            f,
            hot_cond,
        );
        self.recurse(
            cold,
            phi,
            path,
            next,
            cold_zero * incoming_zero,
            0.0,
            f,
            cold_cond,
        );
    }
}

/// Reusable path buffer for [`TreeExplainer::explain`].
#[derive(Debug, Default)]
pub struct ShapScratch(Vec<PathElement>);

/// TreeSHAP for one tree: precomputed node covers, depth and expected value.
#[derive(Debug)]
pub struct TreeExplainer<'a> {
    tree: &'a TreeModel,
    nodes: Vec<ShapNode<'a>>,
    depth: usize,
    expected: Vec<f64>,
}

impl<'a> TreeExplainer<'a> {
    pub fn new(tree: &'a TreeModel) -> Self {
        let nodes = nodes_of(tree);
        let depth = if nodes.is_empty() {
            0
        } else {
            max_depth(&nodes, 0)
        };
        let mut expected = vec![0.0; tree.n_outputs()];
        if !nodes.is_empty() {
            expected_value(&nodes, tree, &mut expected);
        }
        Self {
            tree,
            nodes,
            depth,
            expected,
        }
    }

    /// Expected output of the tree under its training distribution.
    pub fn expected_value(&self) -> &[f64] {
        &self.expected
    }

    /// Add `scale x` the SHAP values of row `row` of `ds` to `phi`, laid out
    /// `phi[column * k + output]`. `feature_map` maps the tree's features to
    /// columns of `phi` (identity when `None`), so derived features can credit
    /// their source.
    pub fn explain(
        &self,
        ds: &Dataset<'_>,
        row: usize,
        feature_map: Option<&[usize]>,
        scale: f64,
        phi: &mut [f64],
        scratch: &mut ShapScratch,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        // Path regions of depth d start at 1 + 2 + ... + (d + 1).
        let need = (self.depth + 2) * (self.depth + 3) / 2;
        if scratch.0.len() < need {
            scratch.0.resize(need, PathElement::default());
        }
        let walk = Walk {
            nodes: &self.nodes,
            tree: self.tree,
            ds,
            row,
            k: self.tree.n_outputs(),
            feature_map,
            scale,
            condition: 0,
            cond_col: usize::MAX,
        };
        // The root is extended with a placeholder feature that never gets credit.
        walk.recurse(0, phi, &mut scratch.0, 0, 1.0, 1.0, usize::MAX, 1.0);
    }

    /// Output columns split on by this tree (after `feature_map`), sorted.
    pub fn columns(&self, feature_map: Option<&[usize]>) -> Vec<usize> {
        let mut cols: Vec<usize> = self
            .nodes
            .iter()
            .filter_map(|n| n.split)
            .map(|s| feature_map.map_or(s.feature as usize, |m| m[s.feature as usize]))
            .collect();
        cols.sort_unstable();
        cols.dedup();
        cols
    }

    /// Add `scale x` the off-diagonal SHAP interaction values of row `row` to
    /// `inter`, laid out `inter[(i * n_columns + j) * k + output]`:
    /// `Φ_ij = (φ_i | j present - φ_i | j absent) / 2` for every column `j` the
    /// tree splits on (other columns interact with nothing). `phi` is scratch of
    /// `n_columns * k` values.
    #[allow(clippy::too_many_arguments)]
    pub fn explain_interactions(
        &self,
        ds: &Dataset<'_>,
        row: usize,
        feature_map: Option<&[usize]>,
        scale: f64,
        n_columns: usize,
        inter: &mut [f64],
        phi: &mut [f64],
        scratch: &mut ShapScratch,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let need = (self.depth + 2) * (self.depth + 3) / 2;
        if scratch.0.len() < need {
            scratch.0.resize(need, PathElement::default());
        }
        let k = self.tree.n_outputs();
        for j in self.columns(feature_map) {
            for condition in [1i8, -1] {
                phi.iter_mut().for_each(|v| *v = 0.0);
                let walk = Walk {
                    nodes: &self.nodes,
                    tree: self.tree,
                    ds,
                    row,
                    k,
                    feature_map,
                    scale: 0.5 * scale * f64::from(condition),
                    condition,
                    cond_col: j,
                };
                walk.recurse(0, phi, &mut scratch.0, 0, 1.0, 1.0, usize::MAX, 1.0);
                for i in (0..n_columns).filter(|&i| i != j) {
                    for o in 0..k {
                        inter[(i * n_columns + j) * k + o] += phi[i * k + o];
                    }
                }
            }
        }
    }
}

/// Scratch of [`TreeExplainer::explain_interventional`]: the columns on which the
/// explained row and the reference disagree along the current path, each with
/// the side taken (`true`: the explained row's).
#[derive(Debug, Default)]
pub struct InterventionalScratch {
    path: Vec<(usize, bool)>,
    ln_fact: Vec<f64>,
}

impl InterventionalScratch {
    /// `ln n!` for `n <= max`.
    fn ensure(&mut self, max: usize) {
        while self.ln_fact.len() <= max {
            let n = self.ln_fact.len();
            let prev = self.ln_fact.last().copied().unwrap_or(0.0);
            self.ln_fact
                .push(if n == 0 { 0.0 } else { prev + (n as f64).ln() });
        }
    }
}

impl TreeExplainer<'_> {
    /// Leaf reached by row `row` of `ds`.
    pub fn leaf_of(&self, ds: &Dataset<'_>, row: usize) -> usize {
        let mut i = 0;
        while let Some(split) = self.nodes[i].split {
            let f = split.feature as usize;
            i = if split.goes_left(ds.column(f), row) {
                self.nodes[i].left
            } else {
                self.nodes[i].right
            };
        }
        self.nodes[i].leaf
    }

    /// Add `scale x` the interventional SHAP values of row `row` of `ds` against
    /// the reference row `zrow` of `bg` to `phi` (layout of [`Self::explain`]).
    ///
    /// The game is `v(S) = f(x_S, z_{~S})`: the tree evaluated on the hybrid row
    /// taking the columns in `S` from `x` and the others from `z` (Lundberg et
    /// al. 2020, *From local explanations to global understanding*, interventional
    /// TreeSHAP). Along a root-to-leaf path, the splits where `x` and `z` agree
    /// do not depend on `S`; a leaf reached by following `x` on the columns `A`
    /// and `z` on the columns `B` has value `v` exactly for `A ⊆ S`, `B ∩ S = ∅`,
    /// which gives every `i ∈ A` the weight `(|A|-1)! |B|! / (|A|+|B|)!` and every
    /// `j ∈ B` minus `|A|! (|B|-1)! / (|A|+|B|)!`. Paths needing a column on both
    /// sides are unreachable. `φ` sums to `f(x) - f(z)`.
    #[allow(clippy::too_many_arguments)]
    pub fn explain_interventional(
        &self,
        ds: &Dataset<'_>,
        row: usize,
        bg: &Dataset<'_>,
        zrow: usize,
        feature_map: Option<&[usize]>,
        scale: f64,
        phi: &mut [f64],
        scratch: &mut InterventionalScratch,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        scratch.ensure(self.depth + 1);
        scratch.path.clear();
        let cx = Interventional {
            nodes: &self.nodes,
            tree: self.tree,
            x: (ds, row),
            z: (bg, zrow),
            k: self.tree.n_outputs(),
            feature_map,
            scale,
        };
        let InterventionalScratch { path, ln_fact } = scratch;
        cx.recurse(0, 0, phi, path, ln_fact);
    }
}

struct Interventional<'a, 'd> {
    nodes: &'a [ShapNode<'a>],
    tree: &'a TreeModel,
    x: (&'a Dataset<'d>, usize),
    z: (&'a Dataset<'d>, usize),
    k: usize,
    feature_map: Option<&'a [usize]>,
    scale: f64,
}

impl Interventional<'_, '_> {
    /// `a` = number of path columns on the explained row's side.
    fn recurse(
        &self,
        i: usize,
        a: usize,
        phi: &mut [f64],
        path: &mut Vec<(usize, bool)>,
        ln_fact: &[f64],
    ) {
        let node = &self.nodes[i];
        let Some(split) = node.split else {
            let b = path.len() - a;
            if path.is_empty() {
                return; // v(S) is constant: no credit.
            }
            let v = self.tree.leaf_value(node.leaf);
            let w = |p: usize, q: usize| (ln_fact[p] + ln_fact[q] - ln_fact[a + b]).exp();
            let wa = if a > 0 { w(a - 1, b) } else { 0.0 };
            let wb = if b > 0 { -w(a, b - 1) } else { 0.0 };
            for &(c, side_x) in path.iter() {
                let wt = self.scale * if side_x { wa } else { wb };
                for (p, &vo) in phi[c * self.k..(c + 1) * self.k].iter_mut().zip(v) {
                    *p += wt * vo;
                }
            }
            return;
        };
        let f = split.feature as usize;
        let xl = split.goes_left(self.x.0.column(f), self.x.1);
        let zl = split.goes_left(self.z.0.column(f), self.z.1);
        let child = |left: bool| if left { node.left } else { node.right };
        if xl == zl {
            self.recurse(child(xl), a, phi, path, ln_fact);
            return;
        }
        let c = self.feature_map.map_or(f, |m| m[f]);
        match path.iter().find(|&&(pc, _)| pc == c) {
            Some(&(_, true)) => self.recurse(child(xl), a, phi, path, ln_fact),
            Some(&(_, false)) => self.recurse(child(zl), a, phi, path, ln_fact),
            None => {
                path.push((c, true));
                self.recurse(child(xl), a + 1, phi, path, ln_fact);
                path.pop();
                path.push((c, false));
                self.recurse(child(zl), a, phi, path, ln_fact);
                path.pop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::boosting::{BoostConfig, Booster};
    use crate::objective::Loss;
    use crate::rng::Rng;
    use crate::tree::GrowthPolicy;

    /// `E[f(x) | x_S]` under the path-dependent (cover-weighted) distribution.
    fn conditional(
        nodes: &[ShapNode<'_>],
        tree: &TreeModel,
        ds: &Dataset<'_>,
        row: usize,
        s: u32,
        i: usize,
    ) -> f64 {
        let n = &nodes[i];
        match n.split {
            None => tree.leaf_value(n.leaf)[0],
            Some(sp) => {
                let f = sp.feature as usize;
                if s & (1 << f) != 0 {
                    let next = if sp.goes_left(ds.column(f), row) {
                        n.left
                    } else {
                        n.right
                    };
                    conditional(nodes, tree, ds, row, s, next)
                } else {
                    let (fl, fr) = child_fractions(n, &nodes[n.left], &nodes[n.right]);
                    fl * conditional(nodes, tree, ds, row, s, n.left)
                        + fr * conditional(nodes, tree, ds, row, s, n.right)
                }
            }
        }
    }

    /// Shapley values by enumerating every coalition.
    fn brute_force(tree: &TreeModel, ds: &Dataset<'_>, row: usize, p: usize) -> Vec<f64> {
        let nodes = nodes_of(tree);
        let fact = |n: usize| (1..=n).product::<usize>() as f64;
        let mut phi = vec![0.0; p];
        for (f, out) in phi.iter_mut().enumerate() {
            for s in 0u32..(1 << p) {
                if s & (1 << f) != 0 {
                    continue;
                }
                let size = s.count_ones() as usize;
                let w = fact(size) * fact(p - size - 1) / fact(p);
                *out += w
                    * (conditional(&nodes, tree, ds, row, s | (1 << f), 0)
                        - conditional(&nodes, tree, ds, row, s, 0));
            }
        }
        phi
    }

    /// Shapley interaction values (halved off the diagonal) by enumeration.
    fn brute_force_interactions(
        tree: &TreeModel,
        ds: &Dataset<'_>,
        row: usize,
        p: usize,
    ) -> Vec<f64> {
        let nodes = nodes_of(tree);
        let fact = |n: usize| (1..=n).product::<usize>() as f64;
        let v = |s: u32| conditional(&nodes, tree, ds, row, s, 0);
        let mut out = vec![0.0; p * p];
        for i in 0..p {
            for j in (0..p).filter(|&j| j != i) {
                let mut total = 0.0;
                for s in 0u32..(1 << p) {
                    if s & (1 << i) != 0 || s & (1 << j) != 0 {
                        continue;
                    }
                    let size = s.count_ones() as usize;
                    let w = fact(size) * fact(p - size - 2) / (2.0 * fact(p - 1));
                    let (a, b) = (1u32 << i, 1u32 << j);
                    total += w * (v(s | a | b) - v(s | a) - v(s | b) + v(s));
                }
                out[i * p + j] = total;
            }
        }
        out
    }

    #[test]
    fn interactions_match_brute_force_and_add_up() {
        let (n, p) = (400, 4);
        let (x, y) = data(n, p);
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        for growth in [GrowthPolicy::DepthWise, GrowthPolicy::Oblivious] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 5;
            cfg.tree.growth = growth;
            cfg.tree.max_depth = Some(4);
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            for row in [0usize, 3, 17, 101] {
                let tree = &m.trees[2];
                let e = TreeExplainer::new(tree);
                let mut inter = vec![0.0; p * p];
                let mut tmp = vec![0.0; p];
                let mut scratch = ShapScratch::default();
                e.explain_interactions(&ds, row, None, 1.0, p, &mut inter, &mut tmp, &mut scratch);
                let bf = brute_force_interactions(tree, &ds, row, p);
                for (a, b) in inter.iter().zip(&bf) {
                    assert!(
                        (a - b).abs() < 1e-10,
                        "{growth:?} row {row}: {inter:?} vs {bf:?}"
                    );
                }
            }
            // Rows of the interaction matrix sum to the SHAP values; all entries to
            // the raw prediction; the matrix is symmetric.
            let inter =
                crate::models::shap_interactions(&m.trees, &ds, 1, &m.base_score, 1.0, p, None, 2);
            let shap = m.shap_values(&ds, 2).unwrap();
            let raw = m.predict_raw(&ds, None, 1).unwrap();
            let w = (p + 1) * (p + 1);
            for r in 0..n {
                let mat = &inter[r * w..(r + 1) * w];
                for i in 0..p {
                    let row_sum: f64 = mat[i * (p + 1)..i * (p + 1) + p].iter().sum();
                    assert!((row_sum - shap[r * (p + 1) + i]).abs() < 1e-9);
                    for j in 0..p {
                        let (a, b) = (mat[i * (p + 1) + j], mat[j * (p + 1) + i]);
                        assert!((a - b).abs() < 1e-9, "not symmetric");
                    }
                }
                let total: f64 = mat.iter().sum();
                assert!((total - raw[r]).abs() < 1e-9, "{total} vs {}", raw[r]);
            }
        }
    }

    /// The tree on the hybrid row taking the features in `s` from `x` and the
    /// others from `z`, and Shapley values of that game by enumeration.
    fn brute_force_interventional(
        tree: &TreeModel,
        ds: &Dataset<'_>,
        row: usize,
        zrow: usize,
        p: usize,
    ) -> Vec<f64> {
        let nodes = nodes_of(tree);
        let hybrid = |s: u32| {
            let mut i = 0;
            while let Some(sp) = nodes[i].split {
                let f = sp.feature as usize;
                let r = if s & (1 << f) != 0 { row } else { zrow };
                i = if sp.goes_left(ds.column(f), r) {
                    nodes[i].left
                } else {
                    nodes[i].right
                };
            }
            tree.leaf_value(nodes[i].leaf)[0]
        };
        let fact = |n: usize| (1..=n).product::<usize>() as f64;
        let mut phi = vec![0.0; p];
        for (f, out) in phi.iter_mut().enumerate() {
            for s in (0u32..(1 << p)).filter(|s| s & (1 << f) == 0) {
                let size = s.count_ones() as usize;
                let w = fact(size) * fact(p - size - 1) / fact(p);
                *out += w * (hybrid(s | (1 << f)) - hybrid(s));
            }
        }
        phi
    }

    #[test]
    fn interventional_matches_brute_force_and_adds_up() {
        let (n, p) = (400, 4);
        let (x, y) = data(n, p);
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        for (growth, depth) in [
            (GrowthPolicy::DepthWise, 5),
            (GrowthPolicy::LeafWise, 5),
            (GrowthPolicy::Oblivious, 6),
        ] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 5;
            cfg.tree.growth = growth;
            cfg.tree.max_depth = Some(depth);
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            let tree = &m.trees[2];
            let e = TreeExplainer::new(tree);
            let mut scratch = InterventionalScratch::default();
            for (row, zrow) in [(0usize, 1usize), (3, 17), (17, 3), (101, 250), (5, 5)] {
                let mut phi = vec![0.0; p];
                e.explain_interventional(&ds, row, &ds, zrow, None, 1.0, &mut phi, &mut scratch);
                let bf = brute_force_interventional(tree, &ds, row, zrow, p);
                for (a, b) in phi.iter().zip(&bf) {
                    assert!(
                        (a - b).abs() < 1e-12,
                        "{growth:?} {row}/{zrow}: {phi:?} vs {bf:?}"
                    );
                }
                let gap = tree.leaf_value(e.leaf_of(&ds, row))[0]
                    - tree.leaf_value(e.leaf_of(&ds, zrow))[0];
                assert!((phi.iter().sum::<f64>() - gap).abs() < 1e-12);
            }
            // Model level: rows sum to the raw output, the bias is the mean
            // background prediction.
            let bg = Dataset::from_row_major_f64(&x[..50 * p], 50, p).unwrap();
            let shap = m.shap_values_interventional(&ds, &bg, 2).unwrap();
            let raw = m.predict_raw(&ds, None, 1).unwrap();
            let raw_bg = m.predict_raw(&bg, None, 1).unwrap();
            let mean_bg = raw_bg.iter().sum::<f64>() / 50.0;
            for (r, phi) in shap.chunks(p + 1).enumerate() {
                assert!((phi.iter().sum::<f64>() - raw[r]).abs() < 1e-9);
                assert!((phi[p] - mean_bg).abs() < 1e-9);
            }
        }
    }

    fn data(n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(5);
        let x: Vec<f64> = (0..n * p)
            .map(|i| if i % 7 == 3 { f64::NAN } else { rng.normal() })
            .collect();
        let y = (0..n)
            .map(|i| {
                let r = &x[i * p..(i + 1) * p];
                let v = |j: usize| if r[j].is_nan() { 0.5 } else { r[j] };
                v(0) * v(1) + (v(2) > 0.0) as u8 as f64 + 0.3 * v(3) + 0.1 * rng.normal()
            })
            .collect();
        (x, y)
    }

    #[test]
    fn matches_brute_force_and_adds_up() {
        let (n, p) = (400, 4);
        let (x, y) = data(n, p);
        let ds = Dataset::from_row_major_f64(&x, n, p).unwrap();
        // Depth 7 oblivious trees on 400 rows have empty leaves (zero cover).
        for (growth, depth) in [
            (GrowthPolicy::DepthWise, 4),
            (GrowthPolicy::LeafWise, 4),
            (GrowthPolicy::Oblivious, 4),
            (GrowthPolicy::Oblivious, 7),
        ] {
            let mut cfg = BoostConfig::default_for(Loss::SquaredError);
            cfg.n_iter = 5;
            cfg.tree.growth = growth;
            cfg.tree.max_depth = Some(depth);
            let m = Booster::fit(&ds, &y, None, None, &cfg).unwrap();
            for row in [0usize, 3, 17, 101] {
                let tree = &m.trees[2];
                let e = TreeExplainer::new(tree);
                let mut phi = vec![0.0; p];
                e.explain(&ds, row, None, 1.0, &mut phi, &mut ShapScratch::default());
                let bf = brute_force(tree, &ds, row, p);
                for (a, b) in phi.iter().zip(&bf) {
                    assert!(
                        (a - b).abs() < 1e-10,
                        "{growth:?} row {row}: {phi:?} vs {bf:?}"
                    );
                }
            }
            let shap = m.shap_values(&ds, 2).unwrap();
            let raw = m.predict_raw(&ds, None, 1).unwrap();
            for (r, phi) in shap.chunks(p + 1).enumerate() {
                let total: f64 = phi.iter().sum();
                assert!(
                    (total - raw[r]).abs() < 1e-9,
                    "{growth:?}: {total} vs {}",
                    raw[r]
                );
            }
        }
    }
}
