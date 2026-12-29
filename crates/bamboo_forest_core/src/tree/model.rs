//! Fitted tree structures and prediction.
//!
//! Every split stores its condition twice: in *bin space* (used during training
//! and for fast binned prediction) and in *raw space* (thresholds / category codes,
//! used for prediction on raw data so that no binner is needed at inference time).
//! Oblique splits store a [`Projection`] that reads either space.

use super::bitset::Bitset;
use super::oblique::Projection;
use crate::binning::{BinColumn, BinnedMatrix};
use crate::data::{ColumnData, Dataset};

/// Condition of a split. Rows satisfying it go to the left child.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitCondition {
    /// `bin <= bin_threshold` / `x <= threshold`.
    Numerical { bin_threshold: u32, threshold: f64 },
    /// Membership of the bin / category code in a set.
    Categorical {
        bins_left: Bitset,
        codes_left: Bitset,
    },
    /// A sparse projection of several numerical features (`feature` is the first
    /// one): `projection <= threshold`.
    Oblique(Box<Projection>),
}

/// A split on one feature.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    pub feature: u32,
    pub condition: SplitCondition,
    /// Direction of missing values (and of categories unseen in training).
    pub default_left: bool,
    /// Index of the missing bin of `feature`.
    pub missing_bin: u32,
}

impl Split {
    /// Whether the split combines several features.
    #[inline]
    pub fn is_oblique(&self) -> bool {
        matches!(self.condition, SplitCondition::Oblique(_))
    }

    /// Features the split reads.
    pub fn features(&self) -> Vec<u32> {
        match &self.condition {
            SplitCondition::Oblique(p) => p.features.clone(),
            _ => vec![self.feature],
        }
    }

    /// Does raw row `row` of `ds` go left?
    #[inline]
    pub fn goes_left_row(&self, ds: &Dataset<'_>, row: usize) -> bool {
        match &self.condition {
            SplitCondition::Oblique(p) => p.goes_left(p.value(ds, row), self.default_left),
            _ => self.goes_left(ds.column(self.feature as usize), row),
        }
    }

    /// Does raw row `row` go left? (Single-feature splits: an oblique split
    /// needs [`Self::goes_left_row`].)
    #[inline]
    pub fn goes_left(&self, column: &ColumnData<'_>, row: usize) -> bool {
        debug_assert!(!self.is_oblique(), "oblique splits read several columns");
        match (&self.condition, column) {
            (SplitCondition::Numerical { threshold, .. }, ColumnData::Numerical(v)) => {
                let x = v.get(row);
                if x.is_nan() {
                    self.default_left
                } else {
                    x <= *threshold
                }
            }
            (SplitCondition::Categorical { codes_left, .. }, ColumnData::Categorical(v)) => {
                match v.get(row) {
                    Some(c) => codes_left.contains(c as usize),
                    None => self.default_left,
                }
            }
            _ => self.default_left,
        }
    }

    /// Does binned row `row` go left?
    #[inline]
    pub fn goes_left_binned(&self, bins: &BinnedMatrix, row: usize) -> bool {
        if let SplitCondition::Oblique(p) = &self.condition {
            return p.goes_left(p.value_binned(bins, row), self.default_left);
        }
        let b = bins.get(row, self.feature as usize);
        if b == self.missing_bin as usize {
            return self.default_left;
        }
        match &self.condition {
            SplitCondition::Numerical { bin_threshold, .. } => b <= *bin_threshold as usize,
            SplitCondition::Categorical { bins_left, .. } => bins_left.contains(b),
            SplitCondition::Oblique(_) => unreachable!("handled above"),
        }
    }

    /// `table[b] = 1` when bin `b` of `feature` (with `n_bins` bins) goes right.
    fn right_table(&self, n_bins: usize) -> Vec<u32> {
        (0..n_bins)
            .map(|b| {
                let left = if b == self.missing_bin as usize {
                    self.default_left
                } else {
                    match &self.condition {
                        SplitCondition::Numerical { bin_threshold, .. } => {
                            b <= *bin_threshold as usize
                        }
                        SplitCondition::Categorical { bins_left, .. } => bins_left.contains(b),
                        SplitCondition::Oblique(_) => self.default_left,
                    }
                };
                u32::from(!left)
            })
            .collect()
    }
}

/// A node of a standard (non-oblivious) tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// `None` for leaves.
    pub split: Option<Split>,
    pub left: u32,
    pub right: u32,
    /// Leaf index (only meaningful for leaves).
    pub leaf: u32,
    /// Number of training samples that reached the node.
    pub n_samples: u32,
    /// Sum of hessians (sample weight for forests).
    pub weight: f64,
    /// Gain of the split (0 for leaves).
    pub gain: f64,
}

/// A binary tree stored as a flat node array; node 0 is the root.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Tree {
    pub nodes: Vec<Node>,
    /// `n_leaves * n_outputs` values, leaf-major.
    pub leaf_values: Vec<f64>,
    pub n_outputs: usize,
}

impl Tree {
    /// Leaf reached by raw row `row`.
    #[inline]
    pub fn leaf_index(&self, ds: &Dataset<'_>, row: usize) -> usize {
        let mut i = 0usize;
        loop {
            let n = &self.nodes[i];
            match &n.split {
                None => return n.leaf as usize,
                Some(s) => {
                    let left = s.goes_left_row(ds, row);
                    i = if left { n.left } else { n.right } as usize;
                }
            }
        }
    }

    /// Leaf reached by binned row `row`.
    #[inline]
    pub fn leaf_index_binned(&self, bins: &BinnedMatrix, row: usize) -> usize {
        let mut i = 0usize;
        loop {
            let n = &self.nodes[i];
            match &n.split {
                None => return n.leaf as usize,
                Some(s) => {
                    i = if s.goes_left_binned(bins, row) {
                        n.left
                    } else {
                        n.right
                    } as usize;
                }
            }
        }
    }

    /// Number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.leaf_values.len() / self.n_outputs.max(1)
    }

    /// Depth of the tree (a single leaf has depth 0).
    pub fn depth(&self) -> usize {
        fn rec(t: &Tree, i: usize) -> usize {
            let n = &t.nodes[i];
            if n.split.is_none() {
                0
            } else {
                1 + rec(t, n.left as usize).max(rec(t, n.right as usize))
            }
        }
        if self.nodes.is_empty() {
            0
        } else {
            rec(self, 0)
        }
    }
}

/// A symmetric tree: level `d` uses `splits[d]` for every node.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ObliviousTree {
    pub splits: Vec<Split>,
    /// `2^depth * n_outputs` values. Leaf index bit `d` is 1 when going right at level `d`.
    pub leaf_values: Vec<f64>,
    pub n_outputs: usize,
    /// Training samples per leaf.
    pub leaf_counts: Vec<u32>,
    /// Gain of each level's split.
    pub gains: Vec<f64>,
}

impl ObliviousTree {
    /// Leaf reached by raw row `row`.
    #[inline]
    pub fn leaf_index(&self, ds: &Dataset<'_>, row: usize) -> usize {
        let mut idx = 0usize;
        for (d, s) in self.splits.iter().enumerate() {
            if !s.goes_left_row(ds, row) {
                idx |= 1 << d;
            }
        }
        idx
    }

    /// Leaf reached by binned row `row`.
    #[inline]
    pub fn leaf_index_binned(&self, bins: &BinnedMatrix, row: usize) -> usize {
        let mut idx = 0usize;
        for (d, s) in self.splits.iter().enumerate() {
            if !s.goes_left_binned(bins, row) {
                idx |= 1 << d;
            }
        }
        idx
    }

    /// Leaves of the binned rows `row(0), .., row(out.len() - 1)`, level by level:
    /// one table lookup per row and level on a single column.
    pub fn leaf_indices_binned(
        &self,
        bins: &BinnedMatrix,
        row: impl Fn(usize) -> usize,
        out: &mut [u32],
    ) {
        out.fill(0);
        for (d, s) in self.splits.iter().enumerate() {
            if s.is_oblique() {
                for (j, o) in out.iter_mut().enumerate() {
                    *o |= u32::from(!s.goes_left_binned(bins, row(j))) << d;
                }
                continue;
            }
            let f = s.feature as usize;
            let table = s.right_table(bins.n_bins[f]);
            match &bins.columns[f] {
                BinColumn::U8(c) => {
                    for (j, o) in out.iter_mut().enumerate() {
                        *o |= table[c[row(j)] as usize] << d;
                    }
                }
                BinColumn::U16(c) => {
                    for (j, o) in out.iter_mut().enumerate() {
                        *o |= table[c[row(j)] as usize] << d;
                    }
                }
            }
        }
    }
}

/// Either kind of tree.
#[derive(Debug, Clone, PartialEq)]
pub enum TreeModel {
    Standard(Tree),
    Oblivious(ObliviousTree),
}

impl TreeModel {
    /// Number of outputs per leaf.
    pub fn n_outputs(&self) -> usize {
        match self {
            Self::Standard(t) => t.n_outputs,
            Self::Oblivious(t) => t.n_outputs,
        }
    }

    /// Number of leaves.
    pub fn n_leaves(&self) -> usize {
        match self {
            Self::Standard(t) => t.n_leaves(),
            Self::Oblivious(t) => 1 << t.splits.len(),
        }
    }

    /// Leaf reached by raw row `row`.
    #[inline]
    pub fn leaf_index(&self, ds: &Dataset<'_>, row: usize) -> usize {
        match self {
            Self::Standard(t) => t.leaf_index(ds, row),
            Self::Oblivious(t) => t.leaf_index(ds, row),
        }
    }

    /// Leaf reached by binned row `row`.
    #[inline]
    pub fn leaf_index_binned(&self, bins: &BinnedMatrix, row: usize) -> usize {
        match self {
            Self::Standard(t) => t.leaf_index_binned(bins, row),
            Self::Oblivious(t) => t.leaf_index_binned(bins, row),
        }
    }

    /// Leaves of the binned rows `row(0), .., row(out.len() - 1)` (column-wise
    /// for oblivious trees, row by row otherwise).
    pub fn leaf_indices_binned(
        &self,
        bins: &BinnedMatrix,
        row: impl Fn(usize) -> usize,
        out: &mut [u32],
    ) {
        match self {
            Self::Standard(t) => {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = t.leaf_index_binned(bins, row(j)) as u32;
                }
            }
            Self::Oblivious(t) => t.leaf_indices_binned(bins, row, out),
        }
    }

    /// Add the leaf values of the binned rows `row(0), .., row(n - 1)` to the
    /// row-major `n x k` scores `raw`.
    pub fn add_binned(&self, bins: &BinnedMatrix, row: impl Fn(usize) -> usize, raw: &mut [f64]) {
        let k = self.n_outputs().max(1);
        let n = raw.len() / k;
        let mut leaves = vec![0u32; n.min(4096)];
        for start in (0..n).step_by(4096) {
            let m = (n - start).min(4096);
            let leaves = &mut leaves[..m];
            self.leaf_indices_binned(bins, |j| row(start + j), leaves);
            for (j, &l) in leaves.iter().enumerate() {
                let v = self.leaf_value(l as usize);
                let r = &mut raw[(start + j) * k..(start + j + 1) * k];
                for (a, b) in r.iter_mut().zip(v) {
                    *a += b;
                }
            }
        }
    }

    /// Values of leaf `leaf`.
    #[inline]
    pub fn leaf_value(&self, leaf: usize) -> &[f64] {
        let (vals, k) = match self {
            Self::Standard(t) => (&t.leaf_values, t.n_outputs),
            Self::Oblivious(t) => (&t.leaf_values, t.n_outputs),
        };
        &vals[leaf * k..(leaf + 1) * k]
    }

    /// Mutable leaf values (all leaves).
    pub fn leaf_values_mut(&mut self) -> &mut [f64] {
        match self {
            Self::Standard(t) => &mut t.leaf_values,
            Self::Oblivious(t) => &mut t.leaf_values,
        }
    }

    /// Multiply all leaf values by `factor` (learning rate).
    pub fn scale(&mut self, factor: f64) {
        for v in self.leaf_values_mut() {
            *v *= factor;
        }
    }

    /// Multiply output `j` of every leaf by `factors[j]`.
    pub fn scale_outputs(&mut self, factors: &[f64]) {
        let k = self.n_outputs();
        debug_assert_eq!(factors.len(), k);
        for leaf in self.leaf_values_mut().chunks_mut(k) {
            leaf.iter_mut().zip(factors).for_each(|(v, f)| *v *= f);
        }
    }

    /// Add `out += leaf values` for raw row `row`.
    #[inline]
    pub fn accumulate(&self, ds: &Dataset<'_>, row: usize, out: &mut [f64]) {
        let v = self.leaf_value(self.leaf_index(ds, row));
        for (o, x) in out.iter_mut().zip(v) {
            *o += x;
        }
    }

    /// Add split gains into `importance[feature]` (an oblique split shares its
    /// gain equally among its features).
    pub fn add_gain_importance(&self, importance: &mut [f64]) {
        let mut add = |s: &Split, gain: f64| match &s.condition {
            SplitCondition::Oblique(p) => {
                let share = gain / p.features.len() as f64;
                for &f in &p.features {
                    importance[f as usize] += share;
                }
            }
            _ => importance[s.feature as usize] += gain,
        };
        match self {
            Self::Standard(t) => {
                for n in &t.nodes {
                    if let Some(s) = &n.split {
                        add(s, n.gain);
                    }
                }
            }
            Self::Oblivious(t) => {
                for (s, g) in t.splits.iter().zip(&t.gains) {
                    add(s, *g);
                }
            }
        }
    }

    /// Whether some split of the tree is oblique.
    pub fn has_oblique(&self) -> bool {
        match self {
            Self::Standard(t) => t
                .nodes
                .iter()
                .any(|n| n.split.as_ref().is_some_and(Split::is_oblique)),
            Self::Oblivious(t) => t.splits.iter().any(Split::is_oblique),
        }
    }
}
