//! Completely random trees on raw data (no binning, no targets).
//!
//! Used by isolation forests and random-trees embeddings: at each node a random
//! non-constant feature is drawn and a threshold uniform in its `[min, max)` range
//! (categorical: a random non-empty proper subset of the present categories).

use super::bitset::Bitset;
use super::model::{Node, Split, SplitCondition, Tree};
use crate::data::{ColumnData, Dataset};
use crate::rng::Rng;

/// Limits of a random tree.
#[derive(Debug, Clone, Copy)]
pub struct RandomTreeLimits {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
}

/// Draw a random split for `rows`, or `None` when every feature is constant.
fn draw_split(ds: &Dataset<'_>, rows: &[u32], rng: &mut Rng) -> Option<Split> {
    let mut features: Vec<usize> = (0..ds.n_features()).collect();
    rng.shuffle(&mut features);
    for f in features {
        match ds.column(f) {
            ColumnData::Numerical(v) => {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                let mut any_missing = false;
                for &r in rows {
                    let x = v.get(r as usize);
                    if x.is_nan() {
                        any_missing = true;
                    } else {
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                }
                if lo < hi {
                    let mut t = rng.uniform(lo, hi);
                    if t >= hi {
                        t = lo;
                    }
                    let default_left = if any_missing { rng.below(2) == 0 } else { true };
                    return Some(Split {
                        feature: f as u32,
                        condition: SplitCondition::Numerical {
                            bin_threshold: 0,
                            threshold: t,
                        },
                        default_left,
                        missing_bin: u32::MAX,
                    });
                }
            }
            ColumnData::Categorical(v) => {
                let mut present = Bitset::with_capacity(v.cardinality as usize);
                for &r in rows {
                    if let Some(c) = v.get(r as usize) {
                        present.insert(c as usize);
                    }
                }
                let cats: Vec<usize> = (0..v.cardinality as usize)
                    .filter(|&c| present.contains(c))
                    .collect();
                if cats.len() >= 2 {
                    // Random non-empty proper subset.
                    let codes_left = loop {
                        let mut codes_left = Bitset::with_capacity(v.cardinality as usize);
                        for &c in &cats {
                            if rng.below(2) == 0 {
                                codes_left.insert(c);
                            }
                        }
                        let n_left = codes_left.len();
                        if n_left > 0 && n_left < cats.len() {
                            break codes_left;
                        }
                    };
                    return Some(Split {
                        feature: f as u32,
                        condition: SplitCondition::Categorical {
                            bins_left: Bitset::default(),
                            codes_left,
                        },
                        default_left: rng.below(2) == 0,
                        missing_bin: u32::MAX,
                    });
                }
            }
        }
    }
    None
}

/// Grow a random tree on `rows`. Leaf values are `[depth, n_samples]`.
pub fn grow_random_tree(
    ds: &Dataset<'_>,
    mut rows: Vec<u32>,
    limits: RandomTreeLimits,
    rng: &mut Rng,
) -> Tree {
    let mut tree = Tree {
        nodes: Vec::new(),
        leaf_values: Vec::new(),
        n_outputs: 2,
    };
    // Stack of (node, start, end, depth).
    tree.nodes.push(Node {
        split: None,
        left: 0,
        right: 0,
        leaf: 0,
        n_samples: rows.len() as u32,
        weight: rows.len() as f64,
        gain: 0.0,
    });
    let mut stack = vec![(0usize, 0usize, rows.len(), 0usize)];
    while let Some((node, s, e, depth)) = stack.pop() {
        let n = e - s;
        let split = if depth < limits.max_depth && n >= limits.min_samples_split.max(2) {
            draw_split(ds, &rows[s..e], rng)
        } else {
            None
        };
        let Some(split) = split else {
            tree.nodes[node].leaf = (tree.leaf_values.len() / 2) as u32;
            tree.leaf_values.extend([depth as f64, n as f64]);
            continue;
        };
        let col = ds.column(split.feature as usize);
        let mut right = Vec::new();
        let mut nl = 0;
        for i in s..e {
            let r = rows[i];
            if split.goes_left(col, r as usize) {
                rows[s + nl] = r;
                nl += 1;
            } else {
                right.push(r);
            }
        }
        rows[s + nl..e].copy_from_slice(&right);
        if nl < limits.min_samples_leaf || n - nl < limits.min_samples_leaf {
            tree.nodes[node].leaf = (tree.leaf_values.len() / 2) as u32;
            tree.leaf_values.extend([depth as f64, n as f64]);
            continue;
        }
        let li = tree.nodes.len();
        for cnt in [nl, n - nl] {
            tree.nodes.push(Node {
                split: None,
                left: 0,
                right: 0,
                leaf: 0,
                n_samples: cnt as u32,
                weight: cnt as f64,
                gain: 0.0,
            });
        }
        tree.nodes[node].split = Some(split);
        tree.nodes[node].left = li as u32;
        tree.nodes[node].right = (li + 1) as u32;
        stack.push((li + 1, s + nl, e, depth + 1));
        stack.push((li, s, s + nl, depth + 1));
    }
    tree
}
