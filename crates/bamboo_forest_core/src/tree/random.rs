//! Completely random trees on raw data (no binning, no targets).
//!
//! Used by isolation forests and random-trees embeddings: at each node a random
//! non-constant feature is drawn and a threshold uniform in its `[min, max)` range
//! (categorical: a random non-empty proper subset of the present categories).
//!
//! With [`RandomOblique`] (random trees embeddings), a drawn numerical feature is
//! combined with others into a sparse direction `Σ ±x_j / σ_j`, and the threshold
//! is uniform between the smallest and the largest projection of the node's rows.

use super::bitset::Bitset;
use super::model::{Node, Split, SplitCondition, Tree};
use super::oblique::{Projection, ProjectionValues};
use crate::data::{ColumnData, Dataset};
use crate::rng::Rng;

/// Limits of a random tree.
#[derive(Debug, Clone, Copy)]
pub struct RandomTreeLimits {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
}

/// Sparse oblique splits of random trees.
#[derive(Debug, Clone)]
pub struct RandomOblique {
    /// Average number of features per direction (at least 2 are combined when
    /// the node has them; a fractional part is the probability of one more).
    pub features: f64,
    /// `1 / σ_j` of every feature over the training rows (unused for categoricals).
    pub inverse_std: Vec<f64>,
}

impl RandomOblique {
    /// Standardisation of the numerical columns of `ds`.
    pub fn new(ds: &Dataset<'_>, features: f64) -> Self {
        let n = ds.n_rows();
        let inverse_std = ds
            .columns()
            .iter()
            .map(|c| match c {
                ColumnData::Numerical(v) => {
                    let x: Vec<f32> = (0..n).map(|i| v.get(i) as f32).collect();
                    super::oblique::inverse_std(&x)
                }
                ColumnData::Categorical(_) => 1.0,
            })
            .collect();
        Self {
            features,
            inverse_std,
        }
    }

    /// Number of features of one direction.
    fn draw_k(&self, rng: &mut Rng) -> usize {
        let whole = self.features.floor();
        let extra = usize::from(rng.next_f64() < self.features - whole);
        (whole as usize + extra).max(2)
    }
}

/// Smallest and largest finite value of a numerical column over `rows`, and
/// whether one of them is missing.
fn range(v: &crate::data::NumericView<'_>, rows: &[u32]) -> (f64, f64, bool) {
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
    (lo, hi, any_missing)
}

/// An oblique split through `first` and up to `k - 1` other numerical features
/// varying over `rows` (taken in the order of `others`), or `None` when the
/// projections do not vary.
fn draw_oblique(
    ds: &Dataset<'_>,
    rows: &[u32],
    first: usize,
    others: &[usize],
    ob: &RandomOblique,
    rng: &mut Rng,
) -> Option<Split> {
    let k = ob.draw_k(rng);
    let mut features = vec![first];
    for &f in others {
        if features.len() >= k {
            break;
        }
        if let ColumnData::Numerical(v) = ds.column(f) {
            let (lo, hi, _) = range(v, rows);
            if lo < hi {
                features.push(f);
            }
        }
    }
    if features.len() < 2 {
        return None; // an axis-aligned split on `first` instead
    }
    features.sort_unstable();
    let weights = features
        .iter()
        .map(|&f| {
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            sign * ob.inverse_std[f]
        })
        .collect();
    let mut proj = Projection {
        features: features.iter().map(|&f| f as u32).collect(),
        weights,
        threshold: 0.0,
        values: ProjectionValues::Raw,
    };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut any_missing = false;
    for &r in rows {
        match proj.value(ds, r as usize) {
            Some(z) => {
                lo = lo.min(z);
                hi = hi.max(z);
            }
            None => any_missing = true,
        }
    }
    if lo >= hi {
        return None;
    }
    let mut t = rng.uniform(lo, hi);
    if t >= hi {
        t = lo;
    }
    proj.threshold = t;
    Some(Split {
        feature: proj.features[0],
        condition: SplitCondition::Oblique(Box::new(proj)),
        default_left: if any_missing { rng.below(2) == 0 } else { true },
        missing_bin: u32::MAX,
    })
}

/// Draw a random split for `rows`, or `None` when every feature is constant.
fn draw_split(
    ds: &Dataset<'_>,
    rows: &[u32],
    oblique: Option<&RandomOblique>,
    rng: &mut Rng,
) -> Option<Split> {
    let mut features: Vec<usize> = (0..ds.n_features()).collect();
    rng.shuffle(&mut features);
    for (i, &f) in features.iter().enumerate() {
        match ds.column(f) {
            ColumnData::Numerical(v) => {
                let (lo, hi, any_missing) = range(v, rows);
                if lo < hi {
                    if let Some(ob) = oblique
                        && let Some(split) = draw_oblique(ds, rows, f, &features[i + 1..], ob, rng)
                    {
                        return Some(split);
                    }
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
    oblique: Option<&RandomOblique>,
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
            draw_split(ds, &rows[s..e], oblique, rng)
        } else {
            None
        };
        let Some(split) = split else {
            tree.nodes[node].leaf = (tree.leaf_values.len() / 2) as u32;
            tree.leaf_values.extend([depth as f64, n as f64]);
            continue;
        };
        let mut right = Vec::new();
        let mut nl = 0;
        for i in s..e {
            let r = rows[i];
            if split.goes_left_row(ds, r as usize) {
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
