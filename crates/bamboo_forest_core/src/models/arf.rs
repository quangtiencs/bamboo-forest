//! Adversarial random forests (Watson, Blesch, Kapar & Wright, *Adversarial
//! random forests for density estimation and generative modeling*, AISTATS
//! 2023): a density on mixed numerical / categorical data, with missing values,
//! that can be evaluated and sampled.
//!
//! Training (the adversarial loop):
//! 1. synthetic rows are drawn from the product of the marginals (every column
//!    resampled independently);
//! 2. a random forest learns to tell the real rows (label 1) from as many
//!    synthetic ones (label 0);
//! 3. while its out-of-bag accuracy exceeds `0.5 + delta`, new synthetic rows
//!    are drawn from the forest: pick a tree uniformly, a leaf with probability
//!    its share of the real rows, then each feature independently from the real
//!    values of that leaf; and a new forest is trained against them. The loop
//!    also stops after `max_iter` refits or when the accuracy stops falling
//!    (the forest with the lowest accuracy is kept).
//!
//! When the discriminator can no longer tell the two apart, the features are
//! close to independent within each leaf, so every leaf is modelled as a
//! product of univariate distributions (the paper's FORDE):
//! * leaves holding fewer than `min_samples_leaf` real rows are removed by
//!   deleting the split that isolates them (the sibling subtree takes over the
//!   parent's region), until every leaf has enough real rows;
//! * the leaf weight is its share of the real rows (its *coverage*);
//! * a numerical feature follows a normal distribution truncated to the leaf's
//!   interval (from the splits on the path; infinite when unbounded), with the
//!   mean and standard deviation of the leaf's real values. The standard
//!   deviation is floored at `1e-3` times the feature's overall one (times
//!   `max(|mean|, 1)` for a constant feature), so a leaf of tied values keeps a
//!   finite density;
//! * a categorical feature follows the frequencies of the leaf's real values
//!   over the categories the path admits;
//! * a missing value (NaN, a missing or unseen category) has the share of
//!   missing values among the leaf's real rows; observed values share the rest.
//!
//! Shares are m-estimates: `smoothing` pseudo-rows are added to every leaf,
//! spread by the overall frequencies (of missing values, and of the categories
//! the leaf admits), so a category or a missing value seen in training keeps a
//! positive probability in every leaf that admits it, without moving the
//! overall shares. Missing values are admitted only by the leaves they reach
//! (the default direction of every split on their feature), so each tree's
//! leaves still integrate to one. A leaf without observed values of a numerical feature uses
//! the feature's overall mean (moved into its interval) and standard deviation.
//!
//! The density is `p(x) = (1/B) Σ_b w_b(x) Π_j f_bj(x_j)`, with `w_b(x)` and
//! `f_bj` the coverage and distributions of the leaf of tree `b` holding `x`
//! (each tree partitions the space, so this is a mixture that integrates to
//! one). Sampling (FORGE) draws a tree uniformly, a leaf by coverage, then every
//! feature from its leaf distribution.
//!
//! Leaf parameters are stored per tree as one `f64` block per leaf:
//! `[coverage, feature 0, feature 1, ...]`, where a numerical feature takes
//! `[p_missing, low, high, mean, std, log_norm]` (`log_norm = ln(std √(2π) Z)`,
//! `Z` the normal mass of the interval) and a categorical one
//! `[p_missing, p_0, ..., p_{cardinality-1}]` (probabilities of the categories,
//! summing to `1 - p_missing`).

use crate::data::{
    CategoricalView, ColumnData, Dataset, FeatureKind, FeatureSpec, NumericBuffer, NumericView,
};
use crate::distribution::special::{norm_cdf, norm_ppf};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::models::forest::{ForestConfig, ForestTask, RandomForest};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::{LeafEstimation, MaxFeatures, Node, SplitCondition, Tree, TreeModel};

/// Adversarial random forest hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ArfConfig {
    pub n_trees: usize,
    /// Minimum number of real training rows in a leaf (smaller leaves are
    /// pruned after training).
    pub min_samples_leaf: usize,
    /// Candidate features per node of the discriminator.
    pub max_features: MaxFeatures,
    /// Maximum number of refits after the first forest.
    pub max_iter: usize,
    /// The loop stops once the out-of-bag accuracy is at most `0.5 + delta`.
    pub delta: f64,
    /// Pseudo-rows added to every leaf's shares of missing values and
    /// categories, spread by the overall frequencies.
    pub smoothing: f64,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for ArfConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            min_samples_leaf: 2,
            max_features: MaxFeatures::Sqrt,
            max_iter: 10,
            delta: 0.0,
            smoothing: 1.0,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// Standard deviations are floored at this fraction of the feature's overall one.
const STD_FLOOR: f64 = 1e-3;
/// Rows per chunk of parallel work (and per random stream when sampling), so
/// results do not depend on the number of threads.
const CHUNK: usize = 1024;
/// Width of a numerical feature's block.
const NUMERIC_WIDTH: usize = 6;

/// A fitted adversarial random forest.
#[derive(Debug, Clone, PartialEq)]
pub struct AdversarialForest {
    pub specs: Vec<FeatureSpec>,
    /// Pruned discriminator trees (one output per leaf: its coverage).
    pub trees: Vec<TreeModel>,
    /// Leaf parameters, one `n_leaves x width` block per tree (module docs).
    pub leaves: Vec<Vec<f64>>,
    /// Out-of-bag accuracy of the discriminator of each round.
    pub accuracies: Vec<f64>,
    /// Offset of each feature's parameters in a leaf block.
    offsets: Vec<usize>,
    /// Length of a leaf block.
    width: usize,
}

/// Offsets of every feature in a leaf block, and the block's length.
fn layout(specs: &[FeatureSpec]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(specs.len());
    let mut at = 1;
    for s in specs {
        offsets.push(at);
        at += match s.kind {
            FeatureKind::Numerical => NUMERIC_WIDTH,
            FeatureKind::Categorical { cardinality } => 1 + cardinality as usize,
        };
    }
    (offsets, at)
}

fn validate(cfg: &ArfConfig) -> Result<()> {
    ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
    ensure_param!(cfg.min_samples_leaf >= 1, "min_samples_leaf must be >= 1");
    ensure_param!(
        cfg.delta.is_finite() && (0.0..0.5).contains(&cfg.delta),
        "delta must be in [0, 0.5)"
    );
    ensure_param!(
        cfg.smoothing.is_finite() && cfg.smoothing >= 0.0,
        "smoothing must be finite and >= 0"
    );
    Ok(())
}

/// Column `j` of `ds` as `f64` values (category codes; NaN when missing).
fn column_values(ds: &Dataset<'_>, j: usize) -> Vec<f64> {
    let c = ds.column(j);
    (0..ds.n_rows()).map(|i| c.value(i)).collect()
}

/// A dataset over owned columns laid out like `specs`.
fn dataset_of<'a>(specs: &[FeatureSpec], columns: &'a [Vec<f64>]) -> Result<Dataset<'a>> {
    let mut ds = Dataset::new();
    for (spec, col) in specs.iter().zip(columns) {
        let data = match spec.kind {
            FeatureKind::Numerical => ColumnData::Numerical(NumericView::from_f64(col)),
            FeatureKind::Categorical { cardinality } => ColumnData::Categorical(
                CategoricalView::new(NumericBuffer::F64(col), 0, 1, col.len(), cardinality)?,
            ),
        };
        ds.push(spec.name.clone(), data)?;
    }
    Ok(ds)
}

/// Real rows of every leaf of one tree (CSR layout): leaf `l` holds
/// `rows[offsets[l]..offsets[l + 1]]`.
struct Members {
    offsets: Vec<usize>,
    rows: Vec<u32>,
}

impl Members {
    fn new(n_leaves: usize, leaf_of: impl Iterator<Item = usize> + Clone) -> Self {
        let mut offsets = vec![0usize; n_leaves + 1];
        for l in leaf_of.clone() {
            offsets[l + 1] += 1;
        }
        for l in 0..n_leaves {
            offsets[l + 1] += offsets[l];
        }
        let mut next = offsets.clone();
        let mut rows = vec![0u32; offsets[n_leaves]];
        for (i, l) in leaf_of.enumerate() {
            rows[next[l]] = i as u32;
            next[l] += 1;
        }
        Self { offsets, rows }
    }

    fn leaf(&self, l: usize) -> &[u32] {
        &self.rows[self.offsets[l]..self.offsets[l + 1]]
    }
}

/// Train the discriminator: real rows (label 1) against synthetic ones (label 0).
fn discriminate(
    specs: &[FeatureSpec],
    real: &[Vec<f64>],
    synthetic: &[Vec<f64>],
    cfg: &ArfConfig,
    seed: u64,
) -> Result<RandomForest> {
    let n = real[0].len();
    let stacked: Vec<Vec<f64>> = real
        .iter()
        .zip(synthetic)
        .map(|(r, s)| r.iter().chain(s).copied().collect())
        .collect();
    let ds = dataset_of(specs, &stacked)?;
    let y: Vec<f64> = (0..2 * n).map(|i| f64::from(u8::from(i < n))).collect();
    let task = ForestTask::Classification { n_classes: 2 };
    let mut fc = ForestConfig::default_for(task);
    fc.n_trees = cfg.n_trees;
    // Every real row of a leaf shapes it: the leaves are the density's support.
    fc.tree.leaf_estimation = LeafEstimation::Shared;
    fc.tree.max_features = cfg.max_features;
    fc.bootstrap = true;
    fc.oob_score = true;
    fc.seed = seed;
    fc.n_jobs = cfg.n_jobs;
    RandomForest::fit(&ds, &y, None, task, &fc)
}

/// Synthetic rows drawn from a forest: a tree uniformly, a leaf by its share of
/// the real rows, then every feature from the real values of that leaf.
fn resample(
    trees: &[TreeModel],
    ds: &Dataset<'_>,
    real: &[Vec<f64>],
    rng: &mut Rng,
    n_jobs: i32,
) -> Vec<Vec<f64>> {
    let n = ds.n_rows();
    let t = trees.len();
    let leaves = super::leaf_indices(trees, ds, n_jobs);
    let members: Vec<Members> = trees
        .iter()
        .enumerate()
        .map(|(b, tree)| Members::new(tree.n_leaves(), (0..n).map(|i| leaves[i * t + b] as usize)))
        .collect();
    let mut out = vec![vec![0.0; n]; real.len()];
    for i in 0..n {
        let b = rng.below(t);
        let l = leaves[rng.below(n) * t + b] as usize;
        let rows = members[b].leaf(l);
        for (o, col) in out.iter_mut().zip(real) {
            o[i] = col[rows[rng.below(rows.len())] as usize];
        }
    }
    out
}

/// Route raw row `row` through the node array from `root`.
fn route(nodes: &[Node], ds: &Dataset<'_>, row: usize) -> usize {
    let mut i = 0usize;
    while let Some(s) = &nodes[i].split {
        i = if s.goes_left_row(ds, row) {
            nodes[i].left
        } else {
            nodes[i].right
        } as usize;
    }
    i
}

/// Remove, one at a time, the splits that isolate a leaf with fewer than `min`
/// real rows: the parent takes the place of the leaf's sibling subtree. Returns
/// a compact tree whose leaf values are coverages (share of the `n` real rows)
/// and the leaf of every real row.
fn prune(tree: &Tree, ds: &Dataset<'_>, min: usize) -> (Tree, Vec<usize>) {
    let n = ds.n_rows();
    let mut nodes = tree.nodes.clone();
    loop {
        let mut count = vec![0usize; nodes.len()];
        (0..n).for_each(|i| count[route(&nodes, ds, i)] += 1);
        // Parents of the reachable nodes.
        let mut parent = vec![usize::MAX; nodes.len()];
        let mut stack = vec![0usize];
        let mut small = Vec::new();
        while let Some(i) = stack.pop() {
            match &nodes[i].split {
                Some(_) => {
                    for c in [nodes[i].left as usize, nodes[i].right as usize] {
                        parent[c] = i;
                        stack.push(c);
                    }
                }
                None if count[i] < min && i != 0 => small.push(i),
                None => {}
            }
        }
        if small.is_empty() {
            break;
        }
        let mut changed = vec![false; nodes.len()];
        for leaf in small {
            let p = parent[leaf];
            let sibling = if nodes[p].left as usize == leaf {
                nodes[p].right
            } else {
                nodes[p].left
            } as usize;
            // A parent replaced in this pass is revisited in the next one.
            if changed[p] || changed[sibling] {
                continue;
            }
            nodes[p] = nodes[sibling].clone();
            changed[p] = true;
        }
    }
    // Compact copy, leaves numbered in depth-first order.
    let mut count = vec![0usize; nodes.len()];
    (0..n).for_each(|i| count[route(&nodes, ds, i)] += 1);
    let mut out = Tree {
        nodes: Vec::new(),
        leaf_values: Vec::new(),
        n_outputs: 1,
    };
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
    let mut leaf_of_node = vec![usize::MAX; nodes.len()];
    for &i in &order {
        let old = &nodes[i];
        let mut node = Node {
            split: old.split.clone(),
            left: 0,
            right: 0,
            leaf: 0,
            n_samples: 0,
            weight: 0.0,
            gain: old.gain,
        };
        if old.split.is_some() {
            node.left = new_id[old.left as usize] as u32;
            node.right = new_id[old.right as usize] as u32;
        } else {
            leaf_of_node[i] = out.leaf_values.len();
            node.leaf = leaf_of_node[i] as u32;
            node.n_samples = count[i] as u32;
            node.weight = count[i] as f64;
            node.gain = 0.0;
            out.leaf_values.push(count[i] as f64 / n as f64);
        }
        out.nodes.push(node);
    }
    // Internal node sizes: sums over their subtrees (children come later).
    for k in (0..out.nodes.len()).rev() {
        if out.nodes[k].split.is_some() {
            let (l, r) = (out.nodes[k].left as usize, out.nodes[k].right as usize);
            out.nodes[k].n_samples = out.nodes[l].n_samples + out.nodes[r].n_samples;
            out.nodes[k].weight = out.nodes[l].weight + out.nodes[r].weight;
        }
    }
    let rows = (0..n).map(|i| leaf_of_node[route(&nodes, ds, i)]).collect();
    (out, rows)
}

/// The region of every leaf: per numerical feature its interval `(low, high]`,
/// per categorical feature the admissible categories, and per feature whether
/// missing values (sent the default way of every split) reach it.
struct Region {
    low: Vec<f64>,
    high: Vec<f64>,
    admits: Vec<Vec<bool>>,
    missing: Vec<bool>,
}

fn regions(tree: &Tree, specs: &[FeatureSpec]) -> Vec<Region> {
    let root = Region {
        low: vec![f64::NEG_INFINITY; specs.len()],
        high: vec![f64::INFINITY; specs.len()],
        admits: specs
            .iter()
            .map(|s| match s.kind {
                FeatureKind::Categorical { cardinality } => vec![true; cardinality as usize],
                FeatureKind::Numerical => Vec::new(),
            })
            .collect(),
        missing: vec![true; specs.len()],
    };
    let n_leaves = tree.leaf_values.len();
    let mut out: Vec<Option<Region>> = (0..n_leaves).map(|_| None).collect();
    let mut stack = vec![(0usize, root)];
    while let Some((i, region)) = stack.pop() {
        let node = &tree.nodes[i];
        let Some(split) = &node.split else {
            out[node.leaf as usize] = Some(region);
            continue;
        };
        let j = split.feature as usize;
        let mut left = Region {
            low: region.low.clone(),
            high: region.high.clone(),
            admits: region.admits.clone(),
            missing: region.missing.clone(),
        };
        let mut right = region;
        left.missing[j] &= split.default_left;
        right.missing[j] &= !split.default_left;
        match &split.condition {
            SplitCondition::Numerical { threshold, .. } => {
                left.high[j] = left.high[j].min(*threshold);
                right.low[j] = right.low[j].max(*threshold);
            }
            SplitCondition::Categorical { codes_left, .. } => {
                for c in 0..left.admits[j].len() {
                    let goes_left = codes_left.contains(c);
                    left.admits[j][c] &= goes_left;
                    right.admits[j][c] &= !goes_left;
                }
            }
            // The discriminator grows axis-aligned trees only.
            SplitCondition::Oblique(_) => unreachable!("oblique split in an adversarial forest"),
        }
        stack.push((node.left as usize, left));
        stack.push((node.right as usize, right));
    }
    out.into_iter()
        .map(|r| r.expect("every leaf is reached"))
        .collect()
}

/// The smallest float above `x` (`f64::next_up`, stable after the MSRV).
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        x
    } else if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

/// Normal mass of `[a, b]` (standardized), accurate when it is small.
fn normal_mass(a: f64, b: f64) -> f64 {
    let cdf = |z: f64| {
        if z == f64::NEG_INFINITY {
            0.0
        } else if z == f64::INFINITY {
            1.0
        } else {
            norm_cdf(z)
        }
    };
    if b <= 0.0 {
        cdf(b) - cdf(a)
    } else if a >= 0.0 {
        cdf(-a) - cdf(-b)
    } else {
        1.0 - cdf(a) - cdf(-b)
    }
}

/// Draw from the standard normal truncated to `[a, b]`, `u` uniform in `[0, 1)`:
/// inverse CDF in whichever tail keeps precision.
fn truncated_normal(a: f64, b: f64, u: f64) -> f64 {
    if a > 0.0 {
        return -truncated_normal(-b, -a, 1.0 - u);
    }
    let cdf = |z: f64| {
        if z == f64::NEG_INFINITY {
            0.0
        } else if z == f64::INFINITY {
            1.0
        } else {
            norm_cdf(z)
        }
    };
    let (pa, upper_b) = (cdf(a), cdf(-b));
    let below_zero = 0.5 - pa; // mass of [a, min(b, 0)] when b >= 0
    if b <= 0.0 {
        let pb = cdf(b);
        return norm_ppf(pa + u * (pb - pa));
    }
    let total = below_zero + (0.5 - upper_b);
    let t = u * total;
    if t < below_zero {
        norm_ppf(pa + t)
    } else {
        -norm_ppf(upper_b + (total - t))
    }
}

impl AdversarialForest {
    /// Fit on unlabeled data (numerical and categorical features, missing
    /// values allowed).
    pub fn fit(ds: &Dataset<'_>, cfg: &ArfConfig) -> Result<Self> {
        validate(cfg)?;
        let (n, d) = (ds.n_rows(), ds.n_features());
        ensure_data!(d >= 1, "no features");
        ensure_data!(
            n >= 2 * cfg.min_samples_leaf,
            "an adversarial random forest with min_samples_leaf={} needs at least {} \
             samples, got n_samples={n}",
            cfg.min_samples_leaf,
            2 * cfg.min_samples_leaf
        );
        let specs = ds.specs();
        let real: Vec<Vec<f64>> = (0..d).map(|j| column_values(ds, j)).collect();
        for (spec, col) in specs.iter().zip(&real) {
            ensure_data!(
                col.iter().all(|v| !v.is_infinite()),
                "feature '{}' has infinite values",
                spec.name
            );
        }

        let mut rng = Rng::new(cfg.seed);
        // Round 0: the product of the marginals.
        let mut synthetic: Vec<Vec<f64>> = real
            .iter()
            .map(|col| (0..n).map(|_| col[rng.below(n)]).collect())
            .collect();
        let mut accuracies = Vec::new();
        let mut best: Option<(RandomForest, f64)> = None;
        for round in 0..=cfg.max_iter {
            let forest = discriminate(&specs, &real, &synthetic, cfg, rng.next_u64())?;
            let acc = forest.oob_score.unwrap_or(1.0);
            accuracies.push(acc);
            let improved = best.as_ref().is_none_or(|(_, a)| acc < *a);
            if !improved {
                break;
            }
            best = Some((forest, acc));
            if acc <= 0.5 + cfg.delta || round == cfg.max_iter {
                break;
            }
            let trees = &best.as_ref().expect("set above").0.trees;
            synthetic = resample(trees, ds, &real, &mut rng, cfg.n_jobs);
        }
        let forest = best.expect("at least one round").0;

        let threads = parallel::resolve_threads(cfg.n_jobs);
        let pruned: Vec<(Tree, Vec<usize>)> =
            parallel::map_indexed(forest.trees.len(), threads, |b| match &forest.trees[b] {
                TreeModel::Standard(t) => prune(t, ds, cfg.min_samples_leaf),
                TreeModel::Oblivious(_) => unreachable!("random forests grow standard trees"),
            });
        let (offsets, width) = layout(&specs);
        // Overall standard deviation of each numerical feature (observed values).
        let overall: Vec<Overall> = real
            .iter()
            .zip(&specs)
            .map(|(col, spec)| Overall::new(col, spec.kind))
            .collect();
        let leaves: Vec<Vec<f64>> = parallel::map_indexed(pruned.len(), threads, |b| {
            let (tree, rows) = &pruned[b];
            leaf_parameters(tree, rows, &specs, &real, &overall, cfg, &offsets, width)
        });
        let trees = pruned
            .into_iter()
            .map(|(t, _)| TreeModel::Standard(t))
            .collect();
        Ok(Self {
            specs,
            trees,
            leaves,
            accuracies,
            offsets,
            width,
        })
    }

    /// Rebuild a model from its parts (deserialization), checking their shapes.
    pub fn from_parts(
        specs: Vec<FeatureSpec>,
        trees: Vec<TreeModel>,
        leaves: Vec<Vec<f64>>,
        accuracies: Vec<f64>,
    ) -> Result<Self> {
        let (offsets, width) = layout(&specs);
        let bad = |what: &str| BambooForestError::Format(format!("adversarial forest: {what}"));
        if trees.is_empty() || trees.len() != leaves.len() {
            return Err(bad("one leaf table per tree"));
        }
        for (tree, block) in trees.iter().zip(&leaves) {
            if !matches!(tree, TreeModel::Standard(_)) || block.len() != tree.n_leaves() * width {
                return Err(bad("leaf table size"));
            }
        }
        Ok(Self {
            specs,
            trees,
            leaves,
            accuracies,
            offsets,
            width,
        })
    }

    /// Log of the density at every row of `ds` (`-inf` where it is zero).
    pub fn log_density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let n = ds.n_rows();
        let mut out = vec![0.0; n];
        let threads = parallel::resolve_threads(n_jobs);
        let log_b = (self.trees.len() as f64).ln();
        parallel::for_each_chunk_mut(&mut out, CHUNK, threads, |ci, chunk| {
            let mut terms = vec![0.0; self.trees.len()];
            for (k, o) in chunk.iter_mut().enumerate() {
                let row = ci * CHUNK + k;
                for (b, tree) in self.trees.iter().enumerate() {
                    let l = tree.leaf_index(ds, row);
                    terms[b] = self.leaf_log_density(b, l, ds, row);
                }
                let m = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                *o = if m == f64::NEG_INFINITY {
                    m
                } else {
                    m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln() - log_b
                };
            }
        });
        Ok(out)
    }

    /// Density at every row of `ds`.
    pub fn density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        let mut v = self.log_density(ds, n_jobs)?;
        v.iter_mut().for_each(|x| *x = x.exp());
        Ok(v)
    }

    /// Log of coverage times the leaf density of row `row`, in leaf `l` of tree `b`.
    fn leaf_log_density(&self, b: usize, l: usize, ds: &Dataset<'_>, row: usize) -> f64 {
        let block = &self.leaves[b][l * self.width..(l + 1) * self.width];
        let mut acc = block[0].ln();
        for (j, spec) in self.specs.iter().enumerate() {
            let p = &block[self.offsets[j]..];
            let x = ds.column(j).value(row);
            acc += if x.is_nan() {
                p[0].ln()
            } else {
                match spec.kind {
                    FeatureKind::Numerical => {
                        let z = (x - p[3]) / p[4];
                        (1.0 - p[0]).ln() - 0.5 * z * z - p[5]
                    }
                    FeatureKind::Categorical { .. } => p[1 + x as usize].ln(),
                }
            };
            if acc == f64::NEG_INFINITY {
                break;
            }
        }
        acc
    }

    /// `n` rows drawn from the model, row-major `n x n_features` (category
    /// codes; NaN when missing). The draws depend on `seed` only, not on `n_jobs`.
    pub fn sample(&self, n: usize, seed: u64, n_jobs: i32) -> Vec<f64> {
        let d = self.specs.len();
        let mut out = vec![0.0; n * d];
        let cumulative: Vec<Vec<f64>> = self
            .leaves
            .iter()
            .map(|block| {
                let mut acc = 0.0;
                block
                    .chunks(self.width)
                    .map(|leaf| {
                        acc += leaf[0];
                        acc
                    })
                    .collect()
            })
            .collect();
        let threads = parallel::resolve_threads(n_jobs);
        parallel::for_each_chunk_mut(&mut out, CHUNK * d.max(1), threads, |ci, chunk| {
            let mut rng = Rng::new(seed).fork(ci as u64);
            for row in chunk.chunks_mut(d) {
                let b = rng.below(self.trees.len());
                let cum = &cumulative[b];
                let u = rng.next_f64() * cum.last().copied().unwrap_or(0.0);
                let l = cum.partition_point(|&c| c <= u).min(cum.len() - 1);
                let block = &self.leaves[b][l * self.width..(l + 1) * self.width];
                for (j, (o, spec)) in row.iter_mut().zip(&self.specs).enumerate() {
                    *o = self.draw(&block[self.offsets[j]..], spec.kind, &mut rng);
                }
            }
        });
        out
    }

    /// One value of a feature with parameters `p` (see the module docs).
    fn draw(&self, p: &[f64], kind: FeatureKind, rng: &mut Rng) -> f64 {
        if rng.next_f64() < p[0] {
            return f64::NAN;
        }
        match kind {
            FeatureKind::Numerical => {
                let (low, high, mean, std) = (p[1], p[2], p[3], p[4]);
                let z = truncated_normal((low - mean) / std, (high - mean) / std, rng.next_f64());
                let x = mean + std * z;
                // The interval is (low, high]: stay strictly above `low`.
                if x <= low {
                    next_up(low).min(high)
                } else {
                    x.min(high)
                }
            }
            FeatureKind::Categorical { cardinality } => {
                let probs = &p[1..1 + cardinality as usize];
                let total: f64 = probs.iter().sum();
                let mut u = rng.next_f64() * total;
                let mut last = 0;
                for (c, &q) in probs.iter().enumerate() {
                    if q > 0.0 {
                        last = c;
                        if u < q {
                            return c as f64;
                        }
                        u -= q;
                    }
                }
                last as f64
            }
        }
    }

    /// Number of trees.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Leaf index per (row, tree), row-major `n x n_trees`.
    pub fn apply(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        Ok(super::leaf_indices(&self.trees, ds, n_jobs))
    }
}

/// Statistics of a feature over all the real rows.
struct Overall {
    mean: f64,
    /// Standard deviation (`max(|mean|, 1)` for constant features).
    scale: f64,
    /// Share of missing values.
    missing: f64,
    /// Frequency of every category among the observed values (categorical
    /// features only).
    frequencies: Vec<f64>,
}

impl Overall {
    fn new(col: &[f64], kind: FeatureKind) -> Self {
        let obs: Vec<f64> = col.iter().copied().filter(|v| !v.is_nan()).collect();
        let n = obs.len().max(1) as f64;
        let mean = obs.iter().sum::<f64>() / n;
        let var = obs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let mut frequencies = Vec::new();
        if let FeatureKind::Categorical { cardinality } = kind {
            frequencies = vec![0.0; cardinality as usize];
            obs.iter().for_each(|&v| frequencies[v as usize] += 1.0 / n);
        }
        Self {
            mean,
            scale: if var > 0.0 {
                var.sqrt()
            } else {
                mean.abs().max(1.0)
            },
            missing: 1.0 - obs.len() as f64 / col.len().max(1) as f64,
            frequencies,
        }
    }
}

/// Parameters of every leaf of one pruned tree (module docs), from the real
/// rows `rows[i]` of every training row `i`.
#[allow(clippy::too_many_arguments)]
fn leaf_parameters(
    tree: &Tree,
    rows: &[usize],
    specs: &[FeatureSpec],
    real: &[Vec<f64>],
    overall: &[Overall],
    cfg: &ArfConfig,
    offsets: &[usize],
    width: usize,
) -> Vec<f64> {
    let n_leaves = tree.leaf_values.len();
    let members = Members::new(n_leaves, rows.iter().copied());
    let regions = regions(tree, specs);
    let mut out = vec![0.0; n_leaves * width];
    for (l, region) in regions.iter().enumerate() {
        let block = &mut out[l * width..(l + 1) * width];
        block[0] = tree.leaf_values[l];
        let leaf = members.leaf(l);
        let size = leaf.len() as f64;
        let alpha = cfg.smoothing;
        for (j, spec) in specs.iter().enumerate() {
            let p = &mut block[offsets[j]..];
            let values = leaf.iter().map(|&i| real[j][i as usize]);
            let observed: Vec<f64> = values.filter(|v| !v.is_nan()).collect();
            let n_missing = size - observed.len() as f64;
            // m-estimates: `alpha` pseudo-rows spread by the overall frequencies.
            // Leaves that missing values cannot reach get none.
            let mut p_missing = if region.missing[j] {
                (n_missing + alpha * overall[j].missing) / (size + alpha)
            } else {
                0.0
            };
            // Prior weight of every category the leaf admits (normalised below).
            let prior: Vec<f64> = match spec.kind {
                FeatureKind::Categorical { .. } => overall[j]
                    .frequencies
                    .iter()
                    .zip(&region.admits[j])
                    .map(|(&f, &a)| if a { f } else { 0.0 })
                    .collect(),
                FeatureKind::Numerical => Vec::new(),
            };
            let prior_total: f64 = prior.iter().sum();
            let pseudo = match spec.kind {
                FeatureKind::Categorical { .. } if prior_total == 0.0 => 0.0,
                _ => alpha,
            };
            if observed.is_empty() && pseudo == 0.0 {
                // Nothing observed and no prior: only a missing value fits here.
                p_missing = 1.0;
            }
            p[0] = p_missing;
            match spec.kind {
                FeatureKind::Numerical => {
                    let (low, high) = (region.low[j], region.high[j]);
                    let m = observed.len();
                    let (mean, std) = if m == 0 {
                        // The feature's overall distribution, centred inside the interval.
                        let mean = if overall[j].mean > low && overall[j].mean <= high {
                            overall[j].mean
                        } else if overall[j].mean <= low {
                            if high.is_finite() {
                                0.5 * (low + high)
                            } else {
                                low + overall[j].scale
                            }
                        } else if low.is_finite() {
                            0.5 * (low + high)
                        } else {
                            high
                        };
                        (mean, overall[j].scale)
                    } else {
                        let mean = observed.iter().sum::<f64>() / m as f64;
                        let var = if m >= 2 {
                            observed.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                                / (m - 1) as f64
                        } else {
                            0.0
                        };
                        (mean, var.sqrt().max(STD_FLOOR * overall[j].scale))
                    };
                    let mass = normal_mass((low - mean) / std, (high - mean) / std);
                    p[1] = low;
                    p[2] = high;
                    p[3] = mean;
                    p[4] = std;
                    p[5] = std.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln() + mass.ln();
                }
                FeatureKind::Categorical { cardinality } => {
                    let card = cardinality as usize;
                    let mut counts = vec![0.0; card];
                    for &v in &observed {
                        counts[v as usize] += 1.0;
                    }
                    let total = observed.len() as f64 + pseudo;
                    for c in 0..card {
                        let prior_c = if pseudo > 0.0 {
                            pseudo * prior[c] / prior_total
                        } else {
                            0.0
                        };
                        p[1 + c] = if total > 0.0 {
                            (1.0 - p_missing) * (counts[c] + prior_c) / total
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two correlated Gaussian clusters plus a categorical column that names
    /// the cluster (90% of the time), with 5% missing values.
    fn mixed(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let k = rng.below(2);
            let shift = if k == 0 { -2.0 } else { 2.0 };
            let z = rng.normal();
            a.push(shift + z);
            b.push(if rng.next_f64() < 0.05 {
                f64::NAN
            } else {
                shift + 0.8 * z + 0.6 * rng.normal()
            });
            let label = if rng.next_f64() < 0.9 { k } else { 1 - k };
            c.push(label as f64);
        }
        (a, b, c)
    }

    fn dataset<'a>(a: &'a [f64], b: &'a [f64], c: &'a [f64]) -> Dataset<'a> {
        let mut ds = Dataset::new();
        ds.push("a", ColumnData::Numerical(NumericView::from_f64(a)))
            .unwrap();
        ds.push("b", ColumnData::Numerical(NumericView::from_f64(b)))
            .unwrap();
        let cat = CategoricalView::new(NumericBuffer::F64(c), 0, 1, c.len(), 2).unwrap();
        ds.push("c", ColumnData::Categorical(cat)).unwrap();
        ds
    }

    #[test]
    fn next_up_steps_one_ulp() {
        for x in [-2.5, -0.0, 0.0, 1e-300, 3.0, f64::MAX, f64::NEG_INFINITY] {
            assert!(next_up(x) > x, "{x}");
        }
        assert_eq!(next_up(1.0), 1.0 + f64::EPSILON);
        assert_eq!(next_up(-1.0), -1.0 + f64::EPSILON / 2.0);
    }

    #[test]
    fn truncated_normal_stays_in_bounds_and_matches_the_mass() {
        let mut rng = Rng::new(1);
        for &(a, b) in &[
            (-1.0, 2.0),
            (0.5, 3.0),
            (-8.0, -6.0),
            (6.0, 7.0),
            (-0.01, 0.01),
        ] {
            let n = 20_000;
            let xs: Vec<f64> = (0..n)
                .map(|_| truncated_normal(a, b, rng.next_f64()))
                .collect();
            assert!(
                xs.iter().all(|&x| x >= a - 1e-9 && x <= b + 1e-9),
                "[{a}, {b}]"
            );
            // Fraction below the midpoint vs the exact conditional probability.
            let mid = 0.5 * (a + b);
            let frac = xs.iter().filter(|&&x| x <= mid).count() as f64 / n as f64;
            let expect = normal_mass(a, mid) / normal_mass(a, b);
            assert!(
                (frac - expect).abs() < 0.015,
                "[{a}, {b}]: {frac} vs {expect}"
            );
        }
        assert!((normal_mass(f64::NEG_INFINITY, f64::INFINITY) - 1.0).abs() < 1e-15);
        assert!((normal_mass(-1.0, 1.0) - 0.682_689_492_137_085_9).abs() < 1e-12);
    }

    #[test]
    fn fits_mixed_data_and_its_density_integrates_to_one() {
        let (a, b, c) = mixed(2000, 3);
        let ds = dataset(&a, &b, &c);
        let cfg = ArfConfig::default();
        let m = AdversarialForest::fit(&ds, &cfg).unwrap();
        assert!(!m.accuracies.is_empty());
        assert!(m.accuracies[0] > 0.6, "{:?}", m.accuracies);
        // Every pruned leaf has enough real rows, and coverages sum to one.
        for (tree, block) in m.trees.iter().zip(&m.leaves) {
            let TreeModel::Standard(t) = tree else {
                panic!()
            };
            assert!(
                t.nodes
                    .iter()
                    .all(|n| n.split.is_some() || n.n_samples as usize >= cfg.min_samples_leaf)
            );
            let total: f64 = block.chunks(m.width).map(|l| l[0]).sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
        // Integrate over a grid of (a, b) for each category, plus the missing-b
        // mass: the total is one.
        let (lo, hi, k) = (-9.0, 9.0, 240usize);
        let h = (hi - lo) / k as f64;
        let mut ga = Vec::new();
        let mut gb = Vec::new();
        let mut gc = Vec::new();
        for cat in 0..2 {
            for i in 0..k {
                for jj in 0..=k {
                    ga.push(lo + (i as f64 + 0.5) * h);
                    // The last column holds the missing value of b.
                    gb.push(if jj == k {
                        f64::NAN
                    } else {
                        lo + (jj as f64 + 0.5) * h
                    });
                    gc.push(cat as f64);
                }
            }
        }
        let grid = dataset(&ga, &gb, &gc);
        let dens = m.density(&grid, 1).unwrap();
        let mut total = 0.0;
        for (idx, v) in dens.iter().enumerate() {
            total += if idx % (k + 1) == k { v * h } else { v * h * h };
        }
        assert!((total - 1.0).abs() < 0.02, "integral {total}");
    }

    #[test]
    fn samples_look_like_the_data_and_do_not_depend_on_threads() {
        let (a, b, c) = mixed(3000, 4);
        let ds = dataset(&a, &b, &c);
        let m = AdversarialForest::fit(&ds, &ArfConfig::default()).unwrap();
        let s1 = m.sample(5000, 7, 1);
        let s8 = m.sample(5000, 7, 8);
        assert_eq!(
            s1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let rows: Vec<&[f64]> = s1.chunks(3).collect();
        let missing = rows.iter().filter(|r| r[1].is_nan()).count() as f64 / 5000.0;
        assert!((missing - 0.05).abs() < 0.02, "missing share {missing}");
        // Correlation of a and b, and agreement of the category with the sign of a.
        let pairs: Vec<(f64, f64)> = rows
            .iter()
            .filter(|r| !r[1].is_nan())
            .map(|r| (r[0], r[1]))
            .collect();
        let corr = |p: &[(f64, f64)]| {
            let n = p.len() as f64;
            let (ma, mb) = (
                p.iter().map(|x| x.0).sum::<f64>() / n,
                p.iter().map(|x| x.1).sum::<f64>() / n,
            );
            let cov = p.iter().map(|x| (x.0 - ma) * (x.1 - mb)).sum::<f64>();
            let va = p.iter().map(|x| (x.0 - ma).powi(2)).sum::<f64>();
            let vb = p.iter().map(|x| (x.1 - mb).powi(2)).sum::<f64>();
            cov / (va * vb).sqrt()
        };
        let real: Vec<(f64, f64)> = a
            .iter()
            .zip(&b)
            .filter(|p| !p.1.is_nan())
            .map(|(x, y)| (*x, *y))
            .collect();
        let (cs, cr) = (corr(&pairs), corr(&real));
        assert!((cs - cr).abs() < 0.08, "sampled corr {cs} vs real {cr}");
        let agree = rows
            .iter()
            .filter(|r| (r[0] > 0.0) == (r[2] == 1.0))
            .count() as f64
            / 5000.0;
        assert!(agree > 0.8, "category agrees with the cluster {agree}");
        assert!(rows.iter().all(|r| r[2] == 0.0 || r[2] == 1.0));
        // Held-out log-likelihood beats the product of the marginals' fit.
        let (ta, tb, tc) = mixed(2000, 5);
        let test = dataset(&ta, &tb, &tc);
        let ll: f64 = m.log_density(&test, 2).unwrap().iter().sum::<f64>() / 2000.0;
        assert!(ll.is_finite() && ll > -4.2, "held-out log-likelihood {ll}");
    }

    fn two<'a>(x: &'a [f64], z: &'a [f64]) -> Dataset<'a> {
        let mut ds = Dataset::new();
        ds.push("x", ColumnData::Numerical(NumericView::from_f64(x)))
            .unwrap();
        let cat = CategoricalView::new(NumericBuffer::F64(z), 0, 1, z.len(), 3).unwrap();
        ds.push("z", ColumnData::Categorical(cat)).unwrap();
        ds
    }

    #[test]
    fn missing_values_and_smoothing_keep_the_mass() {
        // One numerical feature with 20% missing values and one categorical
        // feature: the density over the values, plus the mass of the missing
        // values, is one whatever the smoothing.
        let mut rng = Rng::new(9);
        let n = 2000;
        let x: Vec<f64> = (0..n)
            .map(|_| {
                if rng.next_f64() < 0.2 {
                    f64::NAN
                } else {
                    2.0 * rng.normal()
                }
            })
            .collect();
        let z: Vec<f64> = (0..n).map(|_| rng.below(3) as f64).collect();
        let ds = two(&x, &z);
        let (lo, hi, k) = (-30.0, 30.0, 60_000usize);
        let h = (hi - lo) / k as f64;
        let mut gx = Vec::new();
        let mut gz = Vec::new();
        for c in 0..3 {
            for i in 0..=k {
                gx.push(if i == k {
                    f64::NAN
                } else {
                    lo + (i as f64 + 0.5) * h
                });
                gz.push(c as f64);
            }
        }
        let grid = two(&gx, &gz);
        for smoothing in [0.0, 0.5, 50.0] {
            let cfg = ArfConfig {
                n_trees: 20,
                smoothing,
                ..ArfConfig::default()
            };
            let m = AdversarialForest::fit(&ds, &cfg).unwrap();
            let d = m.density(&grid, 4).unwrap();
            let total: f64 = d
                .iter()
                .enumerate()
                .map(|(i, v)| if i % (k + 1) == k { *v } else { v * h })
                .sum();
            assert!((total - 1.0).abs() < 1e-3, "smoothing {smoothing}: {total}");
            if smoothing > 1.0 {
                continue;
            }
            // The samples keep the share of missing values (a heavy smoothing
            // pulls the leaves holding mostly missing values to the overall share).
            let s = m.sample(20_000, 1, 4);
            let missing = s.chunks(2).filter(|r| r[0].is_nan()).count() as f64 / 20_000.0;
            assert!(
                (missing - 0.2).abs() < 0.02,
                "smoothing {smoothing}: {missing}"
            );
        }
    }

    #[test]
    fn validates_parameters_and_data() {
        let (a, b, c) = mixed(50, 1);
        let ds = dataset(&a, &b, &c);
        let bad = ArfConfig {
            delta: 0.5,
            ..ArfConfig::default()
        };
        assert!(AdversarialForest::fit(&ds, &bad).is_err());
        let few = ArfConfig {
            min_samples_leaf: 30,
            ..ArfConfig::default()
        };
        let err = AdversarialForest::fit(&ds, &few).unwrap_err().to_string();
        assert!(err.contains("needs at least 60 samples"), "{err}");
        let inf = [
            1.0,
            f64::INFINITY,
            0.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            1.5,
        ];
        let mut ds = Dataset::new();
        ds.push("x", ColumnData::Numerical(NumericView::from_f64(&inf)))
            .unwrap();
        let cfg = ArfConfig {
            min_samples_leaf: 2,
            ..ArfConfig::default()
        };
        assert!(AdversarialForest::fit(&ds, &cfg).is_err());
    }
}
