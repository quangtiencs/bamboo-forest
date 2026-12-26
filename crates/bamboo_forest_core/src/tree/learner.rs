//! The histogram tree learner shared by every supervised model.
//!
//! Input: binned features, per-sample gradients/hessians with `K` outputs and the
//! list of training rows (duplicates allowed, e.g. bootstrap). Output: a
//! [`TreeModel`] whose leaves hold Newton values `-G / (H + λ2)`.

use std::collections::VecDeque;

use super::bitset::Bitset;
use super::config::{Bounds, GrowthPolicy, Interactions, LeafEstimation, TreeConfig};
use super::histogram::{self, Histogram};
use super::model::{Node, ObliviousTree, Split, SplitCondition, Tree, TreeModel};
use super::oblique::{self, ObliqueBasis, Projection};
use super::split::{
    Candidate, CandidateKind, SplitContext, bounded_score, constrained_gain, leaf_value_1,
    leaf_values, score,
};
use crate::binning::{BinColumn, BinnedMatrix, FeatureBins};
use crate::collective::{Local, Reducer};
use crate::rng::Rng;

/// Per-sample gradients and hessians, row-major `n_rows x k`.
#[derive(Debug, Clone, Copy)]
pub struct Gradients<'a> {
    pub k: usize,
    pub grad: &'a [f64],
    pub hess: &'a [f64],
}

/// Data shared by all trees of a model.
#[derive(Debug, Clone, Copy)]
pub struct GrowContext<'a> {
    pub bins: &'a BinnedMatrix,
    pub feature_bins: &'a [FeatureBins],
    pub threads: usize,
    /// Sparse oblique splits (`None`: axis-aligned only).
    pub oblique: Option<&'a ObliqueBasis>,
}

fn totals(rows: &[u32], g: &Gradients<'_>) -> Vec<f64> {
    let k = g.k;
    let mut t = vec![0.0; 2 * k + 1];
    if k == 1 {
        let (mut sg, mut sh) = (0.0, 0.0);
        for &r in rows {
            sg += g.grad[r as usize];
            sh += g.hess[r as usize];
        }
        t[0] = sg;
        t[1] = sh;
    } else {
        for &r in rows {
            let r = r as usize;
            for j in 0..k {
                t[j] += g.grad[r * k + j];
                t[k + j] += g.hess[r * k + j];
            }
        }
    }
    t[2 * k] = rows.len() as f64;
    t
}

/// Convert a bin-space candidate into a split with raw thresholds / codes.
pub(crate) fn to_split(c: &Candidate, fb: &FeatureBins) -> Split {
    if let CandidateKind::Oblique(p) = &c.kind {
        return Split {
            feature: c.feature as u32,
            condition: SplitCondition::Oblique(p.clone()),
            default_left: c.default_left,
            missing_bin: 0,
        };
    }
    let missing_bin = (fb.n_bins() - 1) as u32;
    let condition = match (&c.kind, fb) {
        (CandidateKind::Numerical { bin }, FeatureBins::Numerical { edges }) => {
            SplitCondition::Numerical {
                bin_threshold: *bin as u32,
                threshold: edges[*bin],
            }
        }
        (
            CandidateKind::Categorical { bins_left },
            FeatureBins::Categorical {
                code_to_bin,
                n_value_bins,
            },
        ) => {
            let mut codes_left = Bitset::with_capacity(code_to_bin.len());
            for (code, &b) in code_to_bin.iter().enumerate() {
                let left = if b == *n_value_bins {
                    c.default_left
                } else {
                    bins_left.contains(b as usize)
                };
                if left {
                    codes_left.insert(code);
                }
            }
            SplitCondition::Categorical {
                bins_left: bins_left.clone(),
                codes_left,
            }
        }
        _ => unreachable!("candidate kind always matches feature kind"),
    };
    Split {
        feature: c.feature as u32,
        condition,
        default_left: c.default_left,
        missing_bin,
    }
}

/// `table[b] = 1` when bin `b` goes left, for u8 columns (at most 256 bins).
fn left_table(c: &Candidate, missing: usize) -> [u8; 256] {
    let mut t = [0u8; 256];
    for (b, v) in t.iter_mut().enumerate() {
        *v = u8::from(c.bin_goes_left(b, missing));
    }
    t
}

/// Stable branchless split of `src` into `left` (in place in `dst`, which may
/// alias `src` position by position) and `right`; returns the left count.
#[inline]
fn split_u8(src_dst: &mut [u32], col: &[u8], table: &[u8; 256], right: &mut [u32]) -> usize {
    let (mut nl, mut nr) = (0usize, 0usize);
    for i in 0..src_dst.len() {
        let r = src_dst[i];
        let l = table[col[r as usize] as usize] as usize;
        src_dst[nl] = r;
        right[nr] = r;
        nl += l;
        nr += 1 - l;
    }
    nl
}

/// Partition `rows` in place: rows going left first. Returns the left count.
fn partition(rows: &mut [u32], c: &Candidate, bins: &BinnedMatrix) -> usize {
    if let CandidateKind::Oblique(p) = &c.kind {
        let mut right = Vec::new();
        let mut nl = 0;
        for i in 0..rows.len() {
            let r = rows[i];
            if p.goes_left(p.value_binned(bins, r as usize), c.default_left) {
                rows[nl] = r;
                nl += 1;
            } else {
                right.push(r);
            }
        }
        rows[nl..].copy_from_slice(&right);
        return nl;
    }
    let col = &bins.columns[c.feature];
    let missing = bins.n_bins[c.feature] - 1;
    if let BinColumn::U8(v) = col {
        let table = left_table(c, missing);
        let mut right = vec![0u32; rows.len()];
        let nl = split_u8(rows, v, &table, &mut right);
        let nr = rows.len() - nl;
        rows[nl..].copy_from_slice(&right[..nr]);
        return nl;
    }
    let mut right = Vec::new();
    let mut nl = 0;
    for i in 0..rows.len() {
        let r = rows[i];
        if c.bin_goes_left(col.get(r as usize), missing) {
            rows[nl] = r;
            nl += 1;
        } else {
            right.push(r);
        }
    }
    rows[nl..].copy_from_slice(&right);
    nl
}

/// [`partition`] in parallel over row chunks. The partition is stable, so the
/// result is identical to the sequential one for any number of threads.
fn partition_parallel(
    rows: &mut [u32],
    c: &Candidate,
    bins: &BinnedMatrix,
    threads: usize,
) -> usize {
    const MIN_CHUNK: usize = 1 << 14;
    if threads <= 1 || rows.len() < 2 * MIN_CHUNK {
        return partition(rows, c, bins);
    }
    let chunk = rows.len().div_ceil(threads * 2).max(MIN_CHUNK);
    let src: &[u32] = rows;
    let parts = crate::parallel::map_indexed(rows.len().div_ceil(chunk), threads, |i| {
        let mut left = src[i * chunk..((i + 1) * chunk).min(src.len())].to_vec();
        let nl = partition(&mut left, c, bins);
        let right = left.split_off(nl);
        (left, right)
    });
    let nl: usize = parts.iter().map(|(l, _)| l.len()).sum();
    let (mut a, mut b) = (0, nl);
    for (l, r) in &parts {
        rows[a..a + l.len()].copy_from_slice(l);
        rows[b..b + r.len()].copy_from_slice(r);
        a += l.len();
        b += r.len();
    }
    nl
}

/// Gradient / hessian / count totals of a node, read from its histogram of
/// `feature` (every row falls in exactly one bin, the missing bin included).
fn totals_from_histogram(h: &Histogram, feature: usize, k: usize) -> Vec<f64> {
    let s = 2 * k + 1;
    let hf = h.feature(feature).expect("full histograms");
    let mut t = vec![0.0; s];
    for b in hf.chunks_exact(s) {
        for i in 0..s {
            t[i] += b[i];
        }
    }
    t
}

/// Whether the rows of a node fall in more than one bin of each feature of `fs`,
/// over every worker's rows: the bin range of this worker's `rows` is reduced
/// (one reduction for all of `fs`).
fn varies_everywhere(
    bins: &BinnedMatrix,
    fs: &[usize],
    rows: &[u32],
    red: &dyn Reducer,
    threads: usize,
) -> Vec<bool> {
    let m = fs.len();
    let threads = if rows.len().saturating_mul(m) < 1 << 16 {
        1
    } else {
        threads
    };
    let ranges = crate::parallel::map_indexed(m, threads, |i| {
        let col = &bins.columns[fs[i]];
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &r in rows {
            let b = col.get(r as usize);
            lo = lo.min(b);
            hi = hi.max(b);
        }
        (lo, hi)
    });
    // Minima, then negated maxima: one element-wise minimum.
    let mut buf = vec![f64::INFINITY; 2 * m];
    if !rows.is_empty() {
        for (i, &(lo, hi)) in ranges.iter().enumerate() {
            buf[i] = lo as f64;
            buf[m + i] = -(hi as f64);
        }
    }
    red.min(&mut buf);
    // NaN (a failed reduction) compares false: nothing varies.
    (0..m).map(|i| buf[i] < -buf[m + i]).collect()
}

/// Whether `rows` fall in more than one bin of `column` (a split can separate them).
fn varies(column: &BinColumn, rows: &[u32]) -> bool {
    let Some((&first, rest)) = rows.split_first() else {
        return false;
    };
    let b = column.get(first as usize);
    rest.iter().any(|&r| column.get(r as usize) != b)
}

/// Features evaluated at a node: `max_features` of the `n`, drawn among the
/// `allowed` ones (by interaction constraints) when given.
fn candidate_features(
    n: usize,
    cfg: &TreeConfig,
    allowed: Option<Vec<usize>>,
    rng: &mut Rng,
) -> Vec<usize> {
    let m = cfg.max_features.resolve(n);
    match allowed {
        None if m >= n => (0..n).collect(),
        None => {
            let mut f = rng.sample_indices(n, m);
            f.sort_unstable();
            f
        }
        Some(a) if m >= a.len() => a,
        Some(a) => {
            let mut f: Vec<usize> = rng
                .sample_indices(a.len(), m)
                .into_iter()
                .map(|i| a[i])
                .collect();
            f.sort_unstable();
            f
        }
    }
}

/// Replace `best` by the best split of `projections` (thresholds on the node's
/// projected values) when it gains more.
#[allow(clippy::too_many_arguments)]
fn eval_projections(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    ob: &ObliqueBasis,
    split_ctx: &SplitContext<'_>,
    g: &Gradients<'_>,
    node_rows: &[u32],
    total: &[f64],
    bounds: Bounds,
    projections: Vec<Projection>,
    rng: &mut Rng,
    best: &mut Option<Candidate>,
) {
    let k = g.k;
    // Per-candidate generators keep the result independent of the thread count.
    let seeds: Vec<u64> = projections.iter().map(|_| rng.next_u64()).collect();
    let work = node_rows.len() * projections.iter().map(|p| p.features.len()).sum::<usize>();
    let threads = if work < 1 << 15 { 1 } else { ctx.threads };
    let found = crate::parallel::map_indexed(projections.len(), threads, |i| {
        let mut proj_rng = Rng::new(seeds[i]);
        oblique::best_threshold(
            split_ctx,
            &projections[i],
            ctx.bins,
            node_rows,
            g,
            total,
            bounds,
            ob.max_buckets,
            &mut proj_rng,
        )
    });
    for (p, found) in projections.into_iter().zip(found) {
        if let Some((gain, threshold, default_left)) = found
            && gain > cfg.min_gain
            && gain > 1e-12 * total[2 * k]
            && best.as_ref().is_none_or(|b| gain > b.gain)
        {
            *best = Some(Candidate {
                feature: p.features[0] as usize,
                kind: CandidateKind::Oblique(Box::new(Projection { threshold, ..p })),
                default_left,
                gain,
            });
        }
    }
}

/// Grow one tree.
pub fn grow_tree(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    g: &Gradients<'_>,
    rows: Vec<u32>,
    rng: &mut Rng,
) -> TreeModel {
    grow_tree_partitioned(cfg, ctx, g, rows, rng).0
}

/// Training rows grouped by the leaf they reached: `rows[start..end]` for every
/// `(leaf, start, end)`. With honest leaves only the structure rows are listed.
#[derive(Debug, Default)]
pub struct LeafPartition {
    pub rows: Vec<u32>,
    pub leaves: Vec<(u32, usize, usize)>,
}

impl LeafPartition {
    /// Number of rows covered.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Grow one tree and return which training rows ended in which leaf (lets
/// boosting update its scores without traversing the tree).
pub fn grow_tree_partitioned(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    g: &Gradients<'_>,
    rows: Vec<u32>,
    rng: &mut Rng,
) -> (TreeModel, LeafPartition) {
    grow_tree_reduced(cfg, ctx, g, rows, rng, &Local)
}

/// [`grow_tree_partitioned`] on a shard of the rows: every statistic a decision
/// depends on is reduced across workers with `red` (see [`crate::collective`]),
/// so every worker grows the same tree. Honest leaves are not available when
/// `red` is distributed (the caller rejects them).
pub fn grow_tree_reduced(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    g: &Gradients<'_>,
    mut rows: Vec<u32>,
    rng: &mut Rng,
    red: &dyn Reducer,
) -> (TreeModel, LeafPartition) {
    let estimate_rows = match cfg.leaf_estimation {
        LeafEstimation::Shared => None,
        LeafEstimation::Honest(_) if red.is_distributed() => None,
        LeafEstimation::Honest(frac) if rows.len() >= 4 => {
            rng.shuffle(&mut rows);
            let n_est = ((rows.len() as f64) * frac).round() as usize;
            let n_est = n_est.clamp(1, rows.len() - 1);
            let est = rows.drain(..n_est).collect::<Vec<_>>();
            Some(est)
        }
        LeafEstimation::Honest(_) => None,
    };
    // Value range of every leaf under monotone constraints (leaf-indexed).
    let mut leaf_bounds = Vec::new();
    let mut part = LeafPartition::default();
    let mut model = match cfg.growth {
        GrowthPolicy::Oblivious => TreeModel::Oblivious(grow_oblivious(
            cfg,
            ctx,
            g,
            rows,
            rng,
            &mut leaf_bounds,
            &mut part,
            red,
        )),
        _ => TreeModel::Standard(grow_standard(
            cfg,
            ctx,
            g,
            rows,
            rng,
            &mut leaf_bounds,
            &mut part,
            red,
        )),
    };
    if let Some(est) = estimate_rows {
        reestimate_leaves(&mut model, cfg, ctx.bins, g, &est, &leaf_bounds);
    }
    (model, part)
}

/// Clamp a single-output leaf value to its monotone-constraint range.
#[inline]
fn clamp_leaf(values: &mut [f64], bounds: Bounds) {
    if let [v] = values {
        *v = bounds.clamp(*v);
    }
}

/// Recompute leaf values from held-out rows (honest estimation). Leaves without
/// held-out rows keep their structure-based value.
fn reestimate_leaves(
    model: &mut TreeModel,
    cfg: &TreeConfig,
    bins: &BinnedMatrix,
    g: &Gradients<'_>,
    rows: &[u32],
    leaf_bounds: &[Bounds],
) {
    let k = g.k;
    let s = 2 * k + 1;
    let n_leaves = model.n_leaves();
    let mut acc = vec![0.0; n_leaves * s];
    for &r in rows {
        let r = r as usize;
        let leaf = model.leaf_index_binned(bins, r);
        let e = &mut acc[leaf * s..(leaf + 1) * s];
        for j in 0..k {
            e[j] += g.grad[r * k + j];
            e[k + j] += g.hess[r * k + j];
        }
        e[2 * k] += 1.0;
    }
    let vals = model.leaf_values_mut();
    let mut out = vec![0.0; k];
    for leaf in 0..n_leaves {
        let e = &acc[leaf * s..(leaf + 1) * s];
        if e[2 * k] > 0.0 {
            leaf_values(e, k, cfg.l1, cfg.l2, &mut out);
            clamp_leaf(&mut out, leaf_bounds[leaf]);
            vals[leaf * k..(leaf + 1) * k].copy_from_slice(&out);
        }
    }
}

struct Open {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    total: Vec<f64>,
    hist: Option<Histogram>,
    best: Option<Candidate>,
    bounds: Bounds,
    /// Interaction groups still open on the path (unused without constraints).
    active: Vec<u32>,
}

fn grow_standard(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    g: &Gradients<'_>,
    mut rows: Vec<u32>,
    rng: &mut Rng,
    leaf_bounds: &mut Vec<Bounds>,
    leaf_rows: &mut LeafPartition,
    red: &dyn Reducer,
) -> Tree {
    let k = g.k;
    let bins = ctx.bins;
    let n_features = bins.n_features();
    // Oblique nodes build histograms for their few axis-aligned candidates only.
    let full_hist = cfg.max_features.resolve(n_features) >= n_features;
    let all_features: Vec<usize> = (0..n_features).collect();
    let inter = Interactions::new(&cfg.interactions, n_features);
    let split_ctx = SplitContext { cfg, k };
    let max_depth = cfg.max_depth.unwrap_or(usize::MAX);

    let mut tree = Tree {
        nodes: Vec::new(),
        leaf_values: Vec::new(),
        n_outputs: k,
    };
    let new_node = |tree: &mut Tree, total: &[f64]| -> usize {
        tree.nodes.push(Node {
            split: None,
            left: 0,
            right: 0,
            leaf: 0,
            n_samples: total[2 * k] as u32,
            weight: total[k],
            gain: 0.0,
        });
        tree.nodes.len() - 1
    };

    // Evaluate the best split of an open node (fills hist + best).
    let dist = red.is_distributed();
    let evaluate = |open: &mut Open, rows: &[u32], rng: &mut Rng| {
        // Rows in the node over every worker (this worker's count when alone).
        let count = open.total[2 * k] as usize;
        if open.depth >= max_depth
            || count < cfg.min_samples_split
            || count < 2 * cfg.min_samples_leaf
        {
            open.best = None;
            return;
        }
        let allowed = inter.as_ref().map(|it| it.allowed(&open.active));
        let pool = (!full_hist).then(|| allowed.clone().unwrap_or_else(|| all_features.clone()));
        let mut features = candidate_features(n_features, cfg, allowed, rng);
        let node_rows = &rows[open.start..open.end];
        if let Some(pool) = pool {
            // Features constant in the node do not count towards `max_features`:
            // skip them and draw others (in random order) until that many varying
            // ones are found, so sparse or one-hot columns do not stop a tree early.
            // Distributed, whether a feature varies comes from the reduced bin
            // ranges (one reduction for the drawn features, one for the others if
            // needed), so every worker draws the same features.
            let target = features.len();
            let mut known = vec![false; if dist { n_features } else { 0 }];
            if dist {
                let v = varies_everywhere(bins, &features, node_rows, red, ctx.threads);
                features.iter().zip(v).for_each(|(&f, b)| known[f] = b);
            }
            let varies = |known: &[bool], f: &usize| {
                if dist {
                    known[*f]
                } else {
                    varies(&bins.columns[*f], node_rows)
                }
            };
            let mut chosen: Vec<usize> = features
                .iter()
                .copied()
                .filter(|f| varies(&known, f))
                .collect();
            if chosen.len() < target {
                let mut rest: Vec<usize> =
                    pool.into_iter().filter(|f| !features.contains(f)).collect();
                if dist {
                    let v = varies_everywhere(bins, &rest, node_rows, red, ctx.threads);
                    rest.iter().zip(v).for_each(|(&f, b)| known[f] = b);
                }
                let varies = |f: &usize| varies(&known, f);
                while chosen.len() < target && !rest.is_empty() {
                    let picks = rng.sample_indices(rest.len(), target - chosen.len());
                    let batch: Vec<usize> = picks.iter().map(|&p| rest[p]).collect();
                    rest.retain(|f| !batch.contains(f));
                    chosen.extend(batch.into_iter().filter(varies));
                }
                chosen.sort_unstable();
            }
            features = chosen;
        }
        if features.is_empty() {
            open.best = None;
            return;
        }
        let hist_ok = open.hist.as_ref().is_some_and(|h| h.has_all(&features));
        if !hist_ok {
            let fs = if full_hist { &all_features } else { &features };
            let mut h = histogram::build(bins, fs, node_rows, g, ctx.threads);
            histogram::reduce(std::slice::from_mut(&mut h), red);
            open.hist = Some(h);
        }
        let hist = open.hist.as_ref().expect("histogram was just built");
        // Per-feature generators keep the result independent of the thread count.
        let seeds: Vec<u64> = features.iter().map(|_| rng.next_u64()).collect();
        let total = &open.total;
        let bounds = open.bounds;
        let eval_feature = |i: usize| {
            let f = features[i];
            let h = hist.feature(f).expect("candidate feature histogram exists");
            let mut feature_rng = Rng::new(seeds[i]);
            split_ctx.best_for_feature(
                f,
                bins.is_categorical[f],
                h,
                total,
                bounds,
                &mut feature_rng,
            )
        };
        let work: usize = features.iter().map(|&f| bins.n_bins[f]).sum::<usize>() * k;
        let threads = if work < 1 << 15 { 1 } else { ctx.threads };
        let mut best: Option<Candidate> = None;
        for c in crate::parallel::map_indexed(features.len(), threads, eval_feature)
            .into_iter()
            .flatten()
        {
            if c.gain > cfg.min_gain
                && c.gain > 1e-12 * total[2 * k]
                && best.as_ref().is_none_or(|b| c.gain > b.gain)
            {
                best = Some(c);
            }
        }
        if let Some(ob) = ctx.oblique {
            // Oblique directions on top of the axis-aligned candidates.
            let pool: Vec<usize> = ob
                .numerical
                .iter()
                .copied()
                .filter(|&f| varies(&bins.columns[f], node_rows))
                .collect();
            let projections: Vec<Projection> = ob
                .sample(&pool, ob.n_directions(cfg), rng)
                .into_iter()
                .filter(|d| d.len() >= 2)
                .map(|d| ob.projection(&d))
                .collect();
            eval_projections(
                cfg,
                ctx,
                ob,
                &split_ctx,
                g,
                node_rows,
                total,
                bounds,
                projections,
                rng,
                &mut best,
            );
        }
        open.best = best;
        if !full_hist {
            open.hist = None;
        }
    };

    let mut root_total = totals(&rows, g);
    red.sum(&mut root_total);
    let root = new_node(&mut tree, &root_total);
    let mut root_open = Open {
        node: root,
        start: 0,
        end: rows.len(),
        depth: 0,
        total: root_total,
        hist: None,
        best: None,
        bounds: Bounds::NONE,
        active: inter.as_ref().map(Interactions::root).unwrap_or_default(),
    };
    evaluate(&mut root_open, &rows, rng);
    let mut frontier: VecDeque<Open> = VecDeque::from([root_open]);
    let mut n_leaves = 1usize;
    let max_leaves = cfg.max_leaves.unwrap_or(usize::MAX);
    let mut leaf_buf = vec![0.0; k];

    while !frontier.is_empty() {
        let pick = if cfg.max_leaves.is_none() {
            frontier.len() - 1 // DFS keeps the frontier (and memory) small
        } else if cfg.growth == GrowthPolicy::LeafWise {
            (0..frontier.len())
                .max_by(|&a, &b| {
                    let ga = frontier[a]
                        .best
                        .as_ref()
                        .map_or(f64::NEG_INFINITY, |c| c.gain);
                    let gb = frontier[b]
                        .best
                        .as_ref()
                        .map_or(f64::NEG_INFINITY, |c| c.gain);
                    ga.total_cmp(&gb).then(b.cmp(&a))
                })
                .expect("frontier is not empty")
        } else {
            0
        };
        let mut open = frontier.remove(pick).expect("valid index");
        let can_split = n_leaves < max_leaves && open.best.is_some();
        if !can_split {
            leaf_values(&open.total, k, cfg.l1, cfg.l2, &mut leaf_buf);
            clamp_leaf(&mut leaf_buf, open.bounds);
            leaf_bounds.push(open.bounds);
            let node = &mut tree.nodes[open.node];
            node.leaf = (tree.leaf_values.len() / k) as u32;
            leaf_rows.leaves.push((node.leaf, open.start, open.end));
            tree.leaf_values.extend_from_slice(&leaf_buf);
            continue;
        }
        let cand = open.best.take().expect("checked above");
        let nl = partition(&mut rows[open.start..open.end], &cand, bins);
        let mid = open.start + nl;
        let left_rows = &rows[open.start..mid];
        let right_rows = &rows[mid..open.end];
        let mut lt = totals(left_rows, g);
        let mut rt = totals(right_rows, g);
        if dist {
            let mut both = [lt, rt].concat();
            red.sum(&mut both);
            rt = both.split_off(2 * k + 1);
            lt = both;
        }
        // Subtraction trick: build the smaller child, derive the larger one.
        let (lh, rh) = match open.hist.take() {
            Some(parent) if full_hist => {
                if lt[2 * k] <= rt[2 * k] {
                    let mut small =
                        histogram::build(bins, &all_features, left_rows, g, ctx.threads);
                    histogram::reduce(std::slice::from_mut(&mut small), red);
                    let big = parent.subtract(&small);
                    (Some(small), Some(big))
                } else {
                    let mut small =
                        histogram::build(bins, &all_features, right_rows, g, ctx.threads);
                    histogram::reduce(std::slice::from_mut(&mut small), red);
                    let big = parent.subtract(&small);
                    (Some(big), Some(small))
                }
            }
            _ => (None, None),
        };
        let li = new_node(&mut tree, &lt);
        let ri = new_node(&mut tree, &rt);
        {
            let node = &mut tree.nodes[open.node];
            node.split = Some(to_split(&cand, &ctx.feature_bins[cand.feature]));
            node.left = li as u32;
            node.right = ri as u32;
            node.gain = cand.gain;
        }
        n_leaves += 1;
        let (left_bounds, right_bounds) = match cfg.monotone_of(cand.feature) {
            0 => (open.bounds, open.bounds),
            c => {
                let w = |t: &[f64]| open.bounds.clamp(leaf_value_1(t[0], t[1], cfg.l1, cfg.l2));
                open.bounds.children(c, w(&lt), w(&rt))
            }
        };
        let active = inter
            .as_ref()
            .map(|it| it.after(&open.active, cand.feature))
            .unwrap_or_default();
        let mut lo = Open {
            node: li,
            start: open.start,
            end: mid,
            depth: open.depth + 1,
            total: lt,
            hist: lh,
            best: None,
            bounds: left_bounds,
            active: active.clone(),
        };
        let mut ro = Open {
            node: ri,
            start: mid,
            end: open.end,
            depth: open.depth + 1,
            total: rt,
            hist: rh,
            best: None,
            bounds: right_bounds,
            active,
        };
        evaluate(&mut lo, &rows, rng);
        evaluate(&mut ro, &rows, rng);
        frontier.push_back(lo);
        frontier.push_back(ro);
    }
    leaf_rows.rows = rows;
    tree
}

/// Whether an oblivious-tree child with `count` rows and (first-output) hessian
/// sum `hess` may become a node. Empty children are allowed: a symmetric tree
/// has them wherever a level's split does not separate a segment.
#[inline]
fn oblivious_child_ok(count: f64, hess: f64, cfg: &TreeConfig) -> bool {
    count == 0.0
        || (count >= cfg.min_samples_leaf as f64
            && (cfg.min_hessian_leaf <= 0.0 || hess >= cfg.min_hessian_leaf))
}

/// Gain contributed by one segment for a left entry. `None` when a non-empty
/// child would break `min_samples_leaf` / `min_child_weight`: the level split
/// is then rejected, since it applies to every segment. A segment the split
/// does not separate gains nothing, and so does a monotone violation (both
/// children then start from one value).
#[inline]
#[allow(clippy::too_many_arguments)]
fn segment_gain(
    left: &[f64],
    total: &[f64],
    parent_score: f64,
    k: usize,
    cfg: &TreeConfig,
    c: i8,
    bounds: Bounds,
) -> Option<f64> {
    let (n, nl) = (total[2 * k], left[2 * k]);
    let nr = n - nl;
    if nl == 0.0 || nr == 0.0 {
        return Some(0.0);
    }
    if !oblivious_child_ok(nl, left[k], cfg) || !oblivious_child_ok(nr, total[k] - left[k], cfg) {
        return None;
    }
    if k == 1 {
        if c != 0 || !bounds.is_none() {
            return Some(
                constrained_gain(
                    (left[0], left[1]),
                    (total[0] - left[0], total[1] - left[1]),
                    parent_score,
                    c,
                    bounds,
                    cfg.l1,
                    cfg.l2,
                )
                .unwrap_or(0.0),
            );
        }
        let sc = |g: f64, h: f64| {
            let h = h + cfg.l2;
            if h > 0.0 {
                let t = super::split::soft_threshold(g, cfg.l1);
                t * t / h
            } else {
                0.0
            }
        };
        return Some(
            sc(left[0], left[1]) + sc(total[0] - left[0], total[1] - left[1]) - parent_score,
        );
    }
    let mut gain = score(left, k, cfg.l1, cfg.l2) - parent_score;
    for j in 0..k {
        let h = total[k + j] - left[k + j] + cfg.l2;
        if h > 0.0 {
            let g = super::split::soft_threshold(total[j] - left[j], cfg.l1);
            gain += g * g / h;
        }
    }
    Some(gain)
}

/// Relative size below which an oblivious split gain is a rounding residue
/// (zero in exact arithmetic): such thresholds are not candidates, so that the
/// split, and the noise drawn for candidates (`score_noise`), do not depend on
/// the order in which statistics were summed.
const ROUNDING: f64 = 1e-10;

/// Monotone-constraint bounds of the children of every segment of an oblivious
/// level split on `feature` (child `i + n_old` is the right child of segment `i`).
fn child_bounds(
    cfg: &TreeConfig,
    feature: usize,
    seg_bounds: &[Bounds],
    child_totals: &[Vec<f64>],
    parent_totals: &[Vec<f64>],
) -> Vec<Bounds> {
    let n_old = seg_bounds.len();
    let mono = cfg.monotone_of(feature);
    let mut new_bounds = vec![Bounds::NONE; n_old * 2];
    for i in 0..n_old {
        let b = seg_bounds[i];
        let (lb, rb) = if mono == 0 {
            (b, b)
        } else {
            let w = |t: &[f64]| b.clamp(leaf_value_1(t[0], t[1], cfg.l1, cfg.l2));
            let (mut wl, mut wr) = (w(&child_totals[i]), w(&child_totals[i + n_old]));
            if (mono > 0 && wl > wr) || (mono < 0 && wl < wr) {
                // Violating segment: both children start from the parent's value.
                let wp = w(&parent_totals[i]);
                (wl, wr) = (wp, wp);
            }
            b.children(mono, wl, wr)
        };
        new_bounds[i] = lb;
        new_bounds[i + n_old] = rb;
    }
    new_bounds
}

/// Best threshold of projection `proj` for an oblivious level whose segments
/// `segs` of `rows` have totals `seg_totals`: `(score, threshold, default_left)`.
/// The projections of all rows are bucketed once, then every threshold sums the
/// segments' gains, as for a feature's bins.
#[allow(clippy::too_many_arguments)]
fn best_oblique_level(
    cfg: &TreeConfig,
    proj: &Projection,
    bins: &BinnedMatrix,
    g: &Gradients<'_>,
    rows: &[u32],
    segs: &[(usize, usize)],
    seg_totals: &[Vec<f64>],
    parent_scores: &[f64],
    seg_bounds: &[Bounds],
    parent_scale: f64,
    max_buckets: usize,
    rng: &mut Rng,
) -> Option<(f64, f64, bool)> {
    let k = g.k;
    let s = 2 * k + 1;
    // Projection of every position of `rows` (a row may appear more than once).
    let z: Vec<Option<f64>> = rows
        .iter()
        .map(|&r| proj.value_binned(bins, r as usize))
        .collect();
    let val = |p: u32| z[p as usize].unwrap_or(f64::NAN);
    let mut order: Vec<u32> = (0..rows.len() as u32)
        .filter(|&p| z[p as usize].is_some())
        .collect();
    order.sort_unstable_by(|&a, &b| val(a).total_cmp(&val(b)).then(a.cmp(&b)));
    let distinct = order.windows(2).filter(|w| val(w[0]) != val(w[1])).count()
        + usize::from(!order.is_empty());
    if distinct < 2 {
        return None;
    }
    let target = if distinct <= max_buckets {
        0
    } else {
        order.len().div_ceil(max_buckets)
    };
    let mut bucket = vec![u32::MAX; rows.len()];
    let (mut lower, mut upper): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut count = 0usize;
    for (i, &p) in order.iter().enumerate() {
        let v = val(p);
        if i == 0 || (v != val(order[i - 1]) && count >= target) {
            lower.push(v);
            upper.push(v);
            count = 0;
        }
        *upper.last_mut().expect("a bucket exists") = v;
        bucket[p as usize] = (lower.len() - 1) as u32;
        count += 1;
    }
    let nb = lower.len();
    // Per-segment prefix sums over buckets (`nb` = missing).
    let mut has_missing = false;
    let prefix: Vec<(Vec<f64>, Vec<f64>)> = segs
        .iter()
        .map(|&(st, en)| {
            let mut h = vec![0.0; nb * s];
            let mut miss = vec![0.0; s];
            for p in st..en {
                let r = rows[p] as usize;
                let e = match bucket[p] {
                    u32::MAX => &mut miss[..],
                    b => &mut h[b as usize * s..(b as usize + 1) * s],
                };
                for j in 0..k {
                    e[j] += g.grad[r * k + j];
                    e[k + j] += g.hess[r * k + j];
                }
                e[2 * k] += 1.0;
            }
            has_missing |= miss[2 * k] > 0.0;
            let mut c = vec![0.0; (nb + 1) * s];
            for b in 0..nb {
                for i in 0..s {
                    c[(b + 1) * s + i] = c[b * s + i] + h[b * s + i];
                }
            }
            (c, miss)
        })
        .collect();
    let thresholds: Vec<usize> = match cfg.splitter {
        super::config::Splitter::Best => (0..nb - 1).collect(),
        super::config::Splitter::Random => vec![rng.below(nb - 1)],
    };
    let directions: &[bool] = if has_missing { &[false, true] } else { &[true] };
    let floor = cfg.min_gain.max(ROUNDING * parent_scale);
    let mut left = vec![0.0; s];
    let mut best: Option<(f64, usize, bool)> = None;
    for &b in &thresholds {
        for &default_left in directions {
            let mut gain = Some(0.0);
            for (si, (c, miss)) in prefix.iter().enumerate() {
                left.copy_from_slice(&c[(b + 1) * s..(b + 2) * s]);
                if default_left && has_missing {
                    for i in 0..s {
                        left[i] += miss[i];
                    }
                }
                gain = gain
                    .zip(segment_gain(
                        &left,
                        &seg_totals[si],
                        parent_scores[si],
                        k,
                        cfg,
                        0,
                        seg_bounds[si],
                    ))
                    .map(|(a, b)| a + b);
                if gain.is_none() {
                    break;
                }
            }
            let Some(gain) = gain.filter(|&g| g > floor) else {
                continue;
            };
            let score = if cfg.score_noise > 0.0 {
                gain + cfg.score_noise * rng.normal()
            } else {
                gain
            };
            if best.is_none_or(|c| score > c.0) {
                best = Some((score, b, default_left));
            }
        }
    }
    let (score, b, default_left) = best?;
    let (a, c) = (upper[b], lower[b + 1]);
    let mid = a + (c - a) * 0.5;
    let threshold = if mid >= a && mid < c { mid } else { a };
    Some((score, threshold, default_left))
}

fn grow_oblivious(
    cfg: &TreeConfig,
    ctx: &GrowContext<'_>,
    g: &Gradients<'_>,
    mut rows: Vec<u32>,
    rng: &mut Rng,
    leaf_bounds: &mut Vec<Bounds>,
    leaf_rows: &mut LeafPartition,
    red: &dyn Reducer,
) -> ObliviousTree {
    let k = g.k;
    let s = 2 * k + 1;
    let bins = ctx.bins;
    let n_features = bins.n_features();
    let all_features: Vec<usize> = (0..n_features).collect();
    let depth = cfg
        .max_depth
        .expect("validated: oblivious trees have max_depth");

    // Segments of `rows`, indexed by leaf id.
    let mut segs: Vec<(usize, usize)> = vec![(0, rows.len())];
    let dist = red.is_distributed();
    let mut root_hist = histogram::build(bins, &all_features, &rows, g, ctx.threads);
    histogram::reduce(std::slice::from_mut(&mut root_hist), red);
    let mut hists: Vec<Histogram> = vec![root_hist.clone()];
    let mut seg_totals: Vec<Vec<f64>> = vec![totals_from_histogram(&root_hist, 0, k)];
    let mut seg_bounds: Vec<Bounds> = vec![Bounds::NONE];
    let mut splits = Vec::new();
    let mut gains = Vec::new();

    let inter = Interactions::new(&cfg.interactions, n_features);
    let mut active = inter.as_ref().map(Interactions::root).unwrap_or_default();
    // Oblique levels: numerical features that vary over the tree's rows.
    let pool: Vec<usize> = ctx.oblique.map_or_else(Vec::new, |ob| {
        ob.numerical
            .iter()
            .copied()
            .filter(|&f| varies(&bins.columns[f], &rows))
            .collect()
    });
    for _level in 0..depth {
        let allowed = inter.as_ref().map(|it| it.allowed(&active));
        let (features, projections) = match ctx.oblique {
            Some(ob) => {
                let features = candidate_features(n_features, cfg, allowed, rng);
                let projections = ob
                    .sample(&pool, ob.n_directions(cfg), rng)
                    .into_iter()
                    .filter(|d| d.len() >= 2)
                    .map(|d| ob.projection(&d))
                    .collect();
                (features, projections)
            }
            None => (
                candidate_features(n_features, cfg, allowed, rng),
                Vec::new(),
            ),
        };
        let parent_scores: Vec<f64> = seg_totals
            .iter()
            .zip(&seg_bounds)
            .map(|(t, &b)| {
                if k == 1 && !b.is_none() {
                    bounded_score(t[0], t[1], b, cfg.l1, cfg.l2)
                } else {
                    score(t, k, cfg.l1, cfg.l2)
                }
            })
            .collect();
        // Gains of an oblivious level are sums of terms of this size: a gain
        // below `ROUNDING` times it is zero up to rounding, and its sign depends
        // on the order of the sums (a distributed fit adds workers' histograms).
        let parent_scale: f64 = parent_scores.iter().map(|p| p.abs()).sum();
        // Evaluate features in parallel; per-feature generators keep results
        // independent of the number of threads.
        let seeds: Vec<u64> = features.iter().map(|_| rng.next_u64()).collect();
        let eval_feature = |idx: usize| -> Option<Candidate> {
            let f = features[idx];
            let mono = cfg.monotone_of(f);
            let mut feature_rng = Rng::new(seeds[idx]);
            let rng = &mut feature_rng;
            let mut best: Option<Candidate> = None;
            let nb = bins.n_bins[f];
            let m = nb - 1;
            // Aggregate histogram over segments to enumerate candidate partitions.
            // The union of all segments is the root: its histogram enumerates the
            // candidate partitions of every level.
            let agg = root_hist.feature(f).expect("full histograms");
            let present: Vec<usize> = (0..m).filter(|&b| agg[b * s + 2 * k] > 0.0).collect();
            if present.len() < 2 {
                return best;
            }
            let has_missing = agg[m * s + 2 * k] > 0.0;
            if !bins.is_categorical[f] && cfg.splitter == super::config::Splitter::Best {
                // Within a segment the gain is constant between its non-empty bins:
                // accumulate per-segment gains into a difference array over
                // thresholds, so the cost is O(segments x bins) cheap checks plus
                // one gain evaluation per non-empty (segment, bin).
                let last = present[present.len() - 1];
                let directions: &[bool] = if has_missing { &[false, true] } else { &[true] };
                let mut left = vec![0.0; s];
                let fast =
                    k == 1 && cfg.l1 == 0.0 && mono == 0 && seg_bounds.iter().all(|b| b.is_none());
                // Non-empty value bins of each segment, in increasing order. Small
                // segments read them from their rows instead of scanning all bins.
                let seg_bins: Vec<Vec<usize>> = hists
                    .iter()
                    .zip(&segs)
                    .map(|(h, &(st, en))| {
                        if !dist && (en - st) * 4 < m {
                            let mut v: Vec<usize> = rows[st..en]
                                .iter()
                                .map(|&r| bins.get(r as usize, f))
                                .collect();
                            v.sort_unstable();
                            v.dedup();
                            v.retain(|&b| b < m);
                            v
                        } else {
                            let hf = h.feature(f).expect("full histograms");
                            (0..m).filter(|&b| hf[b * s + 2 * k] > 0.0).collect()
                        }
                    })
                    .collect();
                for &default_left in directions {
                    let mut diff = vec![0.0; m + 1];
                    // Largest term summed into `diff`: thresholds whose gain is a
                    // rounding residue of it (zero in exact arithmetic) are not
                    // candidates.
                    let mut scale = parent_scale;
                    // Thresholds where some segment would get a child below
                    // `min_samples_leaf` / `min_child_weight` (count of vetoes).
                    let mut veto = vec![0i32; m + 1];
                    for (si, (h, t)) in hists.iter().zip(&seg_totals).enumerate() {
                        if t[2 * k] == 0.0 {
                            continue;
                        }
                        let hf = h.feature(f).expect("full histograms");
                        left.iter_mut().for_each(|x| *x = 0.0);
                        if default_left && has_missing {
                            left.copy_from_slice(&hf[m * s..(m + 1) * s]);
                        }
                        // Spread the gain `cur` of the interval `[start, end)` of
                        // thresholds (`None`: vetoed) over the difference arrays.
                        let mut spread = |start: usize, end: usize, cur: Option<f64>| match cur {
                            Some(v) => {
                                diff[start] += v;
                                diff[end] -= v;
                                scale = scale.max(v.abs());
                            }
                            None => {
                                veto[start] += 1;
                                veto[end] -= 1;
                            }
                        };
                        let mut start = 0usize;
                        if fast {
                            // Single output, no l1 / constraints: scalar loop.
                            let (tg, th, tn) = (t[0], t[1], t[2]);
                            let ps = parent_scores[si];
                            let (mut gl, mut hl, mut nl) = (left[0], left[1], left[2]);
                            let gain = |gl: f64, hl: f64, nl: f64| {
                                let nr = tn - nl;
                                if nl == 0.0 || nr == 0.0 {
                                    return Some(0.0);
                                }
                                if !oblivious_child_ok(nl, hl, cfg)
                                    || !oblivious_child_ok(nr, th - hl, cfg)
                                {
                                    return None;
                                }
                                let (hl2, hr2) = (hl + cfg.l2, th - hl + cfg.l2);
                                let sl = if hl2 > 0.0 { gl * gl / hl2 } else { 0.0 };
                                let gr = tg - gl;
                                let sr = if hr2 > 0.0 { gr * gr / hr2 } else { 0.0 };
                                Some(sl + sr - ps)
                            };
                            let mut cur = gain(gl, hl, nl);
                            for &b in &seg_bins[si] {
                                spread(start, b, cur);
                                gl += hf[b * 3];
                                hl += hf[b * 3 + 1];
                                nl += hf[b * 3 + 2];
                                start = b;
                                cur = gain(gl, hl, nl);
                            }
                            spread(start, m, cur);
                            continue;
                        }
                        let sg = |left: &[f64]| {
                            segment_gain(left, t, parent_scores[si], k, cfg, mono, seg_bounds[si])
                        };
                        let mut cur = sg(&left);
                        for &b in &seg_bins[si] {
                            spread(start, b, cur);
                            for i in 0..s {
                                left[i] += hf[b * s + i];
                            }
                            start = b;
                            cur = sg(&left);
                        }
                        spread(start, m, cur);
                    }
                    let floor = cfg.min_gain.max(ROUNDING * scale);
                    let mut acc = 0.0;
                    let mut vetoes = 0i32;
                    for b in 0..last {
                        acc += diff[b];
                        vetoes += veto[b];
                        if agg[b * s + 2 * k] == 0.0 || vetoes > 0 || acc <= floor {
                            continue;
                        }
                        // Candidates compete on a noisy score (random_strength).
                        let score = if cfg.score_noise > 0.0 {
                            acc + cfg.score_noise * rng.normal()
                        } else {
                            acc
                        };
                        if best.as_ref().is_none_or(|c| score > c.gain) {
                            best = Some(Candidate {
                                feature: f,
                                kind: CandidateKind::Numerical { bin: b },
                                default_left,
                                gain: score,
                            });
                        }
                    }
                }
                return best;
            }
            let mut kinds: Vec<CandidateKind> = Vec::new();
            if bins.is_categorical[f] {
                let mut order = present.clone();
                order.sort_by(|&a, &b| {
                    let ra = agg[a * s] / (agg[a * s + k] + cfg.cat_smooth);
                    let rb = agg[b * s] / (agg[b * s + k] + cfg.cat_smooth);
                    ra.total_cmp(&rb).then(a.cmp(&b))
                });
                let sets: Vec<Vec<usize>> = if present.len() <= cfg.max_cat_onehot {
                    present.iter().map(|&b| vec![b]).collect()
                } else {
                    (1..order.len()).map(|p| order[..p].to_vec()).collect()
                };
                for set in sets {
                    let mut bl = Bitset::with_capacity(nb);
                    set.iter().for_each(|&b| bl.insert(b));
                    kinds.push(CandidateKind::Categorical { bins_left: bl });
                }
            } else {
                let last = present[present.len() - 1];
                kinds.extend(
                    present
                        .iter()
                        .filter(|&&b| b < last)
                        .map(|&b| CandidateKind::Numerical { bin: b }),
                );
            }
            if cfg.splitter == super::config::Splitter::Random && !kinds.is_empty() {
                let i = rng.below(kinds.len());
                kinds = vec![kinds.swap_remove(i)];
            }
            let directions: &[bool] = if has_missing { &[false, true] } else { &[true] };
            // Per-segment prefix sums over value bins make numerical candidates O(1).
            let prefix: Option<Vec<Vec<f64>>> = (!bins.is_categorical[f]).then(|| {
                hists
                    .iter()
                    .map(|h| {
                        let hf = h.feature(f).expect("full histograms");
                        let mut c = vec![0.0; (m + 1) * s];
                        for b in 0..m {
                            for i in 0..s {
                                c[(b + 1) * s + i] = c[b * s + i] + hf[b * s + i];
                            }
                        }
                        c
                    })
                    .collect()
            });
            let mut left = vec![0.0; s];
            for kind in kinds {
                for &default_left in directions {
                    let cand = Candidate {
                        feature: f,
                        kind: kind.clone(),
                        default_left,
                        gain: 0.0,
                    };
                    let mut gain = Some(0.0);
                    for (si, (h, t)) in hists.iter().zip(&seg_totals).enumerate() {
                        if gain.is_none() {
                            break;
                        }
                        let hf = h.feature(f).expect("full histograms");
                        match (&cand.kind, &prefix) {
                            (CandidateKind::Numerical { bin }, Some(p)) => {
                                left.copy_from_slice(&p[si][(bin + 1) * s..(bin + 2) * s]);
                                if default_left && has_missing {
                                    for i in 0..s {
                                        left[i] += hf[m * s + i];
                                    }
                                }
                            }
                            _ => {
                                left.iter_mut().for_each(|x| *x = 0.0);
                                for b in 0..nb {
                                    if cand.bin_goes_left(b, m) {
                                        for i in 0..s {
                                            left[i] += hf[b * s + i];
                                        }
                                    }
                                }
                            }
                        }
                        gain = gain
                            .zip(segment_gain(
                                &left,
                                t,
                                parent_scores[si],
                                k,
                                cfg,
                                mono,
                                seg_bounds[si],
                            ))
                            .map(|(a, b)| a + b);
                    }
                    let floor = cfg.min_gain.max(ROUNDING * parent_scale);
                    let Some(gain) = gain.filter(|&g| g > floor) else {
                        continue;
                    };
                    let score = if cfg.score_noise > 0.0 {
                        gain + cfg.score_noise * rng.normal()
                    } else {
                        gain
                    };
                    if best.as_ref().is_none_or(|c| score > c.gain) {
                        best = Some(Candidate {
                            gain: score,
                            ..cand
                        });
                    }
                }
            }
            best
        };
        let work = features.len() * hists.len() * 256;
        let threads = if work < 1 << 16 { 1 } else { ctx.threads };
        let mut best: Option<Candidate> = None;
        for c in crate::parallel::map_indexed(features.len(), threads, eval_feature)
            .into_iter()
            .flatten()
        {
            if best.as_ref().is_none_or(|b| c.gain > b.gain) {
                best = Some(c);
            }
        }
        if let Some(ob) = ctx.oblique {
            let proj_seeds: Vec<u64> = projections.iter().map(|_| rng.next_u64()).collect();
            let work = rows.len() * projections.iter().map(|p| p.features.len()).sum::<usize>();
            let threads = if work < 1 << 15 { 1 } else { ctx.threads };
            let found = crate::parallel::map_indexed(projections.len(), threads, |i| {
                best_oblique_level(
                    cfg,
                    &projections[i],
                    bins,
                    g,
                    &rows,
                    &segs,
                    &seg_totals,
                    &parent_scores,
                    &seg_bounds,
                    parent_scale,
                    ob.max_buckets,
                    &mut Rng::new(proj_seeds[i]),
                )
            });
            for (p, found) in projections.into_iter().zip(found) {
                if let Some((gain, threshold, default_left)) = found
                    && best.as_ref().is_none_or(|b| gain > b.gain)
                {
                    best = Some(Candidate {
                        feature: p.features[0] as usize,
                        kind: CandidateKind::Oblique(Box::new(Projection { threshold, ..p })),
                        default_left,
                        gain,
                    });
                }
            }
        }
        let Some(cand) = best else { break };
        if let Some(it) = &inter {
            active = it.after(&active, cand.feature);
        }
        // Split every segment; new leaf id = old id + 2^level * went_right.
        let n_old = segs.len();
        let mut new_segs = vec![(0, 0); n_old * 2];
        for (i, &(st, en)) in segs.iter().enumerate() {
            let nl = partition_parallel(&mut rows[st..en], &cand, bins, ctx.threads);
            let mid = st + nl;
            new_segs[i] = (st, mid);
            new_segs[i + n_old] = (mid, en);
        }
        // Rows of every new segment, over every worker when distributed.
        let mut counts: Vec<f64> = new_segs.iter().map(|&(a, b)| (b - a) as f64).collect();
        if dist {
            red.sum(&mut counts);
        }
        let small_is_left: Vec<bool> = (0..n_old).map(|i| counts[i] <= counts[i + n_old]).collect();
        if splits.len() + 1 == depth {
            // Last level: children are leaves, only their totals are needed.
            segs = new_segs;
            // The smaller child is summed, its sibling is the parent minus it.
            let small_of = |i: usize| if small_is_left[i] { i } else { i + n_old };
            let mut smalls: Vec<f64> = (0..n_old)
                .flat_map(|i| {
                    let (st, en) = segs[small_of(i)];
                    totals(&rows[st..en], g)
                })
                .collect();
            if dist {
                red.sum(&mut smalls);
            }
            let mut child_totals = vec![Vec::new(); n_old * 2];
            for (i, t) in smalls.chunks_exact(s).enumerate() {
                let small = small_of(i);
                let big = if small == i { i + n_old } else { i };
                child_totals[big] = if counts[big] == 0.0 {
                    vec![0.0; 2 * k + 1]
                } else {
                    seg_totals[i].iter().zip(t).map(|(p, c)| p - c).collect()
                };
                child_totals[small] = t.to_vec();
            }
            let parent_totals = std::mem::replace(&mut seg_totals, child_totals);
            seg_bounds = child_bounds(cfg, cand.feature, &seg_bounds, &seg_totals, &parent_totals);
            gains.push(cand.gain);
            splits.push(to_split(&cand, &ctx.feature_bins[cand.feature]));
            break;
        }
        // Build the smaller child of every segment in one parallel pass, derive the
        // larger ones by subtraction.
        let small_sets: Vec<&[u32]> = (0..n_old)
            .map(|i| {
                let (st, en) = if small_is_left[i] {
                    new_segs[i]
                } else {
                    new_segs[i + n_old]
                };
                &rows[st..en]
            })
            .collect();
        let parents = std::mem::take(&mut hists);
        let children = if dist {
            // The smaller children are reduced (one reduction for the level)
            // before their siblings are derived from them.
            let mut smalls =
                histogram::build_many(bins, &all_features, &small_sets, g, ctx.threads);
            histogram::reduce(&mut smalls, red);
            smalls
                .into_iter()
                .zip(&parents)
                .map(|(small, parent)| {
                    let big = parent.subtract(&small);
                    (small, big)
                })
                .collect()
        } else {
            histogram::build_children(bins, &all_features, &small_sets, &parents, g, ctx.threads)
        };
        drop(parents);
        let mut new_hists: Vec<Option<Histogram>> = vec![None; n_old * 2];
        for (i, (small, big)) in children.into_iter().enumerate() {
            let (s_idx, b_idx) = if small_is_left[i] {
                (i, i + n_old)
            } else {
                (i + n_old, i)
            };
            new_hists[s_idx] = Some(small);
            new_hists[b_idx] = Some(big);
        }
        segs = new_segs;
        hists = new_hists
            .into_iter()
            .map(|h| h.expect("every segment has a histogram"))
            .collect();
        let parent_totals = std::mem::replace(
            &mut seg_totals,
            hists
                .iter()
                .zip(&counts)
                .map(|(h, &count)| {
                    // Empty segments get exact zeros, not subtraction round-off.
                    if count == 0.0 {
                        vec![0.0; 2 * k + 1]
                    } else {
                        totals_from_histogram(h, 0, k)
                    }
                })
                .collect(),
        );
        seg_bounds = child_bounds(cfg, cand.feature, &seg_bounds, &seg_totals, &parent_totals);
        gains.push(cand.gain);
        splits.push(to_split(&cand, &ctx.feature_bins[cand.feature]));
    }
    let mut leaf_values_out = vec![0.0; seg_totals.len() * k];
    for (i, t) in seg_totals.iter().enumerate() {
        leaf_values(
            t,
            k,
            cfg.l1,
            cfg.l2,
            &mut leaf_values_out[i * k..(i + 1) * k],
        );
        clamp_leaf(&mut leaf_values_out[i * k..(i + 1) * k], seg_bounds[i]);
    }
    leaf_bounds.extend_from_slice(&seg_bounds);
    leaf_rows.leaves = segs
        .iter()
        .enumerate()
        .map(|(i, &(st, en))| (i as u32, st, en))
        .collect();
    leaf_rows.rows = rows;
    let leaf_counts = seg_totals.iter().map(|t| t[2 * k] as u32).collect();
    ObliviousTree {
        splits,
        leaf_values: leaf_values_out,
        n_outputs: k,
        leaf_counts,
        gains,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::{Binner, BinningConfig};
    use crate::data::Dataset;

    fn step_data() -> (Vec<f64>, Vec<f64>) {
        // y = 1 if x0 > 0.5 else 0; x1 is noise.
        let n = 200;
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        let mut rng = Rng::new(3);
        for _ in 0..n {
            let a = rng.next_f64();
            x.push(a);
            x.push(rng.next_f64());
            y.push(if a > 0.5 { 1.0 } else { 0.0 });
        }
        (x, y)
    }

    fn fit(policy: GrowthPolicy) -> (TreeModel, Vec<f64>, Vec<f64>) {
        let (x, y) = step_data();
        let ds = Dataset::from_row_major_f64(&x, y.len(), 2).unwrap();
        let binner = Binner::fit(&ds, &BinningConfig::default(), 1).unwrap();
        let bins = binner.transform(&ds, 1).unwrap();
        let grad: Vec<f64> = y.iter().map(|v| -v).collect();
        let hess = vec![1.0; y.len()];
        let g = Gradients {
            k: 1,
            grad: &grad,
            hess: &hess,
        };
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads: 1,
            oblique: None,
        };
        let cfg = TreeConfig {
            growth: policy,
            max_depth: Some(3),
            ..Default::default()
        };
        let rows = (0..y.len() as u32).collect();
        let t = grow_tree(&cfg, &ctx, &g, rows, &mut Rng::new(0));
        (t, x, y)
    }

    #[test]
    fn oblivious_leaves_respect_min_samples_and_min_child_weight() {
        let (x, y) = step_data();
        let ds = Dataset::from_row_major_f64(&x, y.len(), 2).unwrap();
        let binner = Binner::fit(&ds, &BinningConfig::default(), 1).unwrap();
        let bins = binner.transform(&ds, 1).unwrap();
        // A smooth target (x0 + x1): every level finds a split worth making.
        let grad: Vec<f64> = (0..y.len()).map(|i| -(x[2 * i] + x[2 * i + 1])).collect();
        // Hessians of 0.5: `min_child_weight` binds at half the row count.
        let hess = vec![0.5; y.len()];
        let g = Gradients {
            k: 1,
            grad: &grad,
            hess: &hess,
        };
        let ctx = GrowContext {
            bins: &bins,
            feature_bins: &binner.features,
            threads: 1,
            oblique: None,
        };
        let rows = || (0..y.len() as u32).collect::<Vec<_>>();
        let grow = |min_samples_leaf: usize, min_hessian_leaf: f64| {
            let cfg = TreeConfig {
                growth: GrowthPolicy::Oblivious,
                max_depth: Some(4),
                min_samples_leaf,
                min_hessian_leaf,
                ..Default::default()
            };
            match grow_tree(&cfg, &ctx, &g, rows(), &mut Rng::new(0)) {
                TreeModel::Oblivious(t) => t,
                TreeModel::Standard(_) => unreachable!(),
            }
        };
        let smallest = |t: &ObliviousTree| t.leaf_counts.iter().filter(|&&c| c > 0).min().copied();
        // Unconstrained, a depth-4 tree on 200 rows has small leaves.
        let free = grow(1, 0.0);
        assert!(smallest(&free).unwrap() < 30, "{:?}", free.leaf_counts);
        for (msl, mcw, bound) in [(30, 0.0, 30), (1, 15.0, 30)] {
            let t = grow(msl, mcw);
            assert!(!t.splits.is_empty());
            assert!(smallest(&t).unwrap() >= bound, "{:?}", t.leaf_counts);
        }
    }

    #[test]
    fn all_policies_learn_a_step() {
        for policy in [
            GrowthPolicy::DepthWise,
            GrowthPolicy::LeafWise,
            GrowthPolicy::Oblivious,
        ] {
            let (t, x, y) = fit(policy);
            let ds = Dataset::from_row_major_f64(&x, y.len(), 2).unwrap();
            for r in 0..y.len() {
                let p = t.leaf_value(t.leaf_index(&ds, r))[0];
                assert!(
                    (p - y[r]).abs() < 1e-9,
                    "{policy:?} row {r}: {p} vs {}",
                    y[r]
                );
            }
        }
    }
}
