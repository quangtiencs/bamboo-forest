//! Bamboo Density Estimation: density estimation trees (Ram & Gray, KDD 2011 — the
//! algorithm behind mlpack's DET) and a bagged, feature-randomised forest of them.
//!
//! A leaf `l` with `n_l` of `N` training points and box volume `V_l` has density
//! `n_l / (N V_l)`. Splits greedily minimise the integrated squared error, i.e.
//! maximise `n_L²/V_L + n_R²/V_R - n²/V`. Averaging many randomised trees
//! (`DensityForest`) gives a much smoother, lower-variance estimate than one tree.

use crate::data::{ColumnData, Dataset, FeatureSpec};
use crate::error::{BambooError, Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::{MaxFeatures, Node, Split, SplitCondition, Tree, TreeModel};

/// Density estimation hyper-parameters (a single tree is `n_trees = 1`, no bagging).
#[derive(Debug, Clone, PartialEq)]
pub struct DensityConfig {
    pub n_trees: usize,
    /// Minimum points in a leaf.
    pub min_leaf_size: usize,
    /// Nodes with at most this many points are not split.
    pub max_leaf_size: usize,
    pub max_depth: Option<usize>,
    /// Candidate dimensions per node (forest randomisation).
    pub max_features: MaxFeatures,
    /// Fraction of rows drawn (without replacement) per tree.
    pub sample_fraction: f64,
    /// Cost-complexity pruning strength (0 = no pruning), relative to the root risk.
    pub prune_alpha: f64,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for DensityConfig {
    fn default() -> Self {
        Self {
            n_trees: 1,
            min_leaf_size: 5,
            max_leaf_size: 10,
            max_depth: None,
            max_features: MaxFeatures::All,
            sample_fraction: 1.0,
            prune_alpha: 0.0,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted density tree or forest. Leaf values hold log-densities.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityModel {
    pub specs: Vec<FeatureSpec>,
    pub trees: Vec<TreeModel>,
    /// Bounding box of each tree's root, `[lo_0, hi_0, lo_1, hi_1, ...]`.
    pub bounds: Vec<Vec<f64>>,
}

struct Builder<'a> {
    cols: &'a [Vec<f64>],
    cfg: &'a DensityConfig,
    n_total: f64,
}

struct NodeInfo {
    log_volume: f64,
    n: usize,
}

impl Builder<'_> {
    /// Grow recursively; returns (risk of the subtree, number of leaves).
    #[allow(clippy::too_many_arguments)]
    fn grow(
        &self,
        tree: &mut Tree,
        infos: &mut Vec<NodeInfo>,
        rows: &mut [u32],
        lo: &mut [f64],
        hi: &mut [f64],
        depth: usize,
        rng: &mut Rng,
    ) -> usize {
        let n = rows.len();
        let log_volume: f64 = lo.iter().zip(hi.iter()).map(|(a, b)| (b - a).ln()).sum();
        let id = tree.nodes.len();
        tree.nodes.push(Node {
            split: None,
            left: 0,
            right: 0,
            leaf: 0,
            n_samples: n as u32,
            weight: n as f64,
            gain: 0.0,
        });
        infos.push(NodeInfo { log_volume, n });
        let can_split = n > self.cfg.max_leaf_size
            && n >= 2 * self.cfg.min_leaf_size
            && self.cfg.max_depth.is_none_or(|d| depth < d);
        let best = if can_split {
            self.best_split(rows, lo, hi, rng)
        } else {
            None
        };
        let Some((dim, threshold, gain)) = best else {
            return id;
        };
        rows.sort_unstable_by(|&a, &b| {
            self.cols[dim][a as usize].total_cmp(&self.cols[dim][b as usize])
        });
        let nl = rows.partition_point(|&r| self.cols[dim][r as usize] <= threshold);
        let (lrows, rrows) = rows.split_at_mut(nl);
        let saved_hi = hi[dim];
        hi[dim] = threshold;
        let li = self.grow(tree, infos, lrows, lo, hi, depth + 1, rng);
        hi[dim] = saved_hi;
        let saved_lo = lo[dim];
        lo[dim] = threshold;
        let ri = self.grow(tree, infos, rrows, lo, hi, depth + 1, rng);
        lo[dim] = saved_lo;
        let node = &mut tree.nodes[id];
        node.split = Some(Split {
            feature: dim as u32,
            condition: SplitCondition::Numerical {
                bin_threshold: 0,
                threshold,
            },
            default_left: true,
            missing_bin: u32::MAX,
        });
        node.left = li as u32;
        node.right = ri as u32;
        node.gain = gain;
        id
    }

    /// Best (dimension, threshold, relative gain) or `None`.
    fn best_split(
        &self,
        rows: &[u32],
        lo: &[f64],
        hi: &[f64],
        rng: &mut Rng,
    ) -> Option<(usize, f64, f64)> {
        let d = self.cols.len();
        let k = self.cfg.max_features.resolve(d);
        let dims = if k >= d {
            (0..d).collect()
        } else {
            rng.sample_indices(d, k)
        };
        let n = rows.len();
        let nf = n as f64;
        let mut best: Option<(usize, f64, f64)> = None;
        let mut vals: Vec<f64> = Vec::with_capacity(n);
        for dim in dims {
            vals.clear();
            vals.extend(rows.iter().map(|&r| self.cols[dim][r as usize]));
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            let width = hi[dim] - lo[dim];
            let m = self.cfg.min_leaf_size;
            for i in (m - 1)..(n - m) {
                if vals[i] == vals[i + 1] {
                    continue;
                }
                let t = 0.5 * (vals[i] + vals[i + 1]);
                let fl = (t - lo[dim]) / width;
                let fr = 1.0 - fl;
                if fl <= 0.0 || fr <= 0.0 {
                    continue;
                }
                let nl = (i + 1) as f64;
                let nr = nf - nl;
                // Gain in units of 1/V (V = node volume): nL²/fL + nR²/fR - n².
                let gain = (nl * nl / fl + nr * nr / fr - nf * nf) / (nf * nf);
                if gain > 0.0 && best.is_none_or(|b| gain > b.2) {
                    best = Some((dim, t, gain));
                }
            }
        }
        best
    }
}

/// Bottom-up cost-complexity pruning; returns (subtree risk, n_leaves) of `id`.
fn prune(tree: &mut Tree, infos: &[NodeInfo], id: usize, n_total: f64, alpha: f64) -> (f64, usize) {
    let info = &infos[id];
    let own_risk = -((info.n as f64) / n_total).powi(2) * (-info.log_volume).exp();
    if tree.nodes[id].split.is_none() {
        return (own_risk, 1);
    }
    let (l, r) = (tree.nodes[id].left as usize, tree.nodes[id].right as usize);
    let (rl, nl) = prune(tree, infos, l, n_total, alpha);
    let (rr, nr) = prune(tree, infos, r, n_total, alpha);
    let sub_risk = rl + rr;
    let leaves = nl + nr;
    let g = (own_risk - sub_risk) / (leaves as f64 - 1.0);
    if g <= alpha {
        tree.nodes[id].split = None;
        (own_risk, 1)
    } else {
        (sub_risk, leaves)
    }
}

/// Compact the tree (drop pruned subtrees) and assign log-density leaf values.
fn finalize(tree: &Tree, infos: &[NodeInfo], n_total: f64) -> Tree {
    let mut out = Tree {
        nodes: Vec::new(),
        leaf_values: Vec::new(),
        n_outputs: 1,
    };
    fn rec(src: &Tree, infos: &[NodeInfo], n_total: f64, id: usize, out: &mut Tree) -> usize {
        let new_id = out.nodes.len();
        let mut node = src.nodes[id].clone();
        out.nodes.push(node.clone());
        if node.split.is_some() {
            let l = rec(src, infos, n_total, node.left as usize, out);
            let r = rec(src, infos, n_total, node.right as usize, out);
            node.left = l as u32;
            node.right = r as u32;
        } else {
            node.leaf = out.leaf_values.len() as u32;
            let info = &infos[id];
            out.leaf_values
                .push((info.n as f64 / n_total).ln() - info.log_volume);
        }
        out.nodes[new_id] = node;
        new_id
    }
    rec(tree, infos, n_total, 0, &mut out);
    out
}

impl DensityModel {
    /// Fit a density tree (`n_trees = 1`) or forest.
    pub fn fit(ds: &Dataset<'_>, cfg: &DensityConfig) -> Result<Self> {
        ensure_param!(cfg.n_trees >= 1, "n_trees must be >= 1");
        ensure_param!(cfg.min_leaf_size >= 1, "min_leaf_size must be >= 1");
        ensure_param!(
            cfg.max_leaf_size >= cfg.min_leaf_size,
            "max_leaf_size must be >= min_leaf_size"
        );
        ensure_param!(
            cfg.sample_fraction > 0.0 && cfg.sample_fraction <= 1.0,
            "sample_fraction must be in (0, 1]"
        );
        ensure_param!(cfg.prune_alpha >= 0.0, "prune_alpha must be >= 0");
        let n = ds.n_rows();
        ensure_data!(n >= 2, "need at least two rows");
        let mut cols = Vec::with_capacity(ds.n_features());
        for (j, c) in ds.columns().iter().enumerate() {
            match c {
                ColumnData::Numerical(v) => {
                    let col: Vec<f64> = (0..n).map(|i| v.get(i)).collect();
                    ensure_data!(
                        col.iter().all(|x| x.is_finite()),
                        "feature {j} has NaN/inf values"
                    );
                    cols.push(col);
                }
                ColumnData::Categorical(_) => {
                    return Err(BambooError::Unsupported(
                        "categorical features in density estimation".into(),
                    ));
                }
            }
        }
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let results = parallel::map_indexed(cfg.n_trees, threads, |t| {
            let mut rng = Rng::new(seeds[t]);
            let m = ((n as f64) * cfg.sample_fraction).round().max(2.0) as usize;
            let mut rows: Vec<u32> = if m >= n {
                (0..n as u32).collect()
            } else {
                rng.sample_indices(n, m)
                    .into_iter()
                    .map(|i| i as u32)
                    .collect()
            };
            let mut lo = Vec::new();
            let mut hi = Vec::new();
            for col in &cols {
                let (a, b) = rows
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &r| {
                        (a.min(col[r as usize]), b.max(col[r as usize]))
                    });
                let range = b - a;
                // Pad so that boundary points are inside and constant dims have volume.
                let pad = if range > 0.0 { 1e-3 * range } else { 0.5 };
                lo.push(a - pad);
                hi.push(b + pad);
            }
            let local = Builder {
                cols: &cols,
                cfg,
                n_total: rows.len() as f64,
            };
            let mut tree = Tree {
                nodes: Vec::new(),
                leaf_values: Vec::new(),
                n_outputs: 1,
            };
            let mut infos = Vec::new();
            let bounds: Vec<f64> = lo.iter().zip(&hi).flat_map(|(a, b)| [*a, *b]).collect();
            local.grow(
                &mut tree, &mut infos, &mut rows, &mut lo, &mut hi, 0, &mut rng,
            );
            if cfg.prune_alpha > 0.0 {
                // alpha is relative to the root risk magnitude.
                let root_scale = (-infos[0].log_volume).exp();
                prune(
                    &mut tree,
                    &infos,
                    0,
                    local.n_total,
                    cfg.prune_alpha * root_scale,
                );
            }
            (finalize(&tree, &infos, local.n_total), bounds)
        });
        let (trees, bounds): (Vec<_>, Vec<_>) = results
            .into_iter()
            .map(|(t, b)| (TreeModel::Standard(t), b))
            .unzip();
        Ok(Self {
            specs: ds.specs(),
            trees,
            bounds,
        })
    }

    /// Density of every row (average over trees; 0 outside a tree's bounding box).
    pub fn density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        ds.check_schema(&self.specs)?;
        let n = ds.n_rows();
        let threads = parallel::resolve_threads(n_jobs);
        let mut out = vec![0.0; n];
        let t_count = self.trees.len() as f64;
        parallel::for_each_chunk_mut(&mut out, 2048, threads, |ci, chunk| {
            for (j, o) in chunk.iter_mut().enumerate() {
                let row = ci * 2048 + j;
                let mut acc = 0.0;
                for (tree, b) in self.trees.iter().zip(&self.bounds) {
                    let inside = (0..ds.n_features()).all(|f| {
                        let x = ds.column(f).value(row);
                        x >= b[2 * f] && x <= b[2 * f + 1]
                    });
                    if inside {
                        acc += tree.leaf_value(tree.leaf_index(ds, row))[0].exp();
                    }
                }
                *o = acc / t_count;
            }
        });
        Ok(out)
    }

    /// Natural log of [`Self::density`].
    pub fn log_density(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<f64>> {
        Ok(self.density(ds, n_jobs)?.into_iter().map(f64::ln).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_square_density_is_about_one() {
        let mut rng = Rng::new(0);
        let n = 4000;
        let x: Vec<f64> = (0..2 * n).map(|_| rng.next_f64()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 2).unwrap();
        let cfg = DensityConfig {
            n_trees: 20,
            sample_fraction: 0.5,
            max_leaf_size: 50,
            min_leaf_size: 20,
            ..Default::default()
        };
        let m = DensityModel::fit(&ds, &cfg).unwrap();
        let probe = [0.5, 0.5, 0.25, 0.75, 3.0, 3.0];
        let dp = Dataset::from_row_major_f64(&probe, 3, 2).unwrap();
        let d = m.density(&dp, 1).unwrap();
        assert!((d[0] - 1.0).abs() < 0.35, "{d:?}");
        assert!((d[1] - 1.0).abs() < 0.35, "{d:?}");
        assert_eq!(d[2], 0.0);
    }

    #[test]
    fn single_tree_integrates_to_one() {
        let mut rng = Rng::new(1);
        let n = 2000;
        let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let ds = Dataset::from_row_major_f64(&x, n, 1).unwrap();
        let m = DensityModel::fit(&ds, &DensityConfig::default()).unwrap();
        let b = &m.bounds[0];
        let steps = 20_000;
        let h = (b[1] - b[0]) / steps as f64;
        let grid: Vec<f64> = (0..steps).map(|i| b[0] + (i as f64 + 0.5) * h).collect();
        let dg = Dataset::from_row_major_f64(&grid, steps, 1).unwrap();
        let integral: f64 = m.density(&dg, 1).unwrap().iter().sum::<f64>() * h;
        assert!((integral - 1.0).abs() < 1e-2, "integral {integral}");
    }
}
