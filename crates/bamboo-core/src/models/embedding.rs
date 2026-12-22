//! Bamboo Random Embeddings: totally random trees whose leaf indices form a sparse,
//! high-dimensional binary encoding (scikit-learn `RandomTreesEmbedding`).

use crate::data::{Dataset, FeatureSpec};
use crate::error::{Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::TreeModel;
use crate::tree::random::{RandomTreeLimits, grow_random_tree};

/// Embedding hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingConfig {
    pub n_trees: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub seed: u64,
    pub n_jobs: i32,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: 5,
            min_samples_split: 2,
            min_samples_leaf: 1,
            seed: 0,
            n_jobs: -1,
        }
    }
}

/// A fitted random-trees embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct RandomTreesEmbedding {
    pub specs: Vec<FeatureSpec>,
    pub trees: Vec<TreeModel>,
    /// Column offset of each tree's leaves in the one-hot output.
    pub offsets: Vec<usize>,
    pub n_output_features: usize,
}

impl RandomTreesEmbedding {
    /// Fit totally random trees.
    pub fn fit(ds: &Dataset<'_>, cfg: &EmbeddingConfig) -> Result<Self> {
        ensure_param!(
            cfg.n_trees >= 1 && cfg.max_depth >= 1,
            "n_trees and max_depth must be >= 1"
        );
        let n = ds.n_rows();
        ensure_data!(n >= 1, "empty dataset");
        let limits = RandomTreeLimits {
            max_depth: cfg.max_depth,
            min_samples_split: cfg.min_samples_split,
            min_samples_leaf: cfg.min_samples_leaf,
        };
        let mut master = Rng::new(cfg.seed);
        let seeds: Vec<u64> = (0..cfg.n_trees).map(|_| master.next_u64()).collect();
        let threads = parallel::resolve_threads(cfg.n_jobs);
        let trees: Vec<TreeModel> = parallel::map_indexed(cfg.n_trees, threads, |t| {
            let mut rng = Rng::new(seeds[t]);
            TreeModel::Standard(grow_random_tree(
                ds,
                (0..n as u32).collect(),
                limits,
                &mut rng,
            ))
        });
        Ok(Self::from_trees(ds.specs(), trees))
    }

    /// Assemble from trees (also used when loading).
    pub fn from_trees(specs: Vec<FeatureSpec>, trees: Vec<TreeModel>) -> Self {
        let mut offsets = Vec::with_capacity(trees.len());
        let mut acc = 0;
        for t in &trees {
            offsets.push(acc);
            acc += t.n_leaves();
        }
        Self {
            specs,
            trees,
            offsets,
            n_output_features: acc,
        }
    }

    /// Global one-hot column of every (row, tree), row-major `n x n_trees`.
    pub fn transform_indices(&self, ds: &Dataset<'_>, n_jobs: i32) -> Result<Vec<u32>> {
        ds.check_schema(&self.specs)?;
        let mut idx = super::leaf_indices(&self.trees, ds, n_jobs);
        let t = self.trees.len();
        for row in idx.chunks_mut(t) {
            for (v, off) in row.iter_mut().zip(&self.offsets) {
                *v += *off as u32;
            }
        }
        Ok(idx)
    }
}
