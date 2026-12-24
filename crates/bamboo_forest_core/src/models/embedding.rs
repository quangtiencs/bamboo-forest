//! Random tree embeddings: totally random trees whose leaf indices form a sparse,
//! high-dimensional binary encoding (scikit-learn `RandomTreesEmbedding`).

use crate::data::{Dataset, FeatureSpec};
use crate::error::{Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;
use crate::tree::TreeModel;
use crate::tree::random::{RandomOblique, RandomTreeLimits, grow_random_tree};

/// Embedding hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingConfig {
    pub n_trees: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    /// Sparse oblique splits: the average number of features per direction
    /// (`None`: axis-aligned splits).
    pub oblique_features: Option<f64>,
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
            oblique_features: None,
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
        if let Some(k) = cfg.oblique_features {
            ensure_param!(
                k.is_finite() && k >= 2.0,
                "oblique_features must be >= 2 for random trees embeddings"
            );
        }
        let n = ds.n_rows();
        ensure_data!(n >= 1, "empty dataset");
        let oblique = cfg.oblique_features.map(|k| RandomOblique::new(ds, k));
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
                oblique.as_ref(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{CategoricalView, ColumnData, NumericView};
    use crate::tree::SplitCondition;

    #[test]
    fn oblique_trees_cut_combinations_and_count_their_rows() {
        let mut rng = Rng::new(0);
        let n = 500;
        let cols: Vec<Vec<f64>> = (0..4)
            .map(|j| {
                (0..n)
                    .map(|i| {
                        if j == 1 && i % 17 == 0 {
                            f64::NAN
                        } else {
                            rng.normal() * 10f64.powi(j)
                        }
                    })
                    .collect()
            })
            .collect();
        let cats: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
        let mut ds = Dataset::new();
        for (j, c) in cols.iter().enumerate() {
            ds.push(
                format!("x{j}"),
                ColumnData::Numerical(NumericView::from_f64(c)),
            )
            .unwrap();
        }
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&cats, 3)),
        )
        .unwrap();
        let cfg = EmbeddingConfig {
            n_trees: 10,
            oblique_features: Some(2.5),
            n_jobs: 1,
            ..Default::default()
        };
        let m = RandomTreesEmbedding::fit(&ds, &cfg).unwrap();
        let (mut oblique, mut categorical) = (0, 0);
        for t in &m.trees {
            let TreeModel::Standard(tree) = t else {
                panic!("standard trees")
            };
            for node in &tree.nodes {
                match node.split.as_ref().map(|s| &s.condition) {
                    Some(SplitCondition::Oblique(p)) => {
                        assert!(p.features.len() >= 2 && p.features.len() <= 3);
                        oblique += 1;
                    }
                    Some(SplitCondition::Categorical { .. }) => categorical += 1,
                    _ => {}
                }
            }
            // Prediction sends every training row to the leaf that counted it.
            let mut counts = vec![0u32; t.n_leaves()];
            for row in 0..n {
                counts[t.leaf_index(&ds, row)] += 1;
            }
            let expected: Vec<u32> = tree
                .nodes
                .iter()
                .filter(|nd| nd.split.is_none())
                .map(|nd| (nd.leaf, nd.n_samples))
                .fold(vec![0; t.n_leaves()], |mut acc, (l, c)| {
                    acc[l as usize] = c;
                    acc
                });
            assert_eq!(counts, expected);
        }
        assert!(oblique > 50 && categorical > 0, "{oblique} {categorical}");
        // Deterministic whatever the number of threads.
        let par = RandomTreesEmbedding::fit(
            &ds,
            &EmbeddingConfig {
                n_jobs: 4,
                ..cfg.clone()
            },
        );
        assert_eq!(m, par.unwrap());
        let bad = EmbeddingConfig {
            oblique_features: Some(1.0),
            ..cfg
        };
        assert!(RandomTreesEmbedding::fit(&ds, &bad).is_err());
    }
}
