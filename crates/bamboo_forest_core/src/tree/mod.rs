//! Decision trees: configuration, structures, histogram learner and random trees.

pub mod bitset;
pub mod config;
pub mod histogram;
pub mod learner;
pub mod model;
pub mod oblique;
pub mod random;
pub mod shap;
pub mod split;

pub use bitset::Bitset;
pub use config::{
    Bounds, GrowthPolicy, Interactions, LeafEstimation, MaxFeatures, Splitter, TreeConfig,
};
pub use learner::{Gradients, LeafPartition, grow_tree, grow_tree_partitioned, grow_tree_reduced};
pub use model::{Node, ObliviousTree, Split, SplitCondition, Tree, TreeModel};
pub use oblique::{
    BinEdges, ObliqueBasis, ObliqueConfig, ObliqueSpace, Projection, ProjectionValues,
};
