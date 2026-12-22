//! Orthogonal tree configuration shared by all supervised tree models.

use crate::error::{Result, ensure_param};

/// Order in which nodes are expanded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrowthPolicy {
    /// Expand every node of a level before the next level (scikit-learn, XGBoost).
    #[default]
    DepthWise,
    /// Always expand the leaf with the largest gain, bounded by `max_leaves` (LightGBM).
    LeafWise,
    /// Symmetric trees: one split shared by all nodes of a level (CatBoost).
    Oblivious,
}

impl GrowthPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "depthwise" | "depth_wise" => Ok(Self::DepthWise),
            "leafwise" | "leaf_wise" => Ok(Self::LeafWise),
            "oblivious" | "symmetric" => Ok(Self::Oblivious),
            _ => Err(crate::BambooError::InvalidParameter(format!(
                "unknown growth policy '{s}' (expected 'depthwise', 'leafwise' or 'oblivious')"
            ))),
        }
    }
}

/// How thresholds are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Splitter {
    /// Best threshold among all bins (exhaustive histogram scan).
    #[default]
    Best,
    /// One random threshold per candidate feature (Extremely Randomized Trees).
    Random,
}

impl Splitter {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "best" => Ok(Self::Best),
            "random" => Ok(Self::Random),
            _ => Err(crate::BambooError::InvalidParameter(format!(
                "unknown splitter '{s}' (expected 'best' or 'random')"
            ))),
        }
    }
}

/// Which samples estimate the leaf values.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LeafEstimation {
    /// The samples that chose the structure also estimate the values (adaptive).
    #[default]
    Shared,
    /// A held-out fraction of the samples estimates the values (honest trees,
    /// Wager & Athey 2018). The value is the fraction held out, in `(0, 1)`.
    Honest(f64),
}

/// Number of candidate features per node.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MaxFeatures {
    #[default]
    All,
    Sqrt,
    Log2,
    /// Fraction of the features, in `(0, 1]`.
    Fraction(f64),
    /// Absolute count (clamped to `[1, n_features]`).
    Count(usize),
}

impl MaxFeatures {
    /// Resolve to an absolute count for `n` features.
    pub fn resolve(self, n: usize) -> usize {
        let k = match self {
            Self::All => n,
            Self::Sqrt => (n as f64).sqrt() as usize,
            Self::Log2 => (n as f64).log2() as usize,
            Self::Fraction(f) => (f * n as f64) as usize,
            Self::Count(c) => c,
        };
        k.clamp(1, n.max(1))
    }
}

/// Hyper-parameters of a single tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeConfig {
    pub growth: GrowthPolicy,
    pub splitter: Splitter,
    pub leaf_estimation: LeafEstimation,
    /// Maximum depth (`None` = unlimited, not allowed for oblivious trees).
    pub max_depth: Option<usize>,
    /// Maximum number of leaves (`None` = unlimited).
    pub max_leaves: Option<usize>,
    /// Minimum number of samples in a leaf.
    pub min_samples_leaf: usize,
    /// Minimum number of samples to consider splitting a node.
    pub min_samples_split: usize,
    /// Minimum sum of hessians in a leaf.
    pub min_hessian_leaf: f64,
    /// Minimum gain for a split to be made.
    pub min_gain: f64,
    /// L2 regularisation on leaf values.
    pub l2: f64,
    /// L1 regularisation on leaf values.
    pub l1: f64,
    /// Candidate features per node.
    pub max_features: MaxFeatures,
    /// Categories with at most this many values use one-vs-rest splits; above it,
    /// categories are sorted by gradient statistics (Fisher 1958 / LightGBM).
    pub max_cat_onehot: usize,
    /// Additive smoothing of the gradient ratio used to sort categories.
    pub cat_smooth: f64,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            growth: GrowthPolicy::DepthWise,
            splitter: Splitter::Best,
            leaf_estimation: LeafEstimation::Shared,
            max_depth: None,
            max_leaves: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            min_hessian_leaf: 0.0,
            min_gain: 0.0,
            l2: 0.0,
            l1: 0.0,
            max_features: MaxFeatures::All,
            max_cat_onehot: 4,
            cat_smooth: 10.0,
        }
    }
}

impl TreeConfig {
    /// Validate the configuration.
    pub fn validate(&self) -> Result<()> {
        ensure_param!(self.min_samples_leaf >= 1, "min_samples_leaf must be >= 1");
        ensure_param!(
            self.min_samples_split >= 2,
            "min_samples_split must be >= 2"
        );
        ensure_param!(self.l2 >= 0.0 && self.l1 >= 0.0, "l1/l2 must be >= 0");
        ensure_param!(self.min_gain >= 0.0, "min_gain must be >= 0");
        ensure_param!(self.max_depth != Some(0), "max_depth must be >= 1");
        ensure_param!(
            self.max_leaves.is_none_or(|l| l >= 2),
            "max_leaves must be >= 2"
        );
        if let LeafEstimation::Honest(f) = self.leaf_estimation {
            ensure_param!(f > 0.0 && f < 1.0, "honest fraction must be in (0, 1)");
        }
        if let MaxFeatures::Fraction(f) = self.max_features {
            ensure_param!(
                f > 0.0 && f <= 1.0,
                "max_features fraction must be in (0, 1]"
            );
        }
        if self.growth == GrowthPolicy::Oblivious {
            ensure_param!(
                self.max_depth.is_some_and(|d| d <= 16),
                "oblivious trees require max_depth in [1, 16]"
            );
        }
        Ok(())
    }
}
