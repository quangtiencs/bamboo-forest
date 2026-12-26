//! Primitive and structural encoders / decoders of the binary format.

use crate::binning::{Binner, FeatureBins};
use crate::data::{FeatureKind, FeatureSpec};
use crate::distribution::{Distribution, Multivariate, MvFamily, Positive};
use crate::encoding::OrderedTargetEncoder;
use crate::error::{BambooForestError, Result};
use crate::features::{
    Calcer, FeaturePipeline, GeoFeatures, GeoLayer, GeoPoint, TextColumn, TextConfig, TextFeatures,
};
use crate::geo::{Coord, Crs, Geometry};
use crate::metrics::{MetricLog, TrainingLog};
use crate::models::arf::AdversarialForest;
use crate::models::boosting::Booster;
use crate::models::cat_encoding::{EncodedCombination, EncodedFeature, TargetEncoding};
use crate::models::causal::{CausalFitted, CausalForest};
use crate::models::density::DensityModel;
use crate::models::embedding::RandomTreesEmbedding;
use crate::models::encoder::{FrequencyEncoderModel, TargetEncoderModel};
use crate::models::forest::{Bags, ForestTask, LeafTargets, RandomForest};
use crate::models::isolation::{HyperplaneNode, HyperplaneTree, IsolationForest};
use crate::models::probreg::ProbabilisticRegressor;
use crate::models::survival::{SurvivalEstimator, SurvivalForest};
use crate::objective::Loss;
use crate::objective::rank::{PairMetric, RankLoss, RankObjective};
use crate::tree::{
    BinEdges, Bitset, Node, ObliviousTree, Projection, ProjectionValues, Split, SplitCondition,
    Tree, TreeModel,
};
use std::sync::Arc;

#[derive(Debug, Default)]
pub(super) struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.bytes(&v.to_le_bytes());
    }
    pub fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }
    pub fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }
    pub fn str(&mut self, s: &str) {
        self.len(s.len());
        self.bytes(s.as_bytes());
    }
    pub fn f64s(&mut self, v: &[f64]) {
        self.len(v.len());
        v.iter().for_each(|&x| self.f64(x));
    }
    pub fn u32s(&mut self, v: &[u32]) {
        self.len(v.len());
        v.iter().for_each(|&x| self.u32(x));
    }
    pub fn opt_f64(&mut self, v: Option<f64>) {
        self.bool(v.is_some());
        self.f64(v.unwrap_or(0.0));
    }
    pub fn opt_usize(&mut self, v: Option<usize>) {
        self.bool(v.is_some());
        self.u64(v.unwrap_or(0) as u64);
    }
}

#[derive(Debug)]
pub(super) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

fn truncated() -> BambooForestError {
    BambooForestError::Format("unexpected end of data".into())
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    pub fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(truncated)?;
        let s = self.buf.get(self.pos..end).ok_or_else(truncated)?;
        self.pos = end;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(BambooForestError::Format(format!("invalid bool {v}"))),
        }
    }
    /// Length prefix, sanity-checked against the remaining bytes.
    pub fn len(&mut self, min_item_bytes: usize) -> Result<usize> {
        let n = self.u64()? as usize;
        let remaining = self.buf.len() - self.pos;
        if n.saturating_mul(min_item_bytes.max(1)) > remaining {
            return Err(truncated());
        }
        Ok(n)
    }
    pub fn str(&mut self) -> Result<String> {
        let n = self.len(1)?;
        String::from_utf8(self.take(n)?.to_vec())
            .map_err(|_| BambooForestError::Format("invalid utf-8".into()))
    }
    pub fn f64s(&mut self) -> Result<Vec<f64>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.f64()).collect()
    }
    pub fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.len(4)?;
        (0..n).map(|_| self.u32()).collect()
    }
    pub fn opt_f64(&mut self) -> Result<Option<f64>> {
        let some = self.bool()?;
        let v = self.f64()?;
        Ok(some.then_some(v))
    }
    pub fn opt_usize(&mut self) -> Result<Option<usize>> {
        let some = self.bool()?;
        let v = self.u64()? as usize;
        Ok(some.then_some(v))
    }
}

fn bad(what: &str) -> BambooForestError {
    BambooForestError::Format(format!("invalid {what}"))
}

// ----- building blocks -------------------------------------------------------

pub(super) fn encode_specs(w: &mut Writer, specs: &[FeatureSpec]) {
    w.len(specs.len());
    for s in specs {
        w.str(&s.name);
        match s.kind {
            FeatureKind::Numerical => {
                w.u8(0);
                w.u32(0);
            }
            FeatureKind::Categorical { cardinality } => {
                w.u8(1);
                w.u32(cardinality);
            }
        }
    }
}

pub(super) fn decode_specs(r: &mut Reader<'_>) -> Result<Vec<FeatureSpec>> {
    let n = r.len(13)?;
    (0..n)
        .map(|_| {
            let name = r.str()?;
            let tag = r.u8()?;
            let card = r.u32()?;
            let kind = match tag {
                0 => FeatureKind::Numerical,
                1 => FeatureKind::Categorical { cardinality: card },
                _ => return Err(bad("feature kind")),
            };
            Ok(FeatureSpec { name, kind })
        })
        .collect()
}

/// Bin layouts of a [`Binner`] (distributed-fit plans).
pub(super) fn encode_binner(w: &mut Writer, b: &Binner) {
    w.len(b.features.len());
    for f in &b.features {
        match f {
            FeatureBins::Numerical { edges } => {
                w.u8(0);
                w.f64s(edges);
            }
            FeatureBins::Categorical {
                code_to_bin,
                n_value_bins,
            } => {
                w.u8(1);
                w.u32s(code_to_bin);
                w.u32(*n_value_bins);
            }
        }
    }
}

pub(super) fn decode_binner(r: &mut Reader<'_>) -> Result<Binner> {
    let n = r.len(1)?;
    let mut features = Vec::with_capacity(n);
    for _ in 0..n {
        features.push(match r.u8()? {
            0 => {
                let edges = r.f64s()?;
                if !edges.windows(2).all(|e| e[0] < e[1]) || edges.len() + 2 > 65_536 {
                    return Err(bad("bin edges"));
                }
                FeatureBins::Numerical { edges }
            }
            1 => {
                let code_to_bin = r.u32s()?;
                let n_value_bins = r.u32()?;
                if n_value_bins as usize + 1 > 65_536
                    || code_to_bin.iter().any(|&b| b > n_value_bins)
                {
                    return Err(bad("categorical bins"));
                }
                FeatureBins::Categorical {
                    code_to_bin,
                    n_value_bins,
                }
            }
            _ => return Err(bad("bin layout")),
        });
    }
    Ok(Binner { features })
}

fn encode_bitset(w: &mut Writer, b: &Bitset) {
    w.len(b.words().len());
    b.words().iter().for_each(|&x| w.u64(x));
}

fn decode_bitset(r: &mut Reader<'_>) -> Result<Bitset> {
    let n = r.len(8)?;
    Ok(Bitset::from_words(
        (0..n).map(|_| r.u64()).collect::<Result<_>>()?,
    ))
}

/// Bin edges of the bin-space oblique splits: written with the first split that
/// uses them, then referred to (format version 10).
type SharedEdges = Option<Arc<BinEdges>>;

fn encode_projection(w: &mut Writer, p: &Projection, shared: &mut SharedEdges) {
    w.len(p.features.len());
    p.features.iter().for_each(|&f| w.u32(f));
    w.f64s(&p.weights);
    w.f64(p.threshold);
    match &p.values {
        ProjectionValues::Raw => w.u8(0),
        ProjectionValues::Bin { scale, edges } => {
            w.u8(1);
            w.u32(*scale);
            let known = shared
                .as_ref()
                .is_some_and(|e| Arc::ptr_eq(e, edges) || e == edges);
            w.bool(!known);
            if !known {
                w.len(edges.0.len());
                edges.0.iter().for_each(|e| w.f64s(e));
                *shared = Some(edges.clone());
            }
        }
    }
}

fn decode_projection(r: &mut Reader<'_>, shared: &mut SharedEdges) -> Result<Projection> {
    let n = r.len(4)?;
    let features = (0..n).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
    let weights = r.f64s()?;
    let threshold = r.f64()?;
    let values = match r.u8()? {
        0 => ProjectionValues::Raw,
        1 => {
            let scale = r.u32()?;
            if r.bool()? {
                let m = r.len(8)?;
                let table = (0..m).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
                *shared = Some(Arc::new(BinEdges(table)));
            }
            let edges = shared
                .clone()
                .ok_or_else(|| bad("oblique split bin edges"))?;
            ProjectionValues::Bin { scale, edges }
        }
        _ => return Err(bad("oblique split values")),
    };
    Ok(Projection {
        features,
        weights,
        threshold,
        values,
    })
}

fn encode_split(w: &mut Writer, s: &Split, shared: &mut SharedEdges) {
    w.u32(s.feature);
    match &s.condition {
        SplitCondition::Numerical {
            bin_threshold,
            threshold,
        } => {
            w.u8(0);
            w.u32(*bin_threshold);
            w.f64(*threshold);
        }
        SplitCondition::Categorical {
            bins_left,
            codes_left,
        } => {
            w.u8(1);
            encode_bitset(w, bins_left);
            encode_bitset(w, codes_left);
        }
        SplitCondition::Oblique(p) => {
            w.u8(2);
            encode_projection(w, p, shared);
        }
    }
    w.bool(s.default_left);
    w.u32(s.missing_bin);
}

fn decode_split(r: &mut Reader<'_>, shared: &mut SharedEdges) -> Result<Split> {
    let feature = r.u32()?;
    let condition = match r.u8()? {
        0 => SplitCondition::Numerical {
            bin_threshold: r.u32()?,
            threshold: r.f64()?,
        },
        1 => SplitCondition::Categorical {
            bins_left: decode_bitset(r)?,
            codes_left: decode_bitset(r)?,
        },
        2 => SplitCondition::Oblique(Box::new(decode_projection(r, shared)?)),
        _ => return Err(bad("split condition")),
    };
    Ok(Split {
        feature,
        condition,
        default_left: r.bool()?,
        missing_bin: r.u32()?,
    })
}

fn encode_tree(w: &mut Writer, t: &TreeModel, shared: &mut SharedEdges) {
    match t {
        TreeModel::Standard(t) => {
            w.u8(0);
            w.len(t.n_outputs);
            w.len(t.nodes.len());
            for n in &t.nodes {
                w.bool(n.split.is_some());
                if let Some(s) = &n.split {
                    encode_split(w, s, shared);
                }
                w.u32(n.left);
                w.u32(n.right);
                w.u32(n.leaf);
                w.u32(n.n_samples);
                w.f64(n.weight);
                w.f64(n.gain);
            }
            w.f64s(&t.leaf_values);
        }
        TreeModel::Oblivious(t) => {
            w.u8(1);
            w.len(t.n_outputs);
            w.len(t.splits.len());
            t.splits.iter().for_each(|s| encode_split(w, s, shared));
            w.f64s(&t.leaf_values);
            w.u32s(&t.leaf_counts);
            w.f64s(&t.gains);
        }
    }
}

/// Validate child / leaf indices so that prediction can never index out of bounds
/// or loop forever on a crafted file.
fn check_tree(t: &Tree) -> Result<()> {
    let n = t.nodes.len();
    let k = t.n_outputs.max(1);
    let n_leaves = t.leaf_values.len() / k;
    if n == 0 || t.leaf_values.len() % k != 0 {
        return Err(bad("tree"));
    }
    for (i, node) in t.nodes.iter().enumerate() {
        if node.split.is_some() {
            // Children must come after their parent: guarantees termination.
            let (l, r) = (node.left as usize, node.right as usize);
            if l <= i || r <= i || l >= n || r >= n {
                return Err(bad("tree child index"));
            }
        } else if node.leaf as usize >= n_leaves {
            return Err(bad("tree leaf index"));
        }
    }
    Ok(())
}

fn decode_tree(r: &mut Reader<'_>, shared: &mut SharedEdges) -> Result<TreeModel> {
    match r.u8()? {
        0 => {
            let n_outputs = r.u64()? as usize;
            let n = r.len(33)?;
            let mut nodes = Vec::with_capacity(n);
            for _ in 0..n {
                let split = if r.bool()? {
                    Some(decode_split(r, shared)?)
                } else {
                    None
                };
                nodes.push(Node {
                    split,
                    left: r.u32()?,
                    right: r.u32()?,
                    leaf: r.u32()?,
                    n_samples: r.u32()?,
                    weight: r.f64()?,
                    gain: r.f64()?,
                });
            }
            let tree = Tree {
                nodes,
                leaf_values: r.f64s()?,
                n_outputs,
            };
            check_tree(&tree)?;
            Ok(TreeModel::Standard(tree))
        }
        1 => {
            let n_outputs = r.u64()? as usize;
            let d = r.len(10)?;
            if d > 30 {
                return Err(bad("oblivious depth"));
            }
            let splits = (0..d)
                .map(|_| decode_split(r, shared))
                .collect::<Result<Vec<_>>>()?;
            let leaf_values = r.f64s()?;
            if leaf_values.len() != (1usize << d) * n_outputs {
                return Err(bad("oblivious leaf values"));
            }
            Ok(TreeModel::Oblivious(ObliviousTree {
                splits,
                leaf_values,
                n_outputs,
                leaf_counts: r.u32s()?,
                gains: r.f64s()?,
            }))
        }
        _ => Err(bad("tree kind")),
    }
}

fn check_features(trees: &[TreeModel], n_features: usize) -> Result<()> {
    let ok = |s: &Split| {
        (s.feature as usize) < n_features
            && match &s.condition {
                SplitCondition::Oblique(p) => p.is_valid(n_features),
                _ => true,
            }
    };
    for t in trees {
        let valid = match t {
            TreeModel::Standard(t) => t.nodes.iter().filter_map(|n| n.split.as_ref()).all(ok),
            TreeModel::Oblivious(t) => t.splits.iter().all(ok),
        };
        if !valid {
            return Err(bad("split feature index"));
        }
    }
    Ok(())
}

fn encode_trees(w: &mut Writer, trees: &[TreeModel]) {
    w.len(trees.len());
    let mut shared = None;
    trees.iter().for_each(|t| encode_tree(w, t, &mut shared));
}

fn decode_trees(r: &mut Reader<'_>, n_features: usize) -> Result<Vec<TreeModel>> {
    let n = r.len(9)?;
    let mut shared = None;
    let trees = (0..n)
        .map(|_| decode_tree(r, &mut shared))
        .collect::<Result<Vec<_>>>()?;
    check_features(&trees, n_features)?;
    Ok(trees)
}

fn encode_loss(w: &mut Writer, l: &Loss) {
    let (tag, p) = match *l {
        Loss::SquaredError => (0, 0.0),
        Loss::AbsoluteError => (1, 0.0),
        Loss::Huber { delta } => (2, delta),
        Loss::Quantile { alpha } => (3, alpha),
        Loss::Poisson => (4, 0.0),
        Loss::Gamma => (5, 0.0),
        Loss::Tweedie { power } => (6, power),
        Loss::BinaryLogLoss => (7, 0.0),
        Loss::CrossEntropy => (8, 0.0),
        Loss::MultiLogLoss { n_classes } => (9, n_classes as f64),
        Loss::MultiSquaredError { n_outputs } => (10, n_outputs as f64),
        Loss::Rank(_) => (11, 0.0),
    };
    w.u8(tag);
    w.f64(p);
    if let Loss::Rank(r) = l {
        encode_rank(w, r);
    }
}

/// Settings of a ranking loss (loss tag 11, an additive change: older readers
/// reject the tag, the layout of other losses is unchanged).
fn encode_rank(w: &mut Writer, r: &RankLoss) {
    w.u8(match r.objective {
        RankObjective::Pairwise => 0,
        RankObjective::LambdaRank => 1,
        RankObjective::XeNdcg => 2,
        RankObjective::YetiRank => 3,
        RankObjective::QueryRmse => 4,
        RankObjective::QuerySoftmax => 5,
    });
    w.u8(match r.metric {
        PairMetric::Classic => 0,
        PairMetric::Ndcg => 1,
        PairMetric::Map => 2,
    });
    w.opt_usize(r.top_k);
    w.opt_usize(r.pairs_per_sample);
    w.f64(r.sigma);
    w.bool(r.exp_gain);
    w.bool(r.normalize);
    w.bool(r.score_normalize);
    w.u64(r.permutations as u64);
    w.f64(r.decay);
    w.u64(r.neighbors as u64);
}

fn decode_rank(r: &mut Reader<'_>) -> Result<RankLoss> {
    let objective = match r.u8()? {
        0 => RankObjective::Pairwise,
        1 => RankObjective::LambdaRank,
        2 => RankObjective::XeNdcg,
        3 => RankObjective::YetiRank,
        4 => RankObjective::QueryRmse,
        5 => RankObjective::QuerySoftmax,
        _ => return Err(bad("ranking objective")),
    };
    let metric = match r.u8()? {
        0 => PairMetric::Classic,
        1 => PairMetric::Ndcg,
        2 => PairMetric::Map,
        _ => return Err(bad("ranking metric")),
    };
    Ok(RankLoss {
        objective,
        metric,
        top_k: r.opt_usize()?,
        pairs_per_sample: r.opt_usize()?,
        sigma: r.f64()?,
        exp_gain: r.bool()?,
        normalize: r.bool()?,
        score_normalize: r.bool()?,
        permutations: r.u64()? as usize,
        decay: r.f64()?,
        neighbors: r.u64()? as usize,
    })
}

fn decode_loss(r: &mut Reader<'_>) -> Result<Loss> {
    let tag = r.u8()?;
    let p = r.f64()?;
    Ok(match tag {
        0 => Loss::SquaredError,
        1 => Loss::AbsoluteError,
        2 => Loss::Huber { delta: p },
        3 => Loss::Quantile { alpha: p },
        4 => Loss::Poisson,
        5 => Loss::Gamma,
        6 => Loss::Tweedie { power: p },
        7 => Loss::BinaryLogLoss,
        8 => Loss::CrossEntropy,
        9 => Loss::MultiLogLoss {
            n_classes: p as usize,
        },
        10 => Loss::MultiSquaredError {
            n_outputs: p as usize,
        },
        11 => Loss::Rank(decode_rank(r)?),
        _ => return Err(bad("loss")),
    })
}

fn encode_dist(w: &mut Writer, d: &Distribution) {
    let (tag, p) = match *d {
        Distribution::Normal => (0, 0.0),
        Distribution::LogNormal => (1, 0.0),
        Distribution::Laplace => (2, 0.0),
        Distribution::StudentT { df } => (3, df),
        Distribution::Poisson => (4, 0.0),
        Distribution::NegativeBinomial => (5, 0.0),
        Distribution::Exponential => (6, 0.0),
        Distribution::Gamma => (7, 0.0),
        Distribution::Weibull => (8, 0.0),
        Distribution::Beta => (9, 0.0),
        Distribution::ZeroInflatedPoisson => (10, 0.0),
        Distribution::Logistic => (11, 0.0),
        Distribution::LogLogistic => (12, 0.0),
        Distribution::InverseGaussian => (13, 0.0),
        Distribution::Lomax => (14, 0.0),
        Distribution::Gumbel => (15, 0.0),
        Distribution::ZeroInflatedNegativeBinomial => (16, 0.0),
        Distribution::Tweedie { power } => (17, power),
        Distribution::Hurdle(Positive::Gamma) => (18, 0.0),
        Distribution::Hurdle(Positive::LogNormal) => (19, 0.0),
        Distribution::Multivariate(m) => {
            // Tag, degrees of freedom (0 for the normal), then the dimension.
            let (tag, df) = match m.family {
                MvFamily::Normal => (20, 0.0),
                MvFamily::StudentT { df } => (21, df),
            };
            w.u8(tag);
            w.f64(df);
            w.u32(m.dim as u32);
            return;
        }
    };
    w.u8(tag);
    w.f64(p);
}

fn decode_dist(r: &mut Reader<'_>) -> Result<Distribution> {
    let tag = r.u8()?;
    let p = r.f64()?;
    Ok(match tag {
        0 => Distribution::Normal,
        1 => Distribution::LogNormal,
        2 => Distribution::Laplace,
        3 => Distribution::StudentT { df: p },
        4 => Distribution::Poisson,
        5 => Distribution::NegativeBinomial,
        6 => Distribution::Exponential,
        7 => Distribution::Gamma,
        8 => Distribution::Weibull,
        9 => Distribution::Beta,
        10 => Distribution::ZeroInflatedPoisson,
        11 => Distribution::Logistic,
        12 => Distribution::LogLogistic,
        13 => Distribution::InverseGaussian,
        14 => Distribution::Lomax,
        15 => Distribution::Gumbel,
        16 => Distribution::ZeroInflatedNegativeBinomial,
        17 => Distribution::Tweedie { power: p },
        18 => Distribution::Hurdle(Positive::Gamma),
        19 => Distribution::Hurdle(Positive::LogNormal),
        20 | 21 => Distribution::Multivariate(Multivariate {
            family: if tag == 20 {
                MvFamily::Normal
            } else {
                MvFamily::StudentT { df: p }
            },
            dim: r.u32()? as usize,
        }),
        _ => return Err(bad("distribution")),
    })
}

fn check_outputs(trees: &[TreeModel], k: usize) -> Result<()> {
    if trees.iter().all(|t| t.n_outputs() == k) {
        Ok(())
    } else {
        Err(bad("tree output count"))
    }
}

// ----- models -----------------------------------------------------------------

pub(super) fn encode_forest(w: &mut Writer, m: &RandomForest) {
    match m.task {
        ForestTask::Regression { n_targets } => {
            w.u8(0);
            w.len(n_targets);
        }
        ForestTask::Classification { n_classes } => {
            w.u8(1);
            w.len(n_classes);
        }
    }
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    w.f64s(&m.feature_importances);
    w.opt_f64(m.oob_score);
    // Since format version 5: per-leaf training targets (quantile forests).
    w.len(m.leaf_targets.len());
    for lt in &m.leaf_targets {
        w.u32s(&lt.offsets);
        w.f64s(&lt.values);
        w.f64s(&lt.weights);
    }
    // Since format version 7: row sampling (flag, rows, bootstrap, fraction, seeds).
    match &m.bags {
        None => w.u8(0),
        Some(b) => {
            w.u8(1);
            w.u64(b.n_rows as u64);
            w.u8(b.bootstrap as u8);
            w.f64(b.max_samples);
            w.len(b.seeds.len());
            for &s in &b.seeds {
                w.u64(s);
            }
        }
    }
}

pub(super) fn decode_forest(r: &mut Reader<'_>, version: u32) -> Result<RandomForest> {
    let tag = r.u8()?;
    let k = r.u64()? as usize;
    let task = match tag {
        0 => ForestTask::Regression { n_targets: k },
        1 => ForestTask::Classification { n_classes: k },
        _ => return Err(bad("forest task")),
    };
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    check_outputs(&trees, k)?;
    let feature_importances = r.f64s()?;
    let oob_score = r.opt_f64()?;
    let mut leaf_targets = Vec::new();
    if version >= 5 {
        let n = r.len(24)?;
        if n != 0 && n != trees.len() {
            return Err(bad("leaf targets"));
        }
        for tree in &trees {
            if leaf_targets.len() == n {
                break;
            }
            let lt = LeafTargets {
                offsets: r.u32s()?,
                values: r.f64s()?,
                weights: r.f64s()?,
            };
            let ok = lt.offsets.len() == tree.n_leaves() + 1
                && lt.offsets.first() == Some(&0)
                && lt.offsets.windows(2).all(|w| w[0] <= w[1])
                && lt.offsets.last().map(|&e| e as usize) == Some(lt.values.len())
                && lt.weights.len() == lt.values.len();
            if !ok {
                return Err(bad("leaf targets"));
            }
            leaf_targets.push(lt);
        }
    }
    let bags = if version >= 7 && r.u8()? == 1 {
        let n_rows = r.u64()? as usize;
        let bootstrap = r.u8()? == 1;
        let max_samples = r.f64()?;
        let n = r.len(8)?;
        if n != trees.len() || !(max_samples > 0.0 && max_samples <= 1.0) {
            return Err(bad("forest bags"));
        }
        let seeds = (0..n).map(|_| r.u64()).collect::<Result<Vec<u64>>>()?;
        Some(Bags {
            n_rows,
            bootstrap,
            max_samples,
            seeds,
        })
    } else {
        None
    };
    Ok(RandomForest {
        task,
        specs,
        trees,
        feature_importances,
        oob_score,
        leaf_targets,
        bags,
    })
}

pub(super) fn encode_booster(w: &mut Writer, m: &Booster) {
    encode_loss(w, &m.loss);
    encode_specs(w, &m.specs);
    // Since format version 3: categorical target statistics.
    w.len(m.cat_encoding.features.len());
    for f in &m.cat_encoding.features {
        w.len(f.feature);
        w.len(f.encoders.len());
        for e in &f.encoders {
            encode_ordered_encoder(w, e);
        }
    }
    w.f64s(&m.base_score);
    encode_trees(w, &m.trees);
    w.opt_usize(m.best_iteration);
    w.f64s(&m.eval_history);
    w.f64s(&m.feature_importances);
    // Since format version 8: categorical combinations (after the trees, which
    // index their columns, so that older files end here).
    w.len(m.cat_encoding.combinations.len());
    for c in &m.cat_encoding.combinations {
        w.len(c.features.len());
        for (&f, &card) in c.features.iter().zip(&c.cardinalities) {
            w.len(f);
            w.u32(card);
        }
        w.len(c.keys.len());
        for &k in &c.keys {
            w.u64(k);
        }
        w.len(c.encoders.len());
        for e in &c.encoders {
            encode_ordered_encoder(w, e);
        }
    }
    // Since format version 9: category frequency tables, features then combinations.
    let counters = m.cat_encoding.features.iter().map(|f| &f.counter);
    for c in counters.chain(m.cat_encoding.combinations.iter().map(|c| &c.counter)) {
        w.u8(u8::from(c.is_some()));
        if let Some(t) = c {
            w.f64s(t);
        }
    }
    // Since format version 11: the training log.
    encode_log(w, &m.log);
}

fn encode_log(w: &mut Writer, log: &TrainingLog) {
    w.str(&log.loss);
    w.bool(log.loss_higher_is_better);
    w.f64s(&log.train_loss);
    w.f64s(&log.eval_loss);
    w.len(log.metrics.len());
    for m in &log.metrics {
        w.str(&m.name);
        w.bool(m.higher_is_better);
        w.f64s(&m.values);
    }
}

/// The training log (format version 11), empty in older files.
fn decode_log(r: &mut Reader<'_>, version: u32) -> Result<TrainingLog> {
    if version < 11 {
        return Ok(TrainingLog::default());
    }
    Ok(TrainingLog {
        loss: r.str()?,
        loss_higher_is_better: r.bool()?,
        train_loss: r.f64s()?,
        eval_loss: r.f64s()?,
        metrics: {
            let n = r.len(17)?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(MetricLog {
                    name: r.str()?,
                    higher_is_better: r.bool()?,
                    values: r.f64s()?,
                });
            }
            out
        },
    })
}

/// An optional frequency table of `n` entries (version 9 counters).
fn decode_counter(r: &mut Reader<'_>, n: usize) -> Result<Option<Vec<f64>>> {
    match r.u8()? {
        0 => Ok(None),
        1 => {
            let t = r.f64s()?;
            if t.len() != n || t.iter().any(|v| !(0.0..=1.0).contains(v)) {
                return Err(bad("category frequencies"));
            }
            Ok(Some(t))
        }
        _ => Err(bad("category frequencies")),
    }
}

fn decode_combinations(
    r: &mut Reader<'_>,
    specs: &[FeatureSpec],
) -> Result<Vec<EncodedCombination>> {
    let n = r.len(24)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let n_f = r.len(12)?;
        let mut features = Vec::with_capacity(n_f);
        let mut cardinalities = Vec::with_capacity(n_f);
        for _ in 0..n_f {
            let f = r.u64()? as usize;
            let card = r.u32()?;
            let matches = matches!(
                specs.get(f).map(|s| s.kind),
                Some(FeatureKind::Categorical { cardinality }) if cardinality == card
            );
            if !matches || features.last().is_some_and(|&p| p >= f) {
                return Err(bad("combined feature"));
            }
            features.push(f);
            cardinalities.push(card);
        }
        let n_keys = r.len(8)?;
        let keys = (0..n_keys).map(|_| r.u64()).collect::<Result<Vec<u64>>>()?;
        let n_enc = r.len(32)?;
        let encoders = (0..n_enc)
            .map(|_| decode_ordered_encoder(r))
            .collect::<Result<Vec<_>>>()?;
        let sorted = keys.windows(2).all(|w| w[0] < w[1]);
        let sized = encoders.iter().all(|e| e.sums.len() == keys.len() + 1);
        if features.len() < 2 || !sorted || encoders.is_empty() || !sized {
            return Err(bad("combination statistics"));
        }
        out.push(EncodedCombination {
            features,
            cardinalities,
            keys,
            encoders,
            counter: None,
        });
    }
    Ok(out)
}

fn encode_ordered_encoder(w: &mut Writer, e: &OrderedTargetEncoder) {
    w.f64(e.prior_weight);
    w.f64(e.prior);
    w.f64s(&e.sums);
    w.f64s(&e.counts);
}

fn decode_ordered_encoder(r: &mut Reader<'_>) -> Result<OrderedTargetEncoder> {
    let prior_weight = r.f64()?;
    let prior = r.f64()?;
    let sums = r.f64s()?;
    let counts = r.f64s()?;
    let valid_weight = prior_weight > 0.0;
    if !valid_weight || sums.is_empty() || sums.len() != counts.len() {
        return Err(bad("target statistics"));
    }
    Ok(OrderedTargetEncoder {
        prior_weight,
        prior,
        sums,
        counts,
    })
}

pub(super) fn encode_target_encoder(w: &mut Writer, m: &TargetEncoderModel) {
    encode_specs(w, &m.specs);
    w.u64(m.seed);
    w.len(m.encoders.len());
    m.encoders.iter().for_each(|e| encode_ordered_encoder(w, e));
}

pub(super) fn decode_target_encoder(r: &mut Reader<'_>) -> Result<TargetEncoderModel> {
    let specs = decode_specs(r)?;
    let seed = r.u64()?;
    let n = r.len(32)?;
    let encoders = (0..n)
        .map(|_| decode_ordered_encoder(r))
        .collect::<Result<Vec<_>>>()?;
    let all_categorical = specs
        .iter()
        .all(|s| matches!(s.kind, FeatureKind::Categorical { .. }));
    if encoders.len() != specs.len() || !all_categorical {
        return Err(bad("target encoder"));
    }
    Ok(TargetEncoderModel {
        specs,
        seed,
        encoders,
    })
}

pub(super) fn encode_frequency_encoder(w: &mut Writer, m: &FrequencyEncoderModel) {
    encode_specs(w, &m.specs);
    w.len(m.tables.len());
    m.tables.iter().for_each(|t| w.f64s(t));
}

pub(super) fn decode_frequency_encoder(r: &mut Reader<'_>) -> Result<FrequencyEncoderModel> {
    let specs = decode_specs(r)?;
    let n = r.len(8)?;
    let tables = (0..n).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
    let consistent = tables.len() == specs.len()
        && specs.iter().zip(&tables).all(|(s, t)| match s.kind {
            FeatureKind::Categorical { cardinality } => t.len() == cardinality as usize + 1,
            FeatureKind::Numerical => false,
        });
    if !consistent {
        return Err(bad("frequency encoder"));
    }
    Ok(FrequencyEncoderModel { specs, tables })
}

fn decode_target_encoding(r: &mut Reader<'_>, specs: &[FeatureSpec]) -> Result<TargetEncoding> {
    let n = r.len(16)?;
    let mut features: Vec<EncodedFeature> = Vec::with_capacity(n);
    for _ in 0..n {
        let feature = r.u64()? as usize;
        let categorical = matches!(
            specs.get(feature).map(|s| s.kind),
            Some(FeatureKind::Categorical { .. })
        );
        if !categorical || features.last().is_some_and(|f| f.feature >= feature) {
            return Err(bad("encoded feature"));
        }
        let n_enc = r.len(32)?;
        let mut encoders = Vec::with_capacity(n_enc);
        for _ in 0..n_enc {
            encoders.push(decode_ordered_encoder(r)?);
        }
        if encoders.is_empty() {
            return Err(bad("target statistics"));
        }
        features.push(EncodedFeature {
            feature,
            encoders,
            counter: None,
        });
    }
    Ok(TargetEncoding {
        features,
        combinations: Vec::new(),
    })
}

pub(super) fn decode_booster(r: &mut Reader<'_>, version: u32) -> Result<Booster> {
    let loss = decode_loss(r)?;
    let specs = decode_specs(r)?;
    let cat_encoding = if version >= 3 {
        decode_target_encoding(r, &specs)?
    } else {
        TargetEncoding::default()
    };
    let base_score = r.f64s()?;
    if base_score.len() != loss.n_outputs() {
        return Err(bad("base score"));
    }
    let n = r.len(9)?;
    let mut shared = None;
    let trees = (0..n)
        .map(|_| decode_tree(r, &mut shared))
        .collect::<Result<Vec<_>>>()?;
    check_outputs(&trees, base_score.len())?;
    let best_iteration = r.opt_usize()?;
    let eval_history = r.f64s()?;
    let feature_importances = r.f64s()?;
    let mut cat_encoding = cat_encoding;
    if version >= 8 {
        cat_encoding.combinations = decode_combinations(r, &specs)?;
    }
    if version >= 9 {
        for f in &mut cat_encoding.features {
            f.counter = decode_counter(r, f.encoders[0].sums.len())?;
        }
        for c in &mut cat_encoding.combinations {
            c.counter = decode_counter(r, c.keys.len() + 1)?;
        }
    }
    // Trees index the encoded dataset's columns.
    check_features(&trees, cat_encoding.n_columns(specs.len()))?;
    let log = decode_log(r, version)?;
    Ok(Booster {
        loss,
        specs,
        base_score,
        trees,
        best_iteration,
        eval_history,
        log,
        feature_importances,
        cat_encoding,
    })
}

pub(super) fn encode_isolation(w: &mut Writer, m: &IsolationForest) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    w.len(m.max_samples);
    w.f64(m.offset);
    // Since format version 2.
    w.len(m.hyperplane_trees.len());
    for t in &m.hyperplane_trees {
        w.len(t.nodes.len());
        for n in &t.nodes {
            w.u32s(&n.features);
            w.f64s(&n.normal);
            w.f64s(&n.point);
            w.u32(n.left);
            w.u32(n.right);
            w.f64(n.value);
        }
    }
    // Since format version 6: SCiForest range checks (no trees = none).
    let with_ranges = m.hyperplane_trees.iter().any(|t| !t.ranges.is_empty());
    w.len(if with_ranges {
        m.hyperplane_trees.len()
    } else {
        0
    });
    if with_ranges {
        for t in &m.hyperplane_trees {
            w.f64s(&t.ranges);
        }
    }
}

pub(super) fn decode_isolation(r: &mut Reader<'_>, version: u32) -> Result<IsolationForest> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    check_outputs(&trees, 1)?;
    let max_samples = r.u64()? as usize;
    let offset = r.f64()?;
    let mut hyperplane_trees = Vec::new();
    if version >= 2 {
        let n_trees = r.len(8)?;
        for _ in 0..n_trees {
            let n_nodes = r.len(1)?;
            let mut nodes = Vec::with_capacity(n_nodes.min(1 << 20));
            for _ in 0..n_nodes {
                let node = HyperplaneNode {
                    features: r.u32s()?,
                    normal: r.f64s()?,
                    point: r.f64s()?,
                    left: r.u32()?,
                    right: r.u32()?,
                    value: r.f64()?,
                };
                let k = node.features.len();
                let leaf = k == 0;
                let children_ok =
                    leaf || ((node.left as usize) < n_nodes && (node.right as usize) < n_nodes);
                if node.normal.len() != k
                    || node.point.len() != k
                    || !children_ok
                    || node.features.iter().any(|&f| f as usize >= specs.len())
                {
                    return Err(BambooForestError::Format(
                        "invalid hyperplane tree node".into(),
                    ));
                }
                nodes.push(node);
            }
            // Children always follow their parent, so traversal terminates.
            for (i, n) in nodes.iter().enumerate() {
                if !n.features.is_empty() && (n.left as usize <= i || n.right as usize <= i) {
                    return Err(BambooForestError::Format(
                        "invalid hyperplane tree order".into(),
                    ));
                }
            }
            if nodes.is_empty() {
                return Err(BambooForestError::Format("empty hyperplane tree".into()));
            }
            hyperplane_trees.push(HyperplaneTree {
                nodes,
                ranges: Vec::new(),
            });
        }
    }
    if version >= 6 {
        let n_ranged = r.len(8)?;
        if n_ranged != 0 && n_ranged != hyperplane_trees.len() {
            return Err(BambooForestError::Format(
                "invalid isolation range section".into(),
            ));
        }
        for t in hyperplane_trees.iter_mut().take(n_ranged) {
            t.ranges = r.f64s()?;
            if !t.ranges.is_empty() && t.ranges.len() != 2 * t.nodes.len() {
                return Err(BambooForestError::Format(
                    "invalid isolation range section".into(),
                ));
            }
        }
    }
    Ok(IsolationForest {
        specs,
        trees,
        hyperplane_trees,
        max_samples,
        offset,
    })
}

pub(super) fn encode_embedding(w: &mut Writer, m: &RandomTreesEmbedding) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
}

pub(super) fn decode_embedding(r: &mut Reader<'_>) -> Result<RandomTreesEmbedding> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    Ok(RandomTreesEmbedding::from_trees(specs, trees))
}

pub(super) fn encode_density(w: &mut Writer, m: &DensityModel) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    w.len(m.bounds.len());
    m.bounds.iter().for_each(|b| w.f64s(b));
    // Since format version 4: background Gaussian.
    w.f64(m.tail_weight);
    w.f64s(&m.tail_mean);
    w.f64s(&m.tail_std);
    // Since format version 10: random rotations.
    w.f64s(&m.rotation_center);
    w.f64s(&m.rotation_scale);
    w.len(m.rotations.len());
    m.rotations.iter().for_each(|q| w.f64s(q));
}

pub(super) fn decode_density(r: &mut Reader<'_>, version: u32) -> Result<DensityModel> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    // Constant leaves (one value) or linear ones (log-density + one slope per dimension).
    if !trees
        .iter()
        .all(|t| t.n_outputs() == 1 || t.n_outputs() == 1 + specs.len())
    {
        return Err(bad("tree output count"));
    }
    let n = r.len(8)?;
    let bounds = (0..n).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
    if bounds.len() != trees.len() || bounds.iter().any(|b| b.len() != 2 * specs.len()) {
        return Err(bad("density bounds"));
    }
    let (tail_weight, tail_mean, tail_std) = if version >= 4 {
        (r.f64()?, r.f64s()?, r.f64s()?)
    } else {
        (0.0, vec![0.0; specs.len()], vec![1.0; specs.len()])
    };
    let valid_weight = (0.0..1.0).contains(&tail_weight);
    if !valid_weight
        || tail_mean.len() != specs.len()
        || tail_std.len() != specs.len()
        || tail_std.iter().any(|s| !(s.is_finite() && *s > 0.0))
    {
        return Err(bad("density tail"));
    }
    let (rotation_center, rotation_scale, rotations) = if version >= 10 {
        let center = r.f64s()?;
        let scale = r.f64s()?;
        let n = r.len(8)?;
        let qs = (0..n).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
        (center, scale, qs)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let d = specs.len();
    let rotated = !rotations.is_empty();
    if (rotated
        && (rotations.len() != trees.len()
            || rotations
                .iter()
                .any(|q| q.len() != d * d || q.iter().any(|v| !v.is_finite()))
            || rotation_center.len() != d
            || rotation_scale.len() != d
            || rotation_scale.iter().any(|s| !(s.is_finite() && *s > 0.0))))
        || (!rotated && (!rotation_center.is_empty() || !rotation_scale.is_empty()))
    {
        return Err(bad("density rotations"));
    }
    Ok(DensityModel {
        specs,
        trees,
        bounds,
        tail_weight,
        tail_mean,
        tail_std,
        rotation_center,
        rotation_scale,
        rotations,
    })
}

pub(super) fn encode_arf(w: &mut Writer, m: &AdversarialForest) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    w.f64s(&m.accuracies);
    w.len(m.leaves.len());
    m.leaves.iter().for_each(|v| w.f64s(v));
}

pub(super) fn decode_arf(r: &mut Reader<'_>) -> Result<AdversarialForest> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    let accuracies = r.f64s()?;
    let n_trees = r.len(8)?;
    let leaves = (0..n_trees).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
    AdversarialForest::from_parts(specs, trees, leaves, accuracies)
}

pub(super) fn encode_causal(w: &mut Writer, m: &CausalForest) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    w.len(m.ci_group_size);
    let f = &m.fitted;
    for v in [
        &f.outcome,
        &f.treatment,
        &f.outcome_hat,
        &f.treatment_hat,
        &f.oob_effect,
        &f.weight,
    ] {
        w.f64s(v);
    }
}

pub(super) fn decode_causal(r: &mut Reader<'_>) -> Result<CausalForest> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    let ci_group_size = r.len(0)?;
    let fitted = CausalFitted {
        outcome: r.f64s()?,
        treatment: r.f64s()?,
        outcome_hat: r.f64s()?,
        treatment_hat: r.f64s()?,
        oob_effect: r.f64s()?,
        weight: r.f64s()?,
    };
    CausalForest::from_parts(specs, trees, ci_group_size, fitted)
}

pub(super) fn encode_survival(w: &mut Writer, m: &SurvivalForest) {
    encode_specs(w, &m.specs);
    encode_trees(w, &m.trees);
    for leaves in &m.members {
        w.u32s(&leaves.offsets);
        w.u32s(&leaves.rows);
    }
    w.f64s(&m.duration);
    let events: Vec<u32> = m.event.iter().map(|&e| u32::from(e)).collect();
    w.u32s(&events);
    w.f64s(&m.weight);
    w.u8(match m.prediction {
        SurvivalEstimator::KaplanMeier => 0,
        SurvivalEstimator::NelsonAalen => 1,
    });
}

pub(super) fn decode_survival(r: &mut Reader<'_>) -> Result<SurvivalForest> {
    let specs = decode_specs(r)?;
    let trees = decode_trees(r, specs.len())?;
    let mut members = Vec::with_capacity(trees.len());
    for _ in 0..trees.len() {
        let offsets = r.u32s()?;
        let rows = r.u32s()?;
        let ok = !offsets.is_empty()
            && offsets[0] == 0
            && offsets.windows(2).all(|p| p[0] <= p[1])
            && *offsets.last().expect("not empty") as usize == rows.len();
        if !ok {
            return Err(bad("survival leaf rows"));
        }
        members.push(crate::models::grf::LeafRows { offsets, rows });
    }
    let duration = r.f64s()?;
    let event = r
        .u32s()?
        .into_iter()
        .map(|e| match e {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("survival events")),
        })
        .collect::<Result<Vec<bool>>>()?;
    let weight = r.f64s()?;
    let prediction = match r.u8()? {
        0 => SurvivalEstimator::KaplanMeier,
        1 => SurvivalEstimator::NelsonAalen,
        _ => return Err(bad("survival estimator")),
    };
    SurvivalForest::from_parts(specs, trees, members, duration, event, weight, prediction)
}

pub(super) fn encode_probreg(w: &mut Writer, m: &ProbabilisticRegressor) {
    encode_dist(w, &m.distribution);
    encode_specs(w, &m.specs);
    w.f64s(&m.base_params);
    encode_trees(w, &m.trees);
    w.opt_usize(m.best_iteration);
    w.f64s(&m.eval_history);
    w.f64s(&m.feature_importances);
    // Since format version 11: the training log.
    encode_log(w, &m.log);
}

pub(super) fn decode_probreg(r: &mut Reader<'_>, version: u32) -> Result<ProbabilisticRegressor> {
    let distribution = decode_dist(r)?;
    let specs = decode_specs(r)?;
    let base_params = r.f64s()?;
    if base_params.len() != distribution.n_params() {
        return Err(bad("base parameters"));
    }
    let trees = decode_trees(r, specs.len())?;
    check_outputs(&trees, base_params.len())?;
    Ok(ProbabilisticRegressor {
        distribution,
        specs,
        base_params,
        trees,
        best_iteration: r.opt_usize()?,
        eval_history: r.f64s()?,
        feature_importances: r.f64s()?,
        log: decode_log(r, version)?,
    })
}

// -- feature pipelines ----------------------------------------------------------------

fn encode_path(w: &mut Writer, path: &[Coord]) {
    w.len(path.len());
    for c in path {
        w.f64(c[0]);
        w.f64(c[1]);
    }
}

fn decode_path(r: &mut Reader<'_>) -> Result<Vec<Coord>> {
    let n = r.len(16)?;
    (0..n).map(|_| Ok([r.f64()?, r.f64()?])).collect()
}

fn encode_geometry(w: &mut Writer, g: &Geometry) {
    encode_path(w, &g.points);
    w.len(g.lines.len());
    g.lines.iter().for_each(|l| encode_path(w, l));
    w.len(g.polygons.len());
    for p in &g.polygons {
        w.len(p.len());
        p.iter().for_each(|ring| encode_path(w, ring));
    }
}

fn decode_geometry(r: &mut Reader<'_>) -> Result<Geometry> {
    let points = decode_path(r)?;
    let n = r.len(8)?;
    let lines = (0..n).map(|_| decode_path(r)).collect::<Result<_>>()?;
    let n = r.len(8)?;
    let polygons = (0..n)
        .map(|_| {
            let k = r.len(8)?;
            (0..k).map(|_| decode_path(r)).collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    Ok(Geometry {
        points,
        lines,
        polygons,
    })
}

/// Pipeline layout: a list of sections, each a tag then its payload.
///
/// * tag 1, text: `max_tokens`, `min_count`, `ngrams`, columns (`name`, `column`,
///   vocabulary);
/// * tag 2, geo: `crs` (0 wgs84, 1 planar), points (`name`, `lat`, `lng`), layers
///   (`name`, calcers (0 region-first, 1 region-all, 2 distance, 3 nearest),
///   `max_distance`, `categories`, geometries (`category`, parts)); a layer's
///   geometries are stored once whatever its number of calcers.
pub(super) fn encode_pipeline(w: &mut Writer, p: &FeaturePipeline) {
    w.len(usize::from(p.text.is_some()) + usize::from(p.geo.is_some()));
    if let Some(t) = &p.text {
        w.u8(1);
        w.len(t.config.max_tokens);
        w.len(t.config.min_count);
        w.len(t.config.ngrams);
        w.len(t.columns.len());
        for c in &t.columns {
            w.str(&c.name);
            w.u32(c.column);
            let vocab = c.vocabulary.as_deref().unwrap_or_default();
            w.len(vocab.len());
            vocab.iter().for_each(|t| w.str(t));
        }
    }
    if let Some(g) = &p.geo {
        w.u8(2);
        w.u8(match g.crs {
            Crs::Wgs84 => 0,
            Crs::Planar => 1,
        });
        w.len(g.points.len());
        for pt in &g.points {
            w.str(&pt.name);
            w.u32(pt.lat);
            w.u32(pt.lng);
        }
        w.len(g.layers.len());
        for l in &g.layers {
            w.str(&l.name);
            w.len(l.calcers.len());
            for c in &l.calcers {
                w.u8(match c {
                    Calcer::RegionFirst => 0,
                    Calcer::RegionAll => 1,
                    Calcer::Distance => 2,
                    Calcer::Nearest => 3,
                });
            }
            w.f64(l.max_distance);
            w.len(l.categories.len());
            l.categories.iter().for_each(|c| w.str(c));
            w.len(l.geometries.len());
            for (g, &c) in l.geometries.iter().zip(&l.category_of) {
                w.u32(c);
                encode_geometry(w, g);
            }
        }
    }
}

fn decode_text(r: &mut Reader<'_>) -> Result<TextFeatures> {
    let config = TextConfig {
        max_tokens: r.u64()? as usize,
        min_count: r.u64()? as usize,
        ngrams: r.u64()? as usize,
    };
    let n = r.len(20)?;
    let columns = (0..n)
        .map(|_| {
            let name = r.str()?;
            let column = r.u32()?;
            let k = r.len(8)?;
            let vocabulary = (0..k).map(|_| r.str()).collect::<Result<Vec<_>>>()?;
            Ok(TextColumn {
                name,
                column,
                vocabulary: Some(vocabulary),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TextFeatures { config, columns })
}

fn decode_geo(r: &mut Reader<'_>) -> Result<GeoFeatures> {
    let crs = match r.u8()? {
        0 => Crs::Wgs84,
        1 => Crs::Planar,
        v => return Err(bad(&format!("crs {v}"))),
    };
    let n = r.len(16)?;
    let points = (0..n)
        .map(|_| {
            Ok(GeoPoint {
                name: r.str()?,
                lat: r.u32()?,
                lng: r.u32()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let n = r.len(10)?;
    let layers = (0..n)
        .map(|_| {
            let name = r.str()?;
            let k = r.len(1)?;
            let calcers = (0..k)
                .map(|_| match r.u8()? {
                    0 => Ok(Calcer::RegionFirst),
                    1 => Ok(Calcer::RegionAll),
                    2 => Ok(Calcer::Distance),
                    3 => Ok(Calcer::Nearest),
                    v => Err(bad(&format!("calcer {v}"))),
                })
                .collect::<Result<Vec<_>>>()?;
            let max_distance = r.f64()?;
            let k = r.len(8)?;
            let categories = (0..k).map(|_| r.str()).collect::<Result<Vec<_>>>()?;
            let k = r.len(28)?;
            let mut geometries = Vec::with_capacity(k);
            let mut category_of = Vec::with_capacity(k);
            for _ in 0..k {
                category_of.push(r.u32()?);
                geometries.push(decode_geometry(r)?);
            }
            GeoLayer::new(
                name,
                calcers,
                crs,
                geometries,
                categories,
                category_of,
                max_distance,
            )
            .map_err(|e| bad(&e.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GeoFeatures {
        crs,
        points,
        layers,
    })
}

pub(super) fn decode_pipeline(r: &mut Reader<'_>) -> Result<FeaturePipeline> {
    let mut p = FeaturePipeline::default();
    let n = r.len(1)?;
    for _ in 0..n {
        match r.u8()? {
            1 if p.text.is_none() => p.text = Some(decode_text(r)?),
            2 if p.geo.is_none() => p.geo = Some(decode_geo(r)?),
            t => return Err(bad(&format!("pipeline section {t}"))),
        }
    }
    Ok(p)
}
