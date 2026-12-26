//! Native binary model format.
//!
//! Layout (all integers / floats little-endian):
//!
//! ```text
//! magic    8 bytes  "BAMBOOML"
//! version  u32      FORMAT_VERSION
//! kind     u8       ModelKind
//! payload  ...      model specific (see the `encode_*` functions)
//! metadata str      free-form UTF-8 (bindings store JSON: labels, vocabularies, params)
//! checksum u64      FNV-1a 64 of every preceding byte
//! ```
//!
//! Model kind 9 wraps another model with the feature pipeline it was trained
//! behind (ADR-19, ADR-20): its payload is the pipeline (sections, see
//! `codec::encode_pipeline`)
//! followed by the inner model's kind and payload. This is an additive change: no
//! version bump.
//!
//! Model kind 10 is a spectral embedding of a tree model's kernel: its payload is
//! the source model's kind and payload, then the diffusion time, the eigenvalues
//! and, per tree, one `f64s` holding every leaf's training row count and
//! Nyström vector. A pipeline wraps it from outside (kind 9), never its source.
//! Also additive: no version bump.
//!
//! Model kind 11 is an adversarial random forest: its payload is the feature
//! specs, the pruned trees, the out-of-bag accuracy of every round and, per tree,
//! one `f64s` holding every leaf's parameters (`models::arf`). Also additive.
//!
//! Model kind 12 is a causal forest: the feature specs, the trees (leaf values:
//! four moments), the little-bag group size and the training values of average
//! effects (outcome, treatment, their estimates, out-of-bag effects, weights).
//! Model kind 13 is a survival forest: the feature specs, the trees, the
//! estimation rows of every leaf (CSR offsets and rows), the training durations,
//! events and weights and the curve estimator. Both additive.
//!
//! Readers reject unknown versions, truncated input and checksum mismatches, so a
//! corrupted file never yields a silently wrong model.

mod codec;
pub mod onnx;

use crate::error::{BambooForestError, Result};
use crate::features::Pipelined;
use crate::models::arf::AdversarialForest;
use crate::models::boosting::Booster;
use crate::models::causal::CausalForest;
use crate::models::density::DensityModel;
use crate::models::embedding::RandomTreesEmbedding;
use crate::models::encoder::{FrequencyEncoderModel, TargetEncoderModel};
use crate::models::forest::RandomForest;
use crate::models::isolation::IsolationForest;
use crate::models::probreg::ProbabilisticRegressor;
use crate::models::spectral::ForestSpectralEmbedding;
use crate::models::survival::SurvivalForest;
use codec::{Reader, Writer};

/// Current format version. Bump on any layout change and keep old readers.
///
/// History: 1 = initial layout; 2 = isolation forests store hyperplane trees;
/// 3 = boosters store categorical target statistics; 4 = density models store a
/// background Gaussian; 5 = forests may store per-leaf training targets;
/// 6 = isolation forests may store SCiForest range checks; 7 = forests may store
/// their row sampling (out-of-bag proximities); 8 = boosters store categorical
/// combinations; 9 = boosters store category frequencies; 10 = splits may be
/// oblique (sparse projections, the bin edges they read stored once per model),
/// density models store their random rotations; 11 = boosters and probabilistic
/// regressors store their training log (losses at each iteration).
pub const FORMAT_VERSION: u32 = 11;
const MAGIC: &[u8; 8] = b"BAMBOOML";

/// Any serialisable model.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    Forest(RandomForest),
    Boost(Booster),
    Isolation(IsolationForest),
    Embedding(RandomTreesEmbedding),
    Density(DensityModel),
    /// An adversarial random forest (density and generator).
    Arf(AdversarialForest),
    /// A causal forest (heterogeneous treatment effects).
    Causal(CausalForest),
    /// A survival forest (conditional survival curves).
    Survival(SurvivalForest),
    ProbReg(ProbabilisticRegressor),
    TargetEncoder(TargetEncoderModel),
    FrequencyEncoder(FrequencyEncoderModel),
    /// A spectral embedding of a tree model's kernel.
    Spectral(ForestSpectralEmbedding),
    /// A model trained behind a feature pipeline.
    Pipeline(Box<Pipelined>),
}

const PLAN_MAGIC: &[u8; 8] = b"BFPLAN01";

/// Serialise the plan of a distributed fit (`crate::distributed::Plan`): the
/// model kind, its parameters, the features and their bins. Plans only travel
/// between the workers of one fit, so their layout is not versioned like models.
pub(crate) fn encode_plan(
    kind: &str,
    params: &str,
    specs: &[crate::data::FeatureSpec],
    binner: &crate::binning::Binner,
) -> Vec<u8> {
    let mut w = Writer::default();
    w.bytes(PLAN_MAGIC);
    w.str(kind);
    w.str(params);
    codec::encode_specs(&mut w, specs);
    codec::encode_binner(&mut w, binner);
    let sum = fnv1a(&w.buf);
    w.u64(sum);
    w.buf
}

/// Inverse of [`encode_plan`].
pub(crate) fn decode_plan(
    bytes: &[u8],
) -> Result<(
    String,
    String,
    Vec<crate::data::FeatureSpec>,
    crate::binning::Binner,
)> {
    let bad = |m: &str| BambooForestError::Format(format!("distributed plan: {m}"));
    if bytes.len() < PLAN_MAGIC.len() + 8 || &bytes[..PLAN_MAGIC.len()] != PLAN_MAGIC {
        return Err(bad("not a plan"));
    }
    let (body, sum) = bytes.split_at(bytes.len() - 8);
    if fnv1a(body) != u64::from_le_bytes(sum.try_into().expect("8 bytes")) {
        return Err(bad("checksum mismatch"));
    }
    let mut r = Reader::new(&body[PLAN_MAGIC.len()..]);
    let kind = r.str()?;
    let params = r.str()?;
    let specs = codec::decode_specs(&mut r)?;
    let binner = codec::decode_binner(&mut r)?;
    if !r.is_empty() || binner.features.len() != specs.len() {
        return Err(bad("inconsistent layout"));
    }
    Ok((kind, params, specs, binner))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl Model {
    /// Serialise to bytes without metadata.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_with_metadata("")
    }

    /// Deserialise from bytes, discarding metadata.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(Self::from_bytes_with_metadata(bytes)?.0)
    }

    /// Serialise to bytes with a binding-defined metadata string.
    pub fn to_bytes_with_metadata(&self, metadata: &str) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(MAGIC);
        w.u32(FORMAT_VERSION);
        self.encode(&mut w);
        w.str(metadata);
        let sum = fnv1a(&w.buf);
        w.u64(sum);
        w.buf
    }

    /// Features of the model (for a pipeline: the raw columns, then the derived ones).
    pub fn specs(&self) -> &[crate::data::FeatureSpec] {
        match self {
            Self::Forest(m) => &m.specs,
            Self::Boost(m) => &m.specs,
            Self::Isolation(m) => &m.specs,
            Self::Embedding(m) => &m.specs,
            Self::Density(m) => &m.specs,
            Self::Arf(m) => &m.specs,
            Self::Causal(m) => &m.specs,
            Self::Survival(m) => &m.specs,
            Self::ProbReg(m) => &m.specs,
            Self::TargetEncoder(m) => &m.specs,
            Self::FrequencyEncoder(m) => &m.specs,
            Self::Spectral(m) => m.specs(),
            Self::Pipeline(p) => p.model.specs(),
        }
    }

    /// Kind tag and payload.
    fn encode(&self, w: &mut Writer) {
        match self {
            Self::Forest(m) => {
                w.u8(1);
                codec::encode_forest(w, m);
            }
            Self::Boost(m) => {
                w.u8(2);
                codec::encode_booster(w, m);
            }
            Self::Isolation(m) => {
                w.u8(3);
                codec::encode_isolation(w, m);
            }
            Self::Embedding(m) => {
                w.u8(4);
                codec::encode_embedding(w, m);
            }
            Self::Density(m) => {
                w.u8(5);
                codec::encode_density(w, m);
            }
            Self::Arf(m) => {
                w.u8(11);
                codec::encode_arf(w, m);
            }
            Self::Causal(m) => {
                w.u8(12);
                codec::encode_causal(w, m);
            }
            Self::Survival(m) => {
                w.u8(13);
                codec::encode_survival(w, m);
            }
            Self::ProbReg(m) => {
                w.u8(6);
                codec::encode_probreg(w, m);
            }
            Self::TargetEncoder(m) => {
                w.u8(7);
                codec::encode_target_encoder(w, m);
            }
            Self::FrequencyEncoder(m) => {
                w.u8(8);
                codec::encode_frequency_encoder(w, m);
            }
            Self::Spectral(m) => {
                w.u8(10);
                m.source.encode(w);
                w.f64(m.diffusion_time);
                w.f64s(&m.eigenvalues);
                w.len(m.leaf_values.len());
                m.leaf_values.iter().for_each(|v| w.f64s(v));
            }
            Self::Pipeline(p) => {
                w.u8(9);
                codec::encode_pipeline(w, &p.pipeline);
                p.model.encode(w);
            }
        }
    }

    /// Inverse of [`Model::encode`].
    fn decode(r: &mut Reader<'_>, version: u32, nested: bool) -> Result<Self> {
        Ok(match r.u8()? {
            1 => Self::Forest(codec::decode_forest(r, version)?),
            2 => Self::Boost(codec::decode_booster(r, version)?),
            3 => Self::Isolation(codec::decode_isolation(r, version)?),
            4 => Self::Embedding(codec::decode_embedding(r)?),
            5 => Self::Density(codec::decode_density(r, version)?),
            6 => Self::ProbReg(codec::decode_probreg(r, version)?),
            7 => Self::TargetEncoder(codec::decode_target_encoder(r)?),
            8 => Self::FrequencyEncoder(codec::decode_frequency_encoder(r)?),
            9 if !nested => {
                let pipeline = codec::decode_pipeline(r)?;
                let model = Self::decode(r, version, true)?;
                Self::Pipeline(Box::new(Pipelined::new(pipeline, model)?))
            }
            10 => {
                let source = Self::decode(r, version, true)?;
                let diffusion_time = r.f64()?;
                let eigenvalues = r.f64s()?;
                let n_trees = r.len(8)?;
                let leaf_values = (0..n_trees).map(|_| r.f64s()).collect::<Result<Vec<_>>>()?;
                Self::Spectral(ForestSpectralEmbedding::from_parts(
                    source,
                    diffusion_time,
                    eigenvalues,
                    leaf_values,
                )?)
            }
            11 => Self::Arf(codec::decode_arf(r)?),
            12 => Self::Causal(codec::decode_causal(r)?),
            13 => Self::Survival(codec::decode_survival(r)?),
            k => return Err(BambooForestError::Format(format!("unknown model kind {k}"))),
        })
    }

    /// Deserialise from bytes, returning the model and its metadata string.
    pub fn from_bytes_with_metadata(bytes: &[u8]) -> Result<(Self, String)> {
        if bytes.len() < 8 + 4 + 1 + 8 || &bytes[..8] != MAGIC {
            return Err(BambooForestError::Format(
                "not a Bamboo Forest model (bad magic)".into(),
            ));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
        if stored != fnv1a(body) {
            return Err(BambooForestError::Format(
                "checksum mismatch (corrupted model)".into(),
            ));
        }
        let mut r = Reader::new(&body[8..]);
        let version = r.u32()?;
        if !(1..=FORMAT_VERSION).contains(&version) {
            return Err(BambooForestError::Format(format!(
                "unsupported format version {version} (this build reads {FORMAT_VERSION})"
            )));
        }
        let model = Self::decode(&mut r, version, false)?;
        let metadata = r.str()?;
        if !r.is_empty() {
            return Err(BambooForestError::Format(
                "trailing bytes after model".into(),
            ));
        }
        Ok((model, metadata))
    }
}
