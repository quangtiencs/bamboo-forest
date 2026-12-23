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
//! Readers reject unknown versions, truncated input and checksum mismatches, so a
//! corrupted file never yields a silently wrong model.

mod codec;
pub mod onnx;

use crate::error::{BambooError, Result};
use crate::models::boosting::Booster;
use crate::models::density::DensityModel;
use crate::models::embedding::RandomTreesEmbedding;
use crate::models::encoder::{FrequencyEncoderModel, TargetEncoderModel};
use crate::models::forest::RandomForest;
use crate::models::isolation::IsolationForest;
use crate::models::probreg::ProbabilisticRegressor;
use codec::{Reader, Writer};

/// Current format version. Bump on any layout change and keep old readers.
///
/// History: 1 = initial layout; 2 = isolation forests store hyperplane trees;
/// 3 = boosters store categorical target statistics; 4 = density models store a
/// background Gaussian; 5 = forests may store per-leaf training targets;
/// 6 = isolation forests may store SCiForest range checks.
pub const FORMAT_VERSION: u32 = 6;
const MAGIC: &[u8; 8] = b"BAMBOOML";

/// Any serialisable model.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    Forest(RandomForest),
    Boost(Booster),
    Isolation(IsolationForest),
    Embedding(RandomTreesEmbedding),
    Density(DensityModel),
    ProbReg(ProbabilisticRegressor),
    TargetEncoder(TargetEncoderModel),
    FrequencyEncoder(FrequencyEncoderModel),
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
        match self {
            Self::Forest(m) => {
                w.u8(1);
                codec::encode_forest(&mut w, m);
            }
            Self::Boost(m) => {
                w.u8(2);
                codec::encode_booster(&mut w, m);
            }
            Self::Isolation(m) => {
                w.u8(3);
                codec::encode_isolation(&mut w, m);
            }
            Self::Embedding(m) => {
                w.u8(4);
                codec::encode_embedding(&mut w, m);
            }
            Self::Density(m) => {
                w.u8(5);
                codec::encode_density(&mut w, m);
            }
            Self::ProbReg(m) => {
                w.u8(6);
                codec::encode_probreg(&mut w, m);
            }
            Self::TargetEncoder(m) => {
                w.u8(7);
                codec::encode_target_encoder(&mut w, m);
            }
            Self::FrequencyEncoder(m) => {
                w.u8(8);
                codec::encode_frequency_encoder(&mut w, m);
            }
        }
        w.str(metadata);
        let sum = fnv1a(&w.buf);
        w.u64(sum);
        w.buf
    }

    /// Deserialise from bytes, returning the model and its metadata string.
    pub fn from_bytes_with_metadata(bytes: &[u8]) -> Result<(Self, String)> {
        if bytes.len() < 8 + 4 + 1 + 8 || &bytes[..8] != MAGIC {
            return Err(BambooError::Format("not a Bamboo model (bad magic)".into()));
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
        if stored != fnv1a(body) {
            return Err(BambooError::Format(
                "checksum mismatch (corrupted model)".into(),
            ));
        }
        let mut r = Reader::new(&body[8..]);
        let version = r.u32()?;
        if !(1..=FORMAT_VERSION).contains(&version) {
            return Err(BambooError::Format(format!(
                "unsupported format version {version} (this build reads {FORMAT_VERSION})"
            )));
        }
        let model = match r.u8()? {
            1 => Self::Forest(codec::decode_forest(&mut r, version)?),
            2 => Self::Boost(codec::decode_booster(&mut r, version)?),
            3 => Self::Isolation(codec::decode_isolation(&mut r, version)?),
            4 => Self::Embedding(codec::decode_embedding(&mut r)?),
            5 => Self::Density(codec::decode_density(&mut r, version)?),
            6 => Self::ProbReg(codec::decode_probreg(&mut r)?),
            7 => Self::TargetEncoder(codec::decode_target_encoder(&mut r)?),
            8 => Self::FrequencyEncoder(codec::decode_frequency_encoder(&mut r)?),
            k => return Err(BambooError::Format(format!("unknown model kind {k}"))),
        };
        let metadata = r.str()?;
        if !r.is_empty() {
            return Err(BambooError::Format("trailing bytes after model".into()));
        }
        Ok((model, metadata))
    }
}
