//! Native binary model format.
//!
//! Layout (all integers / floats little-endian):
//!
//! ```text
//! magic    8 bytes  "BAMBOOML"
//! version  u32      FORMAT_VERSION
//! kind     u8       ModelKind
//! payload  ...      model specific (see the `encode_*` functions)
//! checksum u64      FNV-1a 64 of every preceding byte
//! ```
//!
//! Readers reject unknown versions, truncated input and checksum mismatches, so a
//! corrupted file never yields a silently wrong model.

mod codec;

use crate::error::{BambooError, Result};
use crate::models::boosting::Booster;
use crate::models::density::DensityModel;
use crate::models::embedding::RandomTreesEmbedding;
use crate::models::forest::RandomForest;
use crate::models::isolation::IsolationForest;
use crate::models::probreg::ProbabilisticRegressor;
use codec::{Reader, Writer};

/// Current format version. Bump on any layout change and keep old readers.
pub const FORMAT_VERSION: u32 = 1;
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
    /// Serialise to bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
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
        }
        let sum = fnv1a(&w.buf);
        w.u64(sum);
        w.buf
    }

    /// Deserialise from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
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
        if version != FORMAT_VERSION {
            return Err(BambooError::Format(format!(
                "unsupported format version {version} (this build reads {FORMAT_VERSION})"
            )));
        }
        let model = match r.u8()? {
            1 => Self::Forest(codec::decode_forest(&mut r)?),
            2 => Self::Boost(codec::decode_booster(&mut r)?),
            3 => Self::Isolation(codec::decode_isolation(&mut r)?),
            4 => Self::Embedding(codec::decode_embedding(&mut r)?),
            5 => Self::Density(codec::decode_density(&mut r)?),
            6 => Self::ProbReg(codec::decode_probreg(&mut r)?),
            k => return Err(BambooError::Format(format!("unknown model kind {k}"))),
        };
        if !r.is_empty() {
            return Err(BambooError::Format("trailing bytes after model".into()));
        }
        Ok(model)
    }
}
