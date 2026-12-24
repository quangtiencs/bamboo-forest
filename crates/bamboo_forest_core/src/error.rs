//! Error type shared by the whole crate.

use std::fmt;

/// Errors raised by Bamboo Forest.
#[derive(Debug, Clone, PartialEq)]
pub enum BambooForestError {
    /// Input data is malformed (shape mismatch, wrong type, NaN label, ...).
    InvalidData(String),
    /// A hyper-parameter is out of range or inconsistent.
    InvalidParameter(String),
    /// A model was used before fitting or with incompatible data.
    NotFitted(String),
    /// A serialized model cannot be read.
    Format(String),
    /// The feature is designed but not implemented yet.
    Unsupported(String),
    /// Workers of a distributed fit could not exchange data (see `collective`).
    Communication(String),
}

impl fmt::Display for BambooForestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(m) => write!(f, "invalid data: {m}"),
            Self::InvalidParameter(m) => write!(f, "invalid parameter: {m}"),
            Self::NotFitted(m) => write!(f, "not fitted: {m}"),
            Self::Format(m) => write!(f, "model format error: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::Communication(m) => write!(f, "communication error: {m}"),
        }
    }
}

impl std::error::Error for BambooForestError {}

impl BambooForestError {
    /// The same error with `context: ` prepended to its message.
    pub fn context(self, context: &str) -> Self {
        match self {
            Self::InvalidData(m) => Self::InvalidData(format!("{context}: {m}")),
            Self::InvalidParameter(m) => Self::InvalidParameter(format!("{context}: {m}")),
            Self::NotFitted(m) => Self::NotFitted(format!("{context}: {m}")),
            Self::Format(m) => Self::Format(format!("{context}: {m}")),
            Self::Unsupported(m) => Self::Unsupported(format!("{context}: {m}")),
            Self::Communication(m) => Self::Communication(format!("{context}: {m}")),
        }
    }
}

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, BambooForestError>;

/// Return `Err(InvalidParameter)` unless `cond` holds.
///
/// The condition is bound to a `bool` first so that NaN parameters fail the check
/// without negated float comparisons.
macro_rules! ensure_param {
    ($cond:expr, $($arg:tt)*) => {{
        let ok: bool = $cond;
        if !ok {
            return Err($crate::error::BambooForestError::InvalidParameter(format!($($arg)*)));
        }
    }};
}

/// Return `Err(InvalidData)` unless `cond` holds.
macro_rules! ensure_data {
    ($cond:expr, $($arg:tt)*) => {{
        let ok: bool = $cond;
        if !ok {
            return Err($crate::error::BambooForestError::InvalidData(format!($($arg)*)));
        }
    }};
}

pub(crate) use ensure_data;
pub(crate) use ensure_param;
