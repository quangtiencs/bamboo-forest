//! Bamboo Forest core: tree-based learning algorithms with zero third-party dependencies.
//!
//! The crate is organised bottom-up:
//!
//! * [`data`] — borrowed, strided, zero-copy column views and the [`data::Dataset`].
//! * [`binning`] — discretisation of features into small integer bins.
//! * [`encoding`] — standalone categorical encoders.
//! * [`tree`] — histogram-based tree learner, growth policies and tree structures.
//! * [`objective`], [`distribution`], [`metrics`] — losses, distributions and metrics.
//! * [`linalg`] — small dense linear algebra (symmetric eigenproblems).
//! * [`models`] — the user-facing model families built from the pieces above.
//! * [`features`] — feature pipelines fitted and stored with a model (geographic
//!   features).
//! * [`geo`] — geometry (WKT / WKB / GeoJSON, containment and distances) for
//!   geographic features.
//! * [`io`] — the native binary model format.
//! * [`collective`], [`distributed`] — fitting on rows split across workers.
#![forbid(unsafe_code)]

pub mod api;
pub mod binning;
pub mod collective;
pub mod data;
pub mod distributed;
pub mod distribution;
pub mod encoding;
pub mod error;
pub mod features;
pub mod geo;
pub mod importance;
pub mod inspection;
pub mod io;
pub mod json;
pub mod linalg;
pub mod metrics;
pub mod models;
pub mod objective;
pub mod parallel;
pub mod params;
pub mod rng;
pub mod tree;

pub use error::{BambooForestError, Result};
