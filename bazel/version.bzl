"""Package metadata of every crate built by Bazel, as Cargo sets it.

scripts/check_version.py (`make versions`) checks both against [workspace.package]
of Cargo.toml.
"""

# `version`: `env!("CARGO_PKG_VERSION")` (core_version(), ONNX producer version).
VERSION = "0.7.0"

# `rust-version` of bamboo_forest_core (the only crate that inherits it): the MSRV
# clippy checks against (e.g. no `is_multiple_of`).
RUST_VERSION = "1.85"

RUSTC_ENV = {"CARGO_PKG_RUST_VERSION": RUST_VERSION}
