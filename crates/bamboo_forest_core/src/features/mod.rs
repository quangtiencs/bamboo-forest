//! Feature pipelines: features derived from the raw input columns inside the core,
//! fitted with the model and stored in its binary file (ADR-19).
//!
//! A pipeline reads the raw [`Dataset`] a binding passes and appends derived
//! columns; every raw column stays a feature. The model is trained on, and
//! predicts from, the extended dataset, so Python and JavaScript compute the same
//! derived values from the same raw data.
//!
//! Two derivations exist:
//!
//! * [`TextFeatures`]: text columns (not features themselves) are tokenised and
//!   every vocabulary token learned at fit time becomes a 0/1 feature;
//! * [`GeoFeatures`]: each point (a latitude and a longitude column) is matched
//!   against reference *layers* of geometries, as `region` (which polygon contains
//!   the point) or `distance` (to the nearest geometry) features.

mod geo;
mod text;

pub use geo::{Calcer, GeoFeatures, GeoLayer, GeoPoint};
pub use text::{TextColumn, TextConfig, TextFeatures};

use crate::data::{CategoricalView, ColumnData, Dataset, FeatureKind, NumericBuffer, NumericView};
use crate::error::{BambooForestError, Result, ensure_data};
use crate::io::Model;
use crate::json::Json;

/// Values of a derived column.
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    /// NaN = missing; category codes for categorical columns.
    F64(Vec<f64>),
    /// Indicators (no missing value).
    U8(Vec<u8>),
}

/// A derived column, owned.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedColumn {
    pub name: String,
    pub values: Values,
    /// `Some(cardinality)` for categorical columns.
    pub cardinality: Option<u32>,
}

impl DerivedColumn {
    /// Number of rows.
    pub fn len(&self) -> usize {
        match &self.values {
            Values::F64(v) => v.len(),
            Values::U8(v) => v.len(),
        }
    }

    /// True without rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value of row `i` as `f64`.
    pub fn get(&self, i: usize) -> f64 {
        match &self.values {
            Values::F64(v) => v[i],
            Values::U8(v) => f64::from(v[i]),
        }
    }
}

/// Feature derivations applied before the model. Derived columns come in the
/// order of the sections: text, then geographic.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FeaturePipeline {
    pub text: Option<TextFeatures>,
    pub geo: Option<GeoFeatures>,
}

pub(super) fn spec_err(msg: impl std::fmt::Display) -> BambooForestError {
    BambooForestError::InvalidParameter(format!("feature pipeline: {msg}"))
}

/// Reject keys outside `allowed` (catches typos in specifications).
pub(super) fn check_keys(v: &Json, allowed: &[&str], what: &str) -> Result<()> {
    match v {
        Json::Object(members) => {
            for (k, _) in members {
                if !allowed.contains(&k.as_str()) {
                    return Err(spec_err(format!(
                        "unknown key '{k}' in {what} (expected one of {allowed:?})"
                    )));
                }
            }
            Ok(())
        }
        _ => Err(spec_err(format!("{what} must be an object"))),
    }
}

pub(super) fn str_field<'a>(v: &'a Json, key: &str, what: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| spec_err(format!("{what} needs a string '{key}'")))
}

pub(super) fn index_field(v: &Json, key: &str, what: &str) -> Result<u32> {
    match v.get(key).and_then(Json::as_f64) {
        Some(x) if x >= 0.0 && x.fract() == 0.0 && x <= u32::MAX as f64 => Ok(x as u32),
        _ => Err(spec_err(format!("{what} needs a column index '{key}'"))),
    }
}

impl FeaturePipeline {
    /// Parse a pipeline from its JSON specification (text vocabularies are then
    /// learned by [`FeaturePipeline::fit`]):
    ///
    /// ```text
    /// {"text": {"columns": [{"name": "title", "column": <text column>}],
    ///           "max_tokens": 1000, "min_count": 2},
    ///  "geo": {"crs": "wgs84" | "planar",
    ///          "points": [{"name": "home", "lat": <column>, "lng": <column>}],
    ///          "layers": [{"name": "district", "calcer": "region", "mode": "first" | "all",
    ///                      "geometries": [<geometry>, ...] | <FeatureCollection>,
    ///                      "ids": [<id>, ...] | {"property": <name>} | null},
    ///                     {"name": "road", "calcer": ["nearest", "distance"],
    ///                      "max_distance": 15000, "geometries": [...]}]}}
    /// ```
    ///
    /// `calcer` is one of `region`, `nearest`, `distance`, or an array of distinct
    /// ones sharing the layer's geometries.
    /// A geometry is a GeoJSON object, or a WKT / EWKT / hex WKB / GeoJSON string.
    /// Point columns are positions among the dataset's feature columns, text
    /// columns positions among its text columns.
    pub fn from_json(text: &str) -> Result<Self> {
        let v = Json::parse(text)?;
        check_keys(&v, &["text", "geo"], "the pipeline")?;
        let section = |key: &str| v.get(key).filter(|s| !s.is_null());
        Ok(Self {
            text: section("text").map(TextFeatures::from_json).transpose()?,
            geo: section("geo").map(GeoFeatures::from_json).transpose()?,
        })
    }

    /// Learn what depends on the training data (text vocabularies).
    pub fn fit(&mut self, data: &Dataset<'_>) -> Result<()> {
        if let Some(t) = &mut self.text {
            t.fit(data)?;
        }
        Ok(())
    }

    /// True once [`FeaturePipeline::fit`] has run (or nothing needs fitting).
    pub fn is_fitted(&self) -> bool {
        self.text
            .as_ref()
            .is_none_or(|t| t.columns.iter().all(|c| c.vocabulary.is_some()))
    }

    /// Names and kinds of the derived columns.
    pub fn output_specs(&self) -> Vec<(String, FeatureKind)> {
        let mut out = Vec::new();
        if let Some(t) = &self.text {
            out.extend(t.output_specs());
        }
        if let Some(g) = &self.geo {
            out.extend(g.output_specs());
        }
        out
    }

    /// True when the pipeline derives nothing.
    pub fn is_empty(&self) -> bool {
        self.text.is_none() && self.geo.is_none()
    }

    /// Number of text columns the pipeline reads.
    pub fn n_text_columns(&self) -> usize {
        self.text.as_ref().map_or(0, |t| t.columns.len())
    }

    /// Derived columns of `data`. Fails on invalid inputs (e.g. a latitude
    /// outside [-90, 90]); missing coordinates give missing derived values.
    pub fn transform(&self, data: &Dataset<'_>, n_jobs: i32) -> Result<Vec<DerivedColumn>> {
        let mut out = Vec::new();
        if let Some(t) = &self.text {
            out.extend(t.transform(data, n_jobs)?);
        }
        if let Some(g) = &self.geo {
            out.extend(g.transform(data, n_jobs)?);
        }
        let mut seen = std::collections::HashSet::new();
        for d in &out {
            ensure_data!(
                !data.names().contains(&d.name),
                "derived feature '{}' has the name of an input column",
                d.name
            );
            ensure_data!(
                seen.insert(d.name.as_str()),
                "two derived features are named '{}'",
                d.name
            );
        }
        Ok(out)
    }
}

/// A model trained behind a feature pipeline (model kind 9 of the binary format).
#[derive(Debug, Clone, PartialEq)]
pub struct Pipelined {
    pub pipeline: FeaturePipeline,
    pub model: Model,
}

impl Pipelined {
    /// Pair a pipeline with the model trained on its output; checks that the
    /// model's last features are the derived ones.
    pub fn new(pipeline: FeaturePipeline, model: Model) -> Result<Self> {
        let derived = pipeline.output_specs();
        let specs = model.specs();
        let ok = specs.len() >= derived.len()
            && specs[specs.len() - derived.len()..]
                .iter()
                .zip(&derived)
                .all(|(s, (name, kind))| s.name == *name && s.kind == *kind);
        if !ok {
            return Err(BambooForestError::Format(
                "the model's features do not match its feature pipeline".into(),
            ));
        }
        Ok(Self { pipeline, model })
    }

    /// Number of raw input columns.
    pub fn n_raw_features(&self) -> usize {
        self.model.specs().len() - self.pipeline.output_specs().len()
    }

    /// Run `f` on the inner model and `data` extended with the derived columns.
    pub fn with_data<T>(
        &self,
        data: &Dataset<'_>,
        n_jobs: i32,
        f: impl FnOnce(&Model, &Dataset<'_>) -> Result<T>,
    ) -> Result<T> {
        ensure_data!(
            data.n_features() == self.n_raw_features(),
            "expected {} input columns, got {}",
            self.n_raw_features(),
            data.n_features()
        );
        ensure_data!(
            data.texts().len() == self.pipeline.n_text_columns(),
            "expected {} text columns, got {}",
            self.pipeline.n_text_columns(),
            data.texts().len()
        );
        let derived = self.pipeline.transform(data, n_jobs)?;
        f(&self.model, &extend(data, &derived)?)
    }
}

/// `data` followed by the `derived` columns.
pub fn extend<'a>(data: &Dataset<'a>, derived: &'a [DerivedColumn]) -> Result<Dataset<'a>> {
    let mut ds = data.clone();
    for d in derived {
        let (buf, n) = match &d.values {
            Values::F64(v) => (NumericBuffer::F64(v), v.len()),
            Values::U8(v) => (NumericBuffer::U8(v), v.len()),
        };
        let col = match d.cardinality {
            Some(card) => ColumnData::Categorical(CategoricalView::new(buf, 0, 1, n, card)?),
            None => ColumnData::Numerical(NumericView::new(buf, 0, 1, n)?),
        };
        ds.push(d.name.clone(), col)?;
    }
    Ok(ds)
}
