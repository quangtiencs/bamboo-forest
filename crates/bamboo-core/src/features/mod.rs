//! Feature pipelines: features derived from the raw input columns inside the core,
//! fitted with the model and stored in its binary file (ADR-19).
//!
//! A pipeline reads the raw [`Dataset`] a binding passes and appends derived
//! columns; every raw column stays a feature. The model is trained on, and
//! predicts from, the extended dataset, so Python and JavaScript compute the same
//! derived values from the same raw data.
//!
//! The only derivation so far is geographic ([`GeoFeatures`]): each point (a
//! latitude and a longitude column) is matched against reference *layers* of
//! geometries, as `region` (which polygon contains the point) or `distance` (to
//! the nearest geometry) features.

use crate::data::{CategoricalView, ColumnData, Dataset, FeatureKind, NumericBuffer, NumericView};
use crate::error::{BambooError, Result, ensure_data, ensure_param};
use crate::geo::{Crs, DistanceIndex, Geometry, RegionIndex};
use crate::io::Model;
use crate::json::Json;
use crate::parallel;

/// A derived column, owned.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedColumn {
    pub name: String,
    /// Values (NaN = missing); category codes for categorical columns.
    pub values: Vec<f64>,
    /// `Some(cardinality)` for categorical columns.
    pub cardinality: Option<u32>,
}

/// Feature derivations applied before the model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FeaturePipeline {
    pub geo: Option<GeoFeatures>,
}

/// How a point is matched against a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Calcer {
    /// Categorical: the region of the first polygon (in layer order) containing
    /// the point; missing outside every polygon.
    RegionFirst,
    /// One 0/1 feature per region: "the point lies in this region".
    RegionAll,
    /// Distance to the nearest geometry of the layer (zero inside polygons).
    Distance,
}

/// A point feature: a latitude and a longitude raw column.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoPoint {
    pub name: String,
    /// Raw column holding the latitude (`y` for planar coordinates).
    pub lat: u32,
    /// Raw column holding the longitude (`x` for planar coordinates).
    pub lng: u32,
}

/// Reference geometries and how points are matched against them.
#[derive(Debug, Clone)]
pub struct GeoLayer {
    pub name: String,
    pub calcer: Calcer,
    pub geometries: Vec<Geometry>,
    /// Region labels (the `ids`, or the geometry positions without ids).
    pub categories: Vec<String>,
    /// Region of every geometry (index into `categories`).
    pub category_of: Vec<u32>,
    index: LayerIndex,
}

#[derive(Debug, Clone)]
enum LayerIndex {
    Region(RegionIndex),
    Distance(DistanceIndex),
}

impl PartialEq for GeoLayer {
    fn eq(&self, o: &Self) -> bool {
        // The index is derived from the other fields.
        self.name == o.name
            && self.calcer == o.calcer
            && self.geometries == o.geometries
            && self.categories == o.categories
            && self.category_of == o.category_of
    }
}

impl GeoLayer {
    /// Build a layer and its index; checks the geometries.
    pub fn new(
        name: String,
        calcer: Calcer,
        crs: Crs,
        geometries: Vec<Geometry>,
        categories: Vec<String>,
        category_of: Vec<u32>,
    ) -> Result<Self> {
        ensure_data!(
            category_of.len() == geometries.len()
                && category_of.iter().all(|&c| (c as usize) < categories.len()),
            "layer '{name}': inconsistent regions"
        );
        for (i, g) in geometries.iter().enumerate() {
            for &c in g.coords() {
                crs.check(c, &format!("layer '{name}', geometry {i}"))?;
            }
            if calcer != Calcer::Distance {
                ensure_data!(
                    g.points.is_empty() && g.lines.is_empty(),
                    "layer '{name}', geometry {i}: region layers need polygons \
                     (use the 'distance' calcer for points and lines)"
                );
            }
        }
        let index = match calcer {
            Calcer::Distance => LayerIndex::Distance(DistanceIndex::new(crs, &geometries)),
            _ => {
                LayerIndex::Region(RegionIndex::new(geometries.iter().enumerate().flat_map(
                    |(i, g)| g.polygons.iter().map(move |p| (i as u32, p.as_slice())),
                )))
            }
        };
        Ok(Self {
            name,
            calcer,
            geometries,
            categories,
            category_of,
            index,
        })
    }

    /// Number of derived columns per point.
    fn width(&self) -> usize {
        match self.calcer {
            Calcer::RegionAll => self.categories.len(),
            _ => 1,
        }
    }

    /// Write the derived values of point `p` (`width()` slots).
    fn compute(&self, p: [f64; 2], out: &mut [f64]) {
        match &self.index {
            LayerIndex::Distance(idx) => out[0] = idx.distance(p),
            LayerIndex::Region(idx) => match self.calcer {
                Calcer::RegionAll => {
                    out.fill(0.0);
                    idx.for_each_containing(p, |g| {
                        out[self.category_of[g as usize] as usize] = 1.0
                    });
                }
                _ => {
                    let mut first: Option<u32> = None;
                    idx.for_each_containing(p, |g| first = Some(first.map_or(g, |f| f.min(g))));
                    out[0] = first.map_or(f64::NAN, |g| self.category_of[g as usize] as f64);
                }
            },
        }
    }
}

/// Geographic features: points × layers.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoFeatures {
    pub crs: Crs,
    pub points: Vec<GeoPoint>,
    pub layers: Vec<GeoLayer>,
}

fn spec_err(msg: impl std::fmt::Display) -> BambooError {
    BambooError::InvalidParameter(format!("feature pipeline: {msg}"))
}

/// Reject keys outside `allowed` (catches typos in specifications).
fn check_keys(v: &Json, allowed: &[&str], what: &str) -> Result<()> {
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

fn str_field<'a>(v: &'a Json, key: &str, what: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| spec_err(format!("{what} needs a string '{key}'")))
}

fn index_field(v: &Json, key: &str, what: &str) -> Result<u32> {
    match v.get(key).and_then(Json::as_f64) {
        Some(x) if x >= 0.0 && x.fract() == 0.0 && x <= u32::MAX as f64 => Ok(x as u32),
        _ => Err(spec_err(format!("{what} needs a column index '{key}'"))),
    }
}

/// Text of an id: strings as is, integral numbers without a fraction.
fn id_text(v: &Json) -> Result<String> {
    match v {
        Json::Str(s) => Ok(s.clone()),
        Json::Number(x) if x.fract() == 0.0 && x.abs() < 1e15 => Ok(format!("{}", *x as i64)),
        Json::Number(x) => Ok(format!("{x:?}")),
        _ => Err(spec_err("ids must be strings or numbers")),
    }
}

fn parse_layer(v: &Json, crs: Crs) -> Result<GeoLayer> {
    check_keys(
        v,
        &["name", "calcer", "mode", "geometries", "ids"],
        "a layer",
    )?;
    let name = str_field(v, "name", "a layer")?.to_string();
    let what = format!("layer '{name}'");
    let mode = v.get("mode").filter(|m| !m.is_null());
    let calcer = match str_field(v, "calcer", &what)? {
        "region" => match mode.map(|m| m.as_str()) {
            None | Some(Some("first")) => Calcer::RegionFirst,
            Some(Some("all")) => Calcer::RegionAll,
            _ => return Err(spec_err(format!("{what}: mode must be 'first' or 'all'"))),
        },
        "distance" => {
            ensure_param!(
                mode.is_none(),
                "{what}: 'mode' only applies to region layers"
            );
            Calcer::Distance
        }
        c => {
            return Err(spec_err(format!(
                "{what}: unknown calcer '{c}' (expected 'region' or 'distance')"
            )));
        }
    };
    let raw = v
        .get("geometries")
        .ok_or_else(|| spec_err(format!("{what} needs 'geometries'")))?;
    // A FeatureCollection, or an array of geometries.
    let items: &[Json] = if raw.get("type").and_then(Json::as_str) == Some("FeatureCollection") {
        raw.get("features")
            .and_then(Json::as_array)
            .ok_or_else(|| spec_err(format!("{what}: FeatureCollection without 'features'")))?
    } else {
        raw.as_array()
            .ok_or_else(|| spec_err(format!("{what}: 'geometries' must be an array")))?
    };
    let geometries = items
        .iter()
        .enumerate()
        .map(|(i, g)| {
            Geometry::from_json(g).map_err(|e| e.context(&format!("{what}, geometry {i}")))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure_param!(!geometries.is_empty(), "{what} has no geometry");
    let ids: Option<Vec<String>> = match v.get("ids") {
        None | Some(Json::Null) => None,
        Some(Json::Array(a)) => {
            ensure_param!(
                a.len() == items.len(),
                "{what}: {} ids for {} geometries",
                a.len(),
                items.len()
            );
            Some(a.iter().map(id_text).collect::<Result<_>>()?)
        }
        Some(spec @ Json::Object(_)) => {
            check_keys(spec, &["property"], "'ids'")?;
            let prop = str_field(spec, "property", "'ids'")?;
            let ids = items
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let v = f
                        .get("properties")
                        .and_then(|p| p.get(prop))
                        .or_else(|| f.get(prop))
                        .filter(|v| !v.is_null())
                        .ok_or_else(|| spec_err(format!("{what}: feature {i} has no '{prop}'")))?;
                    id_text(v)
                })
                .collect::<Result<_>>()?;
            Some(ids)
        }
        Some(_) => {
            return Err(spec_err(format!(
                "{what}: 'ids' must be an array or {{\"property\": name}}"
            )));
        }
    };
    let (categories, category_of) = match ids {
        // Regions in order of first appearance.
        Some(ids) => {
            let mut categories: Vec<String> = Vec::new();
            let mut lookup = std::collections::HashMap::new();
            let of = ids
                .into_iter()
                .map(|id| {
                    *lookup.entry(id.clone()).or_insert_with(|| {
                        categories.push(id);
                        categories.len() as u32 - 1
                    })
                })
                .collect();
            (categories, of)
        }
        None => (
            (0..geometries.len()).map(|i| i.to_string()).collect(),
            (0..geometries.len() as u32).collect(),
        ),
    };
    GeoLayer::new(name, calcer, crs, geometries, categories, category_of)
}

impl GeoFeatures {
    fn from_json(v: &Json) -> Result<Self> {
        check_keys(v, &["crs", "points", "layers"], "'geo'")?;
        let crs = match v.get("crs") {
            None | Some(Json::Null) => Crs::Wgs84,
            Some(Json::Str(s)) => Crs::parse(s)?,
            Some(_) => return Err(spec_err("'crs' must be a string")),
        };
        let points = v
            .get("points")
            .and_then(Json::as_array)
            .ok_or_else(|| spec_err("'geo' needs a 'points' array"))?
            .iter()
            .map(|p| {
                check_keys(p, &["name", "lat", "lng"], "a point")?;
                let name = str_field(p, "name", "a point")?.to_string();
                let what = format!("point '{name}'");
                Ok(GeoPoint {
                    lat: index_field(p, "lat", &what)?,
                    lng: index_field(p, "lng", &what)?,
                    name,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let layers = v
            .get("layers")
            .and_then(Json::as_array)
            .ok_or_else(|| spec_err("'geo' needs a 'layers' array"))?
            .iter()
            .map(|l| parse_layer(l, crs))
            .collect::<Result<Vec<_>>>()?;
        ensure_param!(!points.is_empty(), "feature pipeline: 'geo' has no point");
        ensure_param!(!layers.is_empty(), "feature pipeline: 'geo' has no layer");
        for (i, a) in points.iter().enumerate() {
            ensure_param!(
                points[..i].iter().all(|b| b.name != a.name),
                "feature pipeline: duplicate point name '{}'",
                a.name
            );
        }
        for (i, a) in layers.iter().enumerate() {
            ensure_param!(
                layers[..i].iter().all(|b| b.name != a.name),
                "feature pipeline: duplicate layer name '{}'",
                a.name
            );
        }
        Ok(Self {
            crs,
            points,
            layers,
        })
    }

    /// Names and kinds of the derived columns, in output order (points outer,
    /// layers inner).
    pub fn output_specs(&self) -> Vec<(String, FeatureKind)> {
        let mut out = Vec::new();
        for p in &self.points {
            for l in &self.layers {
                let base = format!("{}:{}", p.name, l.name);
                match l.calcer {
                    Calcer::RegionFirst => out.push((
                        base,
                        FeatureKind::Categorical {
                            cardinality: l.categories.len() as u32,
                        },
                    )),
                    Calcer::RegionAll => out.extend(
                        l.categories
                            .iter()
                            .map(|c| (format!("{base}={c}"), FeatureKind::Numerical)),
                    ),
                    Calcer::Distance => out.push((base, FeatureKind::Numerical)),
                }
            }
        }
        out
    }

    fn check_columns(&self, data: &Dataset<'_>) -> Result<()> {
        for p in &self.points {
            for (role, j) in [("latitude", p.lat), ("longitude", p.lng)] {
                let j = j as usize;
                ensure_data!(
                    j < data.n_features(),
                    "point '{}': {role} column {j} does not exist ({} columns)",
                    p.name,
                    data.n_features()
                );
                ensure_data!(
                    matches!(data.column(j), ColumnData::Numerical(_)),
                    "point '{}': {role} column '{}' must be numerical",
                    p.name,
                    data.names()[j]
                );
            }
        }
        Ok(())
    }

    fn transform(&self, data: &Dataset<'_>, n_jobs: i32) -> Result<Vec<DerivedColumn>> {
        self.check_columns(data)?;
        let n = data.n_rows();
        let specs = self.output_specs();
        let mut out: Vec<DerivedColumn> = specs
            .into_iter()
            .map(|(name, kind)| DerivedColumn {
                name,
                values: vec![f64::NAN; n],
                cardinality: match kind {
                    FeatureKind::Categorical { cardinality } => Some(cardinality),
                    FeatureKind::Numerical => None,
                },
            })
            .collect();
        let width: usize = self.layers.iter().map(GeoLayer::width).sum();
        let threads = parallel::resolve_threads(n_jobs);
        const CHUNK: usize = 1024;
        let mut col = 0;
        for p in &self.points {
            let (lat, lng) = (data.column(p.lat as usize), data.column(p.lng as usize));
            let lat_name = &data.names()[p.lat as usize];
            // Row-major `rows x width` values of this point, computed by chunks.
            let chunks = parallel::map_indexed(n.div_ceil(CHUNK), threads, |c| {
                let rows = c * CHUNK..((c + 1) * CHUNK).min(n);
                let mut vals = vec![f64::NAN; rows.len() * width];
                for (k, i) in rows.enumerate() {
                    let q = [lng.value(i), lat.value(i)];
                    if q[0].is_nan() || q[1].is_nan() {
                        continue;
                    }
                    self.crs.check(
                        q,
                        &format!("point '{}' (column '{lat_name}'), row {i}", p.name),
                    )?;
                    let mut off = k * width;
                    for l in &self.layers {
                        l.compute(q, &mut vals[off..off + l.width()]);
                        off += l.width();
                    }
                }
                Ok(vals)
            });
            let mut row = 0;
            for chunk in chunks {
                let vals: Vec<f64> = chunk?;
                for r in vals.chunks(width) {
                    for (j, &v) in r.iter().enumerate() {
                        out[col + j].values[row] = v;
                    }
                    row += 1;
                }
            }
            col += width;
        }
        Ok(out)
    }
}

impl FeaturePipeline {
    /// Parse and prepare a pipeline from its JSON specification:
    ///
    /// ```text
    /// {"geo": {"crs": "wgs84" | "planar",
    ///          "points": [{"name": "home", "lat": <column>, "lng": <column>}],
    ///          "layers": [{"name": "district", "calcer": "region", "mode": "first" | "all",
    ///                      "geometries": [<geometry>, ...] | <FeatureCollection>,
    ///                      "ids": [<id>, ...] | {"property": <name>} | null},
    ///                     {"name": "road", "calcer": "distance", "geometries": [...]}]}}
    /// ```
    ///
    /// A geometry is a GeoJSON object, or a WKT / EWKT / hex WKB / GeoJSON string.
    /// Columns are positions in the raw dataset.
    pub fn from_json(text: &str) -> Result<Self> {
        let v = Json::parse(text)?;
        check_keys(&v, &["geo"], "the pipeline")?;
        let geo = match v.get("geo") {
            None | Some(Json::Null) => None,
            Some(g) => Some(GeoFeatures::from_json(g)?),
        };
        Ok(Self { geo })
    }

    /// Names and kinds of the derived columns.
    pub fn output_specs(&self) -> Vec<(String, FeatureKind)> {
        self.geo
            .as_ref()
            .map(GeoFeatures::output_specs)
            .unwrap_or_default()
    }

    /// True when the pipeline derives nothing.
    pub fn is_empty(&self) -> bool {
        self.geo.is_none()
    }

    /// Derived columns of `data`. Fails on invalid inputs (e.g. a latitude
    /// outside [-90, 90]); missing coordinates give missing derived values.
    pub fn transform(&self, data: &Dataset<'_>, n_jobs: i32) -> Result<Vec<DerivedColumn>> {
        let out = match &self.geo {
            Some(g) => g.transform(data, n_jobs)?,
            None => Vec::new(),
        };
        for d in &out {
            ensure_data!(
                !data.names().contains(&d.name),
                "derived feature '{}' has the name of an input column",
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
            return Err(BambooError::Format(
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
        let derived = self.pipeline.transform(data, n_jobs)?;
        f(&self.model, &extend(data, &derived)?)
    }
}

/// `data` followed by the `derived` columns.
pub fn extend<'a>(data: &Dataset<'a>, derived: &'a [DerivedColumn]) -> Result<Dataset<'a>> {
    let mut ds = data.clone();
    for d in derived {
        let buf = NumericBuffer::F64(&d.values);
        let n = d.values.len();
        let col = match d.cardinality {
            Some(card) => ColumnData::Categorical(CategoricalView::new(buf, 0, 1, n, card)?),
            None => ColumnData::Numerical(NumericView::new(buf, 0, 1, n)?),
        };
        ds.push(d.name.clone(), col)?;
    }
    Ok(ds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset<'a>(lat: &'a [f64], lng: &'a [f64]) -> Dataset<'a> {
        let mut ds = Dataset::new();
        ds.push("lat", ColumnData::Numerical(NumericView::from_f64(lat)))
            .unwrap();
        ds.push("lng", ColumnData::Numerical(NumericView::from_f64(lng)))
            .unwrap();
        ds
    }

    const SPEC: &str = r#"{"geo": {"points": [{"name": "loc", "lat": 0, "lng": 1}], "layers": [
        {"name": "zone", "calcer": "region", "ids": ["a", "b", "a"], "geometries": [
            "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
            {"type": "Polygon", "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]},
            "MULTIPOLYGON (((10 10, 11 10, 11 11, 10 10)))"]},
        {"name": "zones", "calcer": "region", "mode": "all", "ids": ["a", "b", "a"], "geometries": [
            "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
            "POLYGON ((1 1, 3 1, 3 3, 1 3, 1 1))",
            "POLYGON ((10 10, 11 10, 11 11, 10 10))"]},
        {"name": "road", "calcer": "distance", "geometries": ["LINESTRING (5 0, 5 5)"]}]}}"#;

    #[test]
    fn geo_features_by_point() {
        let p = FeaturePipeline::from_json(SPEC).unwrap();
        let names: Vec<String> = p
            .geo
            .as_ref()
            .unwrap()
            .output_specs()
            .into_iter()
            .map(|s| s.0)
            .collect();
        assert_eq!(
            names,
            ["loc:zone", "loc:zones=a", "loc:zones=b", "loc:road"]
        );
        // Rows: in a only, in a and b (first = a), in b only, outside, missing.
        let lat = [0.5, 1.5, 2.5, 5.0, f64::NAN];
        let lng = [0.5, 1.5, 2.5, 50.0, 1.0];
        let ds = dataset(&lat, &lng);
        let d = p.transform(&ds, 1).unwrap();
        assert_eq!(d[0].cardinality, Some(2));
        let zone: Vec<String> = d[0].values.iter().map(|v| format!("{v}")).collect();
        assert_eq!(zone, ["0", "0", "1", "NaN", "NaN"]);
        assert_eq!(&d[1].values[..4], &[1.0, 1.0, 0.0, 0.0]);
        assert_eq!(&d[2].values[..4], &[0.0, 1.0, 1.0, 0.0]);
        assert!(d[1].values[4].is_nan());
        // Cross-track distance to the meridian lng = 5, then distance to its end.
        let lat0 = 0.5f64.to_radians();
        let cross = (lat0.cos() * 4.5f64.to_radians().sin()).asin() * crate::geo::EARTH_RADIUS_M;
        assert!((d[3].values[0] - cross).abs() < 1e-6);
        let end = crate::geo::haversine_m([50.0, 5.0], [5.0, 5.0]);
        assert!((d[3].values[3] - end).abs() < 1e-6);
        let ext = extend(&ds, &d).unwrap();
        assert_eq!(ext.n_features(), 6);
        assert!(matches!(ext.column(2), ColumnData::Categorical(_)));
    }

    #[test]
    fn parallel_transform_is_deterministic() {
        let mut rng = crate::rng::Rng::new(5);
        let lat: Vec<f64> = (0..5000).map(|_| 4.0 * rng.next_f64() - 0.5).collect();
        let lng: Vec<f64> = (0..5000).map(|_| 4.0 * rng.next_f64() - 0.5).collect();
        let p = FeaturePipeline::from_json(SPEC).unwrap();
        let ds = dataset(&lat, &lng);
        let bits = |n_jobs| -> Vec<Vec<u64>> {
            let d = p.transform(&ds, n_jobs).unwrap();
            d.iter()
                .map(|c| c.values.iter().map(|v| v.to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(1), bits(4));
    }

    #[test]
    fn rejects_bad_specs_and_coordinates() {
        let bad = [
            r#"{"geo": {"points": [], "layers": []}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "nearest", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "region", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "mode": "all", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "geometries": ["POINT (0 95)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "geometry": ["POINT (0 0)"]}]}}"#,
            r#"{"text": {}}"#,
        ];
        for b in bad {
            assert!(FeaturePipeline::from_json(b).is_err(), "{b}");
        }
        let p = FeaturePipeline::from_json(SPEC).unwrap();
        let (lat, lng) = ([106.7], [10.8]); // swapped
        let e = p.transform(&dataset(&lat, &lng), 1).unwrap_err();
        assert!(e.to_string().contains("swapped"), "{e}");
    }

    #[test]
    fn feature_collections_with_id_properties() {
        let spec = r#"{"geo": {"crs": "planar", "points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
            {"name": "z", "calcer": "region", "ids": {"property": "code"}, "geometries":
             {"type": "FeatureCollection", "features": [
               {"type": "Feature", "properties": {"code": 7}, "geometry":
                 {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}]}}]}}"#;
        let p = FeaturePipeline::from_json(spec).unwrap();
        let geo = p.geo.as_ref().unwrap();
        assert_eq!(geo.layers[0].categories, ["7"]);
        assert_eq!(geo.crs, Crs::Planar);
    }
}
