//! Geographic features: points (latitude / longitude raw columns) matched
//! against layers of reference geometries.

use super::{DerivedColumn, Values, check_keys, index_field, spec_err, str_field};
use crate::data::{ColumnData, Dataset, FeatureKind};
use crate::error::{Result, ensure_data, ensure_param};
use crate::geo::{Crs, DistanceIndex, Geometry, RegionIndex};
use crate::json::Json;
use crate::parallel;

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
    /// Categorical: the region of the nearest geometry (the first one on ties,
    /// the first containing polygon inside polygons); missing beyond the layer's
    /// `max_distance`.
    Nearest,
}

impl Calcer {
    /// Calcers matching points against the nearest geometry (any geometry type).
    fn uses_distance(self) -> bool {
        matches!(self, Self::Distance | Self::Nearest)
    }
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
    /// [`Calcer::Nearest`]: farthest distance that still names a region (metres,
    /// or coordinate units for planar coordinates); infinity otherwise.
    pub max_distance: f64,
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
            && self.max_distance.to_bits() == o.max_distance.to_bits()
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
        max_distance: f64,
    ) -> Result<Self> {
        ensure_data!(
            max_distance >= 0.0 && (calcer == Calcer::Nearest || max_distance.is_infinite()),
            "layer '{name}': 'max_distance' must be non-negative, and only applies to \
             the 'nearest' calcer"
        );
        ensure_data!(
            category_of.len() == geometries.len()
                && category_of.iter().all(|&c| (c as usize) < categories.len()),
            "layer '{name}': inconsistent regions"
        );
        for (i, g) in geometries.iter().enumerate() {
            for &c in g.coords() {
                crs.check(c, &format!("layer '{name}', geometry {i}"))?;
            }
            if !calcer.uses_distance() {
                ensure_data!(
                    g.points.is_empty() && g.lines.is_empty(),
                    "layer '{name}', geometry {i}: region layers need polygons \
                     (use the 'nearest' or 'distance' calcer for points and lines)"
                );
            }
        }
        let index = match calcer {
            Calcer::Distance | Calcer::Nearest => {
                LayerIndex::Distance(DistanceIndex::new(crs, &geometries))
            }
            Calcer::RegionFirst | Calcer::RegionAll => {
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
            max_distance,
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
            LayerIndex::Distance(idx) if self.calcer == Calcer::Nearest => {
                out[0] = match idx.nearest(p) {
                    Some((g, d)) if d <= self.max_distance => self.category_of[g as usize] as f64,
                    _ => f64::NAN,
                }
            }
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
        &[
            "name",
            "calcer",
            "mode",
            "geometries",
            "ids",
            "max_distance",
        ],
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
        c @ ("distance" | "nearest") => {
            ensure_param!(
                mode.is_none(),
                "{what}: 'mode' only applies to region layers"
            );
            if c == "distance" {
                Calcer::Distance
            } else {
                Calcer::Nearest
            }
        }
        c => {
            return Err(spec_err(format!(
                "{what}: unknown calcer '{c}' (expected 'region', 'nearest' or 'distance')"
            )));
        }
    };
    let max_distance = match v.get("max_distance") {
        None | Some(Json::Null) => f64::INFINITY,
        Some(m) => {
            ensure_param!(
                calcer == Calcer::Nearest,
                "{what}: 'max_distance' only applies to the 'nearest' calcer"
            );
            m.as_f64()
                .filter(|m| *m >= 0.0)
                .ok_or_else(|| spec_err(format!("{what}: 'max_distance' must be >= 0")))?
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
    GeoLayer::new(
        name,
        calcer,
        crs,
        geometries,
        categories,
        category_of,
        max_distance,
    )
}

impl GeoFeatures {
    pub(super) fn from_json(v: &Json) -> Result<Self> {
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
                    Calcer::RegionFirst | Calcer::Nearest => out.push((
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

    pub(super) fn transform(&self, data: &Dataset<'_>, n_jobs: i32) -> Result<Vec<DerivedColumn>> {
        self.check_columns(data)?;
        let n = data.n_rows();
        let specs = self.output_specs();
        let mut values: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; specs.len()];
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
                        values[col + j][row] = v;
                    }
                    row += 1;
                }
            }
            col += width;
        }
        Ok(specs
            .into_iter()
            .zip(values)
            .map(|((name, kind), v)| DerivedColumn {
                name,
                values: Values::F64(v),
                cardinality: match kind {
                    FeatureKind::Categorical { cardinality } => Some(cardinality),
                    FeatureKind::Numerical => None,
                },
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::NumericView;
    use crate::features::{FeaturePipeline, extend};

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
        let col = |j: usize| -> Vec<f64> { (0..d[j].len()).map(|i| d[j].get(i)).collect() };
        let zone: Vec<String> = col(0).iter().map(|v| format!("{v}")).collect();
        assert_eq!(zone, ["0", "0", "1", "NaN", "NaN"]);
        assert_eq!(&col(1)[..4], &[1.0, 1.0, 0.0, 0.0]);
        assert_eq!(&col(2)[..4], &[0.0, 1.0, 1.0, 0.0]);
        assert!(col(1)[4].is_nan());
        // Cross-track distance to the meridian lng = 5, then distance to its end.
        let lat0 = 0.5f64.to_radians();
        let cross = (lat0.cos() * 4.5f64.to_radians().sin()).asin() * crate::geo::EARTH_RADIUS_M;
        assert!((col(3)[0] - cross).abs() < 1e-6);
        let end = crate::geo::haversine_m([50.0, 5.0], [5.0, 5.0]);
        assert!((col(3)[3] - end).abs() < 1e-6);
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
                .map(|c| (0..c.len()).map(|i| c.get(i).to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(1), bits(4));
    }

    #[test]
    fn rejects_bad_specs_and_coordinates() {
        let bad = [
            r#"{"geo": {"points": [], "layers": []}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "nearby", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "max_distance": 5, "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "nearest", "max_distance": -1, "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "region", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "mode": "all", "geometries": ["POINT (0 0)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "geometries": ["POINT (0 95)"]}]}}"#,
            r#"{"geo": {"points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
                {"name": "x", "calcer": "distance", "geometry": ["POINT (0 0)"]}]}}"#,
            r#"{"pictures": {}}"#,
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

    #[test]
    fn nearest_geometry_names_its_region() {
        let spec = r#"{"geo": {"crs": "planar", "points": [{"name": "p", "lat": 0, "lng": 1}], "layers": [
            {"name": "road", "calcer": "nearest", "max_distance": 10,
             "ids": ["ql1", "hw", "ql1", "park"], "geometries": [
                "LINESTRING (0 0, 10 0)",
                "LINESTRING (0 5, 10 5)",
                "LINESTRING (20 0, 30 0)",
                "POLYGON ((40 -5, 50 -5, 50 5, 40 5, 40 -5))"]},
            {"name": "any", "calcer": "nearest", "geometries": ["POINT (0 0)"]}]}}"#;
        let p = FeaturePipeline::from_json(spec).unwrap();
        let specs = p.geo.as_ref().unwrap().output_specs();
        assert_eq!(
            specs[0],
            (
                "p:road".to_string(),
                FeatureKind::Categorical { cardinality: 3 }
            )
        );
        // y (lat), x (lng): near ql1, near hw, halfway (tie: first geometry),
        // near the second ql1 line, inside the park polygon (near its edge to
        // hw's end too), beyond max_distance, missing.
        let lat = [1.0, 4.0, 2.5, -2.0, 4.9, 100.0, f64::NAN];
        let lng = [5.0, 5.0, 5.0, 25.0, 41.0, 5.0, 0.0];
        let d = p.transform(&dataset(&lat, &lng), 1).unwrap();
        let road: Vec<String> = (0..7).map(|i| format!("{}", d[0].get(i))).collect();
        assert_eq!(road, ["0", "1", "0", "0", "2", "NaN", "NaN"]);
        // Without max_distance every point is named.
        assert_eq!(d[1].get(5), 0.0);
        assert!(d[1].get(6).is_nan());
    }
}
