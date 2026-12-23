//! GeoJSON geometries (RFC 7946): geometry objects, `Feature`s and
//! `GeometryCollection`s. Positions may carry an altitude (dropped).

use super::{Coord, Geometry};
use crate::error::{BambooForestError, Result};
use crate::json::Json;

fn err(msg: impl std::fmt::Display) -> BambooForestError {
    BambooForestError::InvalidData(format!("invalid GeoJSON: {msg}"))
}

/// Nesting limit for geometry collections.
const MAX_DEPTH: usize = 64;

fn position(v: &Json) -> Result<Coord> {
    let a = v
        .as_array()
        .ok_or_else(|| err("a position must be an array"))?;
    if a.len() < 2 {
        return Err(err("a position needs two numbers"));
    }
    let n = |j: &Json| j.as_f64().ok_or_else(|| err("coordinates must be numbers"));
    Ok([n(&a[0])?, n(&a[1])?])
}

fn positions(v: &Json) -> Result<Vec<Coord>> {
    v.as_array()
        .ok_or_else(|| err("expected an array of positions"))?
        .iter()
        .map(position)
        .collect()
}

fn rings(v: &Json) -> Result<Vec<Vec<Coord>>> {
    v.as_array()
        .ok_or_else(|| err("expected an array of rings"))?
        .iter()
        .map(positions)
        .collect()
}

fn array<'a>(v: &'a Json, what: &str) -> Result<&'a [Json]> {
    v.as_array()
        .ok_or_else(|| err(format!("'{what}' must be an array")))
}

fn geometry(v: &Json, out: &mut Geometry, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(err("nesting too deep"));
    }
    let kind = v
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| err("missing 'type'"))?;
    if kind == "Feature" {
        return match v.get("geometry") {
            None | Some(Json::Null) => Ok(()),
            Some(g) => geometry(g, out, depth + 1),
        };
    }
    if kind == "GeometryCollection" {
        let gs = v
            .get("geometries")
            .ok_or_else(|| err("missing 'geometries'"))?;
        for g in array(gs, "geometries")? {
            geometry(g, out, depth + 1)?;
        }
        return Ok(());
    }
    let coords = v
        .get("coordinates")
        .ok_or_else(|| err(format!("{kind} without 'coordinates'")))?;
    match kind {
        "Point" => {
            // `[]` is an empty point.
            if !array(coords, "coordinates")?.is_empty() {
                out.points.push(position(coords)?);
            }
        }
        "MultiPoint" => out.points.extend(positions(coords)?),
        "LineString" => {
            let l = positions(coords)?;
            if !l.is_empty() {
                out.lines.push(l);
            }
        }
        "MultiLineString" => out
            .lines
            .extend(rings(coords)?.into_iter().filter(|l| !l.is_empty())),
        "Polygon" => {
            let r = rings(coords)?;
            if !r.is_empty() {
                out.polygons.push(r);
            }
        }
        "MultiPolygon" => {
            for p in array(coords, "coordinates")? {
                let r = rings(p)?;
                if !r.is_empty() {
                    out.polygons.push(r);
                }
            }
        }
        _ => return Err(err(format!("unknown geometry type '{kind}'"))),
    }
    Ok(())
}

/// Read a GeoJSON geometry object or `Feature`.
pub fn parse(v: &Json) -> Result<Geometry> {
    let mut g = Geometry::default();
    geometry(v, &mut g, 0)?;
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_features_and_collections() {
        let v = Json::parse(
            r#"{"type": "Feature", "properties": {"id": 1}, "geometry": {
                "type": "GeometryCollection", "geometries": [
                    {"type": "Point", "coordinates": [1, 2, 3]},
                    {"type": "MultiPolygon", "coordinates": [[[[0,0],[1,0],[1,1],[0,0]]]]},
                    {"type": "MultiLineString", "coordinates": [[[0,0],[1,1]], []]}
                ]}}"#,
        )
        .unwrap();
        let g = parse(&v).unwrap();
        assert_eq!(g.points, vec![[1.0, 2.0]]);
        assert_eq!(g.polygons.len(), 1);
        assert_eq!(g.lines.len(), 1);
    }

    #[test]
    fn rejects_bad_objects() {
        for bad in [
            r#"{"type": "Point"}"#,
            r#"{"type": "Circle", "coordinates": [0, 0]}"#,
            r#"{"type": "Point", "coordinates": [0]}"#,
            r#"{"coordinates": [0, 0]}"#,
        ] {
            assert!(parse(&Json::parse(bad).unwrap()).is_err(), "{bad}");
        }
    }
}
