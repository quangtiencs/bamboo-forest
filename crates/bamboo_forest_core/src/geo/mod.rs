//! Planar and spherical geometry for geographic features.
//!
//! * [`wkt`], [`wkb`], [`geojson`] read the three common interchange formats into a
//!   flat [`Geometry`] (points, line strings and polygons of any collection).
//! * [`index`] is a static bounding-volume hierarchy.
//! * [`RegionIndex`] answers "which polygons contain this point" in three stages:
//!   bounding box (through the hierarchy), convex hull, then the exact polygon test.
//! * [`DistanceIndex`] gives the distance from a point to the nearest geometry
//!   (zero inside a polygon) by branch-and-bound over segment boxes.
//!
//! Coordinates are `[x, y]` = `[longitude, latitude]` in degrees for [`Crs::Wgs84`]
//! (distances in metres on a sphere of radius [`EARTH_RADIUS_M`]) or in any
//! projected unit for [`Crs::Planar`] (Euclidean distances in that unit).
//! Containment is decided in the plane of the coordinates for both, like GeoJSON
//! and shapely: polygon edges are straight lines in longitude / latitude.

pub mod geojson;
pub mod index;
pub mod wkb;
pub mod wkt;

use crate::error::{BambooForestError, Result, ensure_data};
use crate::json::Json;
use index::{Aabb, Bvh};

/// A 2-D coordinate `[x, y]` (longitude, latitude for geographic data).
pub type Coord = [f64; 2];

/// Mean Earth radius (IUGG), in metres.
pub const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// The parts of a geometry, collections flattened. Polygons are lists of rings,
/// the exterior first; rings may be closed or not.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Geometry {
    pub points: Vec<Coord>,
    pub lines: Vec<Vec<Coord>>,
    pub polygons: Vec<Vec<Vec<Coord>>>,
}

impl Geometry {
    /// True when the geometry has no part.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty() && self.lines.is_empty() && self.polygons.is_empty()
    }

    /// Every coordinate.
    pub fn coords(&self) -> impl Iterator<Item = &Coord> {
        self.points
            .iter()
            .chain(self.lines.iter().flatten())
            .chain(self.polygons.iter().flatten().flatten())
    }

    /// Parse a textual geometry: WKT / EWKT, GeoJSON text (starting with `{`), or
    /// hexadecimal WKB.
    pub fn parse_text(text: &str) -> Result<Self> {
        let t = text.trim_start();
        match t.as_bytes().first() {
            Some(b'{') => geojson::parse(&Json::parse(t)?),
            Some(b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')
                if t.trim_end().bytes().all(|b| b.is_ascii_hexdigit()) =>
            {
                wkb::parse(&wkb::from_hex(t)?)
            }
            _ => wkt::parse(t),
        }
    }

    /// Parse a geometry given in a JSON document: a GeoJSON object, or a string
    /// accepted by [`Geometry::parse_text`].
    pub fn from_json(v: &Json) -> Result<Self> {
        match v {
            Json::Str(s) => Self::parse_text(s),
            Json::Object(_) => geojson::parse(v),
            _ => Err(BambooForestError::InvalidData(
                "a geometry must be a WKT / hex WKB / GeoJSON string or a GeoJSON object".into(),
            )),
        }
    }

    /// Parse WKB bytes, or UTF-8 text accepted by [`Geometry::parse_text`].
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        match bytes.first() {
            Some(0 | 1) => wkb::parse(bytes),
            _ => {
                let text = std::str::from_utf8(bytes).map_err(|_| {
                    BambooForestError::InvalidData(
                        "geometry bytes are neither WKB nor UTF-8".into(),
                    )
                })?;
                Self::parse_text(text)
            }
        }
    }
}

/// Coordinate reference system of a geographic feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Crs {
    /// Longitude / latitude in degrees (WGS 84); distances in metres on a sphere.
    #[default]
    Wgs84,
    /// Projected coordinates; Euclidean distances in the coordinate unit.
    Planar,
}

impl Crs {
    /// Parse `"wgs84"` or `"planar"`.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "wgs84" => Ok(Self::Wgs84),
            "planar" => Ok(Self::Planar),
            _ => Err(BambooForestError::InvalidParameter(format!(
                "unknown crs '{s}' (expected 'wgs84' or 'planar')"
            ))),
        }
    }

    /// Name accepted by [`Crs::parse`].
    pub fn name(self) -> &'static str {
        match self {
            Self::Wgs84 => "wgs84",
            Self::Planar => "planar",
        }
    }

    /// Check that a coordinate is usable (`what` names it in the error).
    pub fn check(self, c: Coord, what: &str) -> Result<()> {
        ensure_data!(
            c[0].is_finite() && c[1].is_finite(),
            "{what}: non-finite coordinate {c:?}"
        );
        if self == Self::Wgs84 {
            ensure_data!(
                (-90.0..=90.0).contains(&c[1]),
                "{what}: latitude {} is outside [-90, 90] (are latitude and longitude swapped?)",
                c[1]
            );
            ensure_data!(
                (-180.0..=180.0).contains(&c[0]),
                "{what}: longitude {} is outside [-180, 180]",
                c[0]
            );
        }
        Ok(())
    }
}

// -- vector helpers -------------------------------------------------------------------

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Unit vector of a longitude / latitude in degrees.
fn unit(c: Coord) -> V3 {
    let (lon, lat) = (c[0].to_radians(), c[1].to_radians());
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// Angle between two unit vectors (stable for small and large angles).
fn angle(a: V3, b: V3) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

/// Angular distance from `p` to the great-circle arc `a`-`b` (unit vectors).
fn arc_distance(p: V3, a: V3, b: V3) -> f64 {
    let n = cross(a, b);
    let nn = norm(n);
    if nn < 1e-15 {
        return angle(p, a);
    }
    let n = [n[0] / nn, n[1] / nn, n[2] / nn];
    let pd = dot(p, n);
    let q = [p[0] - pd * n[0], p[1] - pd * n[1], p[2] - pd * n[2]];
    if dot(cross(a, q), n) >= 0.0 && dot(cross(q, b), n) >= 0.0 {
        pd.abs().min(1.0).asin()
    } else {
        angle(p, a).min(angle(p, b))
    }
}

/// Euclidean distance from `p` to the segment `a`-`b`.
fn segment_distance(p: Coord, a: Coord, b: Coord) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
}

/// Great-circle distance in metres between two longitude / latitude points.
pub fn haversine_m(a: Coord, b: Coord) -> f64 {
    angle(unit(a), unit(b)) * EARTH_RADIUS_M
}

// -- polygons -------------------------------------------------------------------------

/// Convex hull (counter-clockwise, Andrew's monotone chain).
fn convex_hull(points: &[Coord]) -> Vec<Coord> {
    let mut pts: Vec<Coord> = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let turn = |o: Coord, a: Coord, b: Coord| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<Coord> = Vec::with_capacity(2 * pts.len());
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &Coord>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in iter {
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

/// Number of edges per band of the crossing-number index.
const EDGES_PER_BAND: usize = 8;
/// Maximum number of bands of one polygon.
const MAX_BANDS: usize = 4096;

/// A polygon prepared for fast point-in-polygon tests.
#[derive(Debug, Clone)]
struct PreparedPolygon {
    bbox: [f64; 4],
    /// Convex hull of the exterior ring (counter-clockwise), when non-degenerate.
    hull: Vec<Coord>,
    /// Edges of every ring.
    edges: Vec<[Coord; 2]>,
    /// Horizontal bands over `[bbox.ymin, bbox.ymax]`: `band_edges[band_start[k]..
    /// band_start[k + 1]]` are the edges whose y-range meets band `k`.
    band_start: Vec<u32>,
    band_edges: Vec<u32>,
}

impl PreparedPolygon {
    fn new(rings: &[Vec<Coord>]) -> Option<Self> {
        let mut edges = Vec::new();
        for ring in rings {
            let n = ring.len();
            for i in 0..n {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                if a != b {
                    edges.push([a, b]);
                }
            }
        }
        let ext = rings.first()?;
        if ext.len() < 3 {
            return None;
        }
        let mut bbox = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for c in ext {
            bbox = [
                bbox[0].min(c[0]),
                bbox[1].min(c[1]),
                bbox[2].max(c[0]),
                bbox[3].max(c[1]),
            ];
        }
        let hull = convex_hull(ext);
        let n_bands = (edges.len() / EDGES_PER_BAND).clamp(1, MAX_BANDS);
        let height = bbox[3] - bbox[1];
        let band = |y: f64| -> usize {
            if height <= 0.0 {
                0
            } else {
                (((y - bbox[1]) / height * n_bands as f64) as usize).min(n_bands - 1)
            }
        };
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
        for (e, [a, b]) in edges.iter().enumerate() {
            let (lo, hi) = (
                band(a[1].min(b[1]).max(bbox[1])),
                band(a[1].max(b[1]).min(bbox[3])),
            );
            for l in &mut lists[lo..=hi] {
                l.push(e as u32);
            }
        }
        let mut band_start = Vec::with_capacity(n_bands + 1);
        let mut band_edges = Vec::new();
        band_start.push(0);
        for l in lists {
            band_edges.extend(l);
            band_start.push(band_edges.len() as u32);
        }
        Some(Self {
            bbox,
            hull,
            edges,
            band_start,
            band_edges,
        })
    }

    fn n_bands(&self) -> usize {
        self.band_start.len() - 1
    }

    /// Point-in-polygon (even-odd rule over every ring, so holes are excluded).
    fn contains(&self, p: Coord) -> bool {
        let b = self.bbox;
        if !(p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3]) {
            return false;
        }
        if self.hull.len() >= 3 {
            let h = &self.hull;
            for i in 0..h.len() {
                let (a, c) = (h[i], h[(i + 1) % h.len()]);
                if (c[0] - a[0]) * (p[1] - a[1]) - (c[1] - a[1]) * (p[0] - a[0]) < 0.0 {
                    return false;
                }
            }
        }
        let n_bands = self.n_bands();
        let height = b[3] - b[1];
        let k = if height <= 0.0 {
            0
        } else {
            (((p[1] - b[1]) / height * n_bands as f64) as usize).min(n_bands - 1)
        };
        let ids = &self.band_edges[self.band_start[k] as usize..self.band_start[k + 1] as usize];
        let mut inside = false;
        for &e in ids {
            let [a, c] = self.edges[e as usize];
            if (a[1] > p[1]) != (c[1] > p[1])
                && p[0] < (c[0] - a[0]) * (p[1] - a[1]) / (c[1] - a[1]) + a[0]
            {
                inside = !inside;
            }
        }
        inside
    }
}

/// Polygons indexed for containment queries.
#[derive(Debug, Clone)]
pub struct RegionIndex {
    polygons: Vec<PreparedPolygon>,
    /// Owner (caller-defined id, e.g. the geometry index) of every polygon.
    owners: Vec<u32>,
    bvh: Bvh,
}

impl RegionIndex {
    /// Index polygons, each tagged with an owner id.
    pub fn new<'a>(polygons: impl IntoIterator<Item = (u32, &'a [Vec<Coord>])>) -> Self {
        let mut prepared = Vec::new();
        let mut owners = Vec::new();
        for (owner, rings) in polygons {
            if let Some(p) = PreparedPolygon::new(rings) {
                prepared.push(p);
                owners.push(owner);
            }
        }
        let boxes = prepared
            .iter()
            .map(|p| Aabb::new([p.bbox[0], p.bbox[1], 0.0], [p.bbox[2], p.bbox[3], 0.0]))
            .collect();
        Self {
            polygons: prepared,
            owners,
            bvh: Bvh::new(boxes),
        }
    }

    /// True when no polygon is indexed.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Call `f(owner)` for every polygon containing `p` (in no particular order).
    pub fn for_each_containing(&self, p: Coord, mut f: impl FnMut(u32)) {
        self.bvh.for_each_containing([p[0], p[1], 0.0], |i| {
            if self.polygons[i].contains(p) {
                f(self.owners[i]);
            }
        });
    }

    /// True when some polygon contains `p`.
    pub fn contains(&self, p: Coord) -> bool {
        let mut hit = false;
        self.for_each_containing(p, |_| hit = true);
        hit
    }
}

/// Geometries indexed for nearest-distance queries.
#[derive(Debug, Clone)]
pub struct DistanceIndex {
    crs: Crs,
    /// Segments (a point is a segment of length zero), in the query space: planar
    /// coordinates, or unit vectors on the sphere.
    segments: Vec<[V3; 2]>,
    /// Geometry (position in the indexed sequence) of every segment.
    owners: Vec<u32>,
    bvh: Bvh,
    /// Polygon interiors (distance zero), labelled by geometry.
    regions: RegionIndex,
}

impl DistanceIndex {
    /// Index every part of `geometries`.
    pub fn new<'a>(crs: Crs, geometries: impl IntoIterator<Item = &'a Geometry>) -> Self {
        let lift = |c: Coord| match crs {
            Crs::Wgs84 => unit(c),
            Crs::Planar => [c[0], c[1], 0.0],
        };
        let mut segments: Vec<[V3; 2]> = Vec::new();
        let mut owners: Vec<u32> = Vec::new();
        let mut polygons: Vec<(u32, &[Vec<Coord>])> = Vec::new();
        let push_path = |path: &[Coord], closed: bool, segments: &mut Vec<[V3; 2]>| {
            if path.len() == 1 {
                segments.push([lift(path[0]), lift(path[0])]);
            }
            for w in path.windows(2) {
                segments.push([lift(w[0]), lift(w[1])]);
            }
            if closed && path.len() > 2 && path[0] != path[path.len() - 1] {
                segments.push([lift(path[path.len() - 1]), lift(path[0])]);
            }
        };
        for (gi, g) in geometries.into_iter().enumerate() {
            let gi = gi as u32;
            for &p in &g.points {
                segments.push([lift(p), lift(p)]);
            }
            for l in &g.lines {
                push_path(l, false, &mut segments);
            }
            for poly in &g.polygons {
                for ring in poly {
                    push_path(ring, true, &mut segments);
                }
                polygons.push((gi, poly));
            }
            owners.resize(segments.len(), gi);
        }
        let boxes = segments
            .iter()
            .map(|&[a, b]| {
                let mut bx = Aabb::new(
                    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
                    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
                );
                if crs == Crs::Wgs84 {
                    // The arc bulges out of its chord by at most the sagitta.
                    bx.expand(1.0 - (angle(a, b) / 2.0).cos());
                }
                bx
            })
            .collect();
        Self {
            crs,
            segments,
            owners,
            bvh: Bvh::new(boxes),
            regions: RegionIndex::new(polygons),
        }
    }

    /// Distance from `p` to the nearest indexed geometry (zero inside a polygon,
    /// NaN when nothing is indexed).
    pub fn distance(&self, p: Coord) -> f64 {
        self.nearest(p).map_or(f64::NAN, |(_, d)| d)
    }

    /// The nearest indexed geometry (its position in the indexed sequence; the
    /// first one on ties) and its distance from `p`; `None` when nothing is
    /// indexed. Inside polygons the distance is zero and the geometry is the
    /// first polygon containing `p`.
    pub fn nearest(&self, p: Coord) -> Option<(u32, f64)> {
        if self.segments.is_empty() {
            return None;
        }
        if !self.regions.is_empty() {
            let mut first: Option<u32> = None;
            self.regions
                .for_each_containing(p, |g| first = Some(first.map_or(g, |f| f.min(g))));
            if let Some(g) = first {
                return Some((g, 0.0));
            }
        }
        let (d, i) = match self.crs {
            Crs::Planar => {
                let q = [p[0], p[1], 0.0];
                self.bvh.nearest(
                    |b| b.distance(q),
                    |i| {
                        let [a, b] = self.segments[i];
                        segment_distance(p, [a[0], a[1]], [b[0], b[1]])
                    },
                )
            }
            Crs::Wgs84 => {
                let q = unit(p);
                let (rad, i) = self.bvh.nearest(
                    |b| 2.0 * (b.distance(q) / 2.0).min(1.0).asin(),
                    |i| {
                        let [a, b] = self.segments[i];
                        arc_distance(q, a, b)
                    },
                );
                (rad * EARTH_RADIUS_M, i)
            }
        };
        // Segments are stored in geometry order: the first nearest segment
        // belongs to the first nearest geometry.
        i.map(|i| (self.owners[i], d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, s: f64) -> Vec<Coord> {
        vec![
            [x0, y0],
            [x0 + s, y0],
            [x0 + s, y0 + s],
            [x0, y0 + s],
            [x0, y0],
        ]
    }

    #[test]
    fn parses_any_text_format() {
        let wkt = Geometry::parse_text("POINT (1 2)").unwrap();
        let gj = Geometry::parse_text(r#"{"type": "Point", "coordinates": [1, 2]}"#).unwrap();
        let hex = Geometry::parse_text("0101000000000000000000F03F0000000000000040").unwrap();
        assert_eq!(wkt, gj);
        assert_eq!(wkt, hex);
        let wkb = wkb::from_hex("0101000000000000000000F03F0000000000000040").unwrap();
        assert_eq!(Geometry::parse_bytes(&wkb).unwrap(), wkt);
        assert_eq!(Geometry::parse_bytes(b"POINT (1 2)").unwrap(), wkt);
    }

    #[test]
    fn containment_with_holes_and_many_edges() {
        let outer = square(0.0, 0.0, 10.0);
        let hole = square(4.0, 4.0, 2.0);
        // A circle with many edges exercises the band index.
        let circle: Vec<Coord> = (0..=1000)
            .map(|i| {
                let t = i as f64 / 1000.0 * std::f64::consts::TAU;
                [20.0 + 5.0 * t.cos(), 5.0 + 5.0 * t.sin()]
            })
            .collect();
        let polys = [vec![outer, hole], vec![circle]];
        let idx = RegionIndex::new(
            polys
                .iter()
                .enumerate()
                .map(|(i, p)| (i as u32, p.as_slice())),
        );
        let hits = |p: Coord| {
            let mut v = Vec::new();
            idx.for_each_containing(p, |o| v.push(o));
            v
        };
        assert_eq!(hits([1.0, 1.0]), vec![0]);
        assert!(hits([5.0, 5.0]).is_empty()); // in the hole
        assert_eq!(hits([20.0, 5.0]), vec![1]);
        assert_eq!(hits([24.9, 5.0]), vec![1]);
        assert!(hits([24.9, 9.9]).is_empty()); // inside the bbox and outside the circle
        assert!(hits([-1.0, 5.0]).is_empty());
    }

    #[test]
    fn planar_distances() {
        let g = Geometry {
            points: vec![[10.0, 10.0]],
            lines: vec![vec![[0.0, 0.0], [4.0, 0.0]]],
            polygons: vec![vec![square(20.0, 0.0, 2.0)]],
        };
        let idx = DistanceIndex::new(Crs::Planar, [&g]);
        assert_eq!(idx.distance([2.0, 3.0]), 3.0);
        assert_eq!(idx.distance([7.0, 4.0]), 5.0);
        assert_eq!(idx.distance([10.0, 9.0]), 1.0);
        assert_eq!(idx.distance([21.0, 1.0]), 0.0);
        assert_eq!(idx.distance([23.0, 1.0]), 1.0);
    }

    #[test]
    fn spherical_distances_match_brute_force() {
        // A meridian segment: the distance from a point east of it at the same
        // latitude is the cross-track distance.
        let line = Geometry {
            lines: vec![vec![[106.0, 10.0], [106.0, 11.0]]],
            ..Geometry::default()
        };
        let idx = DistanceIndex::new(Crs::Wgs84, [&line]);
        let d = idx.distance([106.01, 10.5]);
        let lat = 10.5f64.to_radians();
        let expected = (lat.cos() * 0.01f64.to_radians().sin()).asin() * EARTH_RADIUS_M;
        assert!((d - expected).abs() < 1e-6, "{d} vs {expected}");
        // Beyond the end of the segment: distance to the endpoint.
        let d = idx.distance([106.0, 12.0]);
        assert!((d - haversine_m([106.0, 11.0], [106.0, 12.0])).abs() < 1e-6);
        // Many random segments: the index agrees with a linear scan.
        let mut rng = crate::rng::Rng::new(3);
        let mut g = Geometry::default();
        for _ in 0..500 {
            let (x, y) = (100.0 + 10.0 * rng.next_f64(), 5.0 + 15.0 * rng.next_f64());
            g.lines.push(vec![
                [x, y],
                [x + 0.3 * rng.next_f64(), y + 0.3 * rng.next_f64()],
            ]);
        }
        let idx = DistanceIndex::new(Crs::Wgs84, [&g]);
        for _ in 0..200 {
            let p = [95.0 + 20.0 * rng.next_f64(), 25.0 * rng.next_f64()];
            let q = unit(p);
            let brute = g
                .lines
                .iter()
                .map(|l| arc_distance(q, unit(l[0]), unit(l[1])))
                .fold(f64::INFINITY, f64::min)
                * EARTH_RADIUS_M;
            assert!((idx.distance(p) - brute).abs() < 1e-6);
        }
    }

    #[test]
    fn crs_checks_coordinates() {
        assert!(Crs::Wgs84.check([106.7, 10.8], "x").is_ok());
        let e = Crs::Wgs84.check([10.8, 106.7], "x").unwrap_err();
        assert!(e.to_string().contains("swapped"));
        assert!(Crs::Planar.check([1e6, 2e6], "x").is_ok());
        assert!(Crs::Planar.check([f64::NAN, 0.0], "x").is_err());
    }
}
