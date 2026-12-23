//! Well-known binary (OGC / ISO WKB and PostGIS EWKB), either byte order.
//!
//! Z / M ordinates are read and dropped. A point with NaN coordinates is the WKB
//! encoding of `POINT EMPTY`.

use super::{Coord, Geometry};
use crate::error::{BambooForestError, Result};

fn err(msg: impl std::fmt::Display) -> BambooForestError {
    BambooForestError::InvalidData(format!("invalid WKB: {msg}"))
}

/// Nesting limit for collections.
const MAX_DEPTH: usize = 64;

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self
            .b
            .get(self.i..self.i + N)
            .ok_or_else(|| err("truncated"))?;
        self.i += N;
        Ok(s.try_into().expect("N bytes"))
    }

    fn u32(&mut self, le: bool) -> Result<u32> {
        let b = self.take::<4>()?;
        Ok(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn f64(&mut self, le: bool) -> Result<f64> {
        let b = self.take::<8>()?;
        Ok(if le {
            f64::from_le_bytes(b)
        } else {
            f64::from_be_bytes(b)
        })
    }

    /// A count, checked against the remaining bytes (`item` bytes at least each).
    fn count(&mut self, le: bool, item: usize) -> Result<usize> {
        let n = self.u32(le)? as usize;
        if n.saturating_mul(item) > self.b.len() - self.i {
            return Err(err("count exceeds the data"));
        }
        Ok(n)
    }

    fn coord(&mut self, le: bool, dims: usize) -> Result<Coord> {
        let x = self.f64(le)?;
        let y = self.f64(le)?;
        for _ in 2..dims {
            self.f64(le)?;
        }
        Ok([x, y])
    }

    fn coords(&mut self, le: bool, dims: usize) -> Result<Vec<Coord>> {
        let n = self.count(le, 8 * dims)?;
        (0..n).map(|_| self.coord(le, dims)).collect()
    }

    fn geometry(&mut self, out: &mut Geometry, depth: usize) -> Result<()> {
        if depth > MAX_DEPTH {
            return Err(err("nesting too deep"));
        }
        let le = match self.take::<1>()?[0] {
            0 => false,
            1 => true,
            b => return Err(err(format!("bad byte-order mark {b}"))),
        };
        let raw = self.u32(le)?;
        // EWKB flags, then ISO dimension thousands.
        let (mut z, mut m) = (raw & 0x8000_0000 != 0, raw & 0x4000_0000 != 0);
        if raw & 0x2000_0000 != 0 {
            self.u32(le)?; // SRID
        }
        let code = raw & 0x0FFF_FFFF;
        match code / 1000 {
            0 => {}
            1 => z = true,
            2 => m = true,
            3 => (z, m) = (true, true),
            _ => return Err(err(format!("unknown geometry type {code}"))),
        }
        let dims = 2 + z as usize + m as usize;
        match code % 1000 {
            1 => {
                let c = self.coord(le, dims)?;
                if !(c[0].is_nan() && c[1].is_nan()) {
                    out.points.push(c);
                }
            }
            2 => {
                let c = self.coords(le, dims)?;
                if !c.is_empty() {
                    out.lines.push(c);
                }
            }
            3 | 17 => {
                let n = self.count(le, 4)?;
                let rings = (0..n)
                    .map(|_| self.coords(le, dims))
                    .collect::<Result<Vec<_>>>()?;
                if !rings.is_empty() {
                    out.polygons.push(rings);
                }
            }
            4..=7 => {
                let n = self.count(le, 5)?;
                for _ in 0..n {
                    self.geometry(out, depth + 1)?;
                }
            }
            t => return Err(err(format!("unsupported geometry type {t}"))),
        }
        Ok(())
    }
}

/// Parse a WKB / EWKB geometry.
pub fn parse(bytes: &[u8]) -> Result<Geometry> {
    let mut r = Reader { b: bytes, i: 0 };
    let mut g = Geometry::default();
    r.geometry(&mut g, 0)?;
    if r.i != bytes.len() {
        return Err(err("trailing bytes"));
    }
    Ok(g)
}

/// Decode a hexadecimal string (as written by `ST_AsHexEWKB` or shapely's `wkb_hex`).
pub fn from_hex(text: &str) -> Result<Vec<u8>> {
    let s = text.trim().as_bytes();
    if s.len() % 2 != 0 {
        return Err(err("odd number of hex digits"));
    }
    let digit = |c: u8| match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(err("not a hex digit")),
    };
    s.chunks(2)
        .map(|p| Ok(digit(p[0])? << 4 | digit(p[1])?))
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Little-endian WKB of a polygon.
    pub(crate) fn polygon(rings: &[&[Coord]]) -> Vec<u8> {
        let mut b = vec![1u8];
        b.extend(3u32.to_le_bytes());
        b.extend((rings.len() as u32).to_le_bytes());
        for r in rings {
            b.extend((r.len() as u32).to_le_bytes());
            for c in *r {
                b.extend(c[0].to_le_bytes());
                b.extend(c[1].to_le_bytes());
            }
        }
        b
    }

    #[test]
    fn reads_both_byte_orders_and_ewkb() {
        // Big-endian POINT (1 2).
        let mut be = vec![0u8];
        be.extend(1u32.to_be_bytes());
        be.extend(1.0f64.to_be_bytes());
        be.extend(2.0f64.to_be_bytes());
        assert_eq!(parse(&be).unwrap().points, vec![[1.0, 2.0]]);
        // EWKB POINT Z with SRID.
        let mut e = vec![1u8];
        e.extend((0xA000_0001u32).to_le_bytes());
        e.extend(4326u32.to_le_bytes());
        for v in [3.0f64, 4.0, 5.0] {
            e.extend(v.to_le_bytes());
        }
        assert_eq!(parse(&e).unwrap().points, vec![[3.0, 4.0]]);
        // ISO MULTIPOLYGON of one polygon.
        let poly = polygon(&[&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]);
        let mut mp = vec![1u8];
        mp.extend(6u32.to_le_bytes());
        mp.extend(1u32.to_le_bytes());
        mp.extend(&poly);
        assert_eq!(parse(&mp).unwrap().polygons[0][0].len(), 4);
        let hex: String = mp.iter().map(|b| format!("{b:02X}")).collect();
        assert_eq!(from_hex(&hex).unwrap(), mp);
    }

    #[test]
    fn rejects_truncated_or_huge_counts() {
        let poly = polygon(&[&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]);
        assert!(parse(&poly[..poly.len() - 1]).is_err());
        let mut huge = vec![1u8];
        huge.extend(2u32.to_le_bytes());
        huge.extend(u32::MAX.to_le_bytes());
        assert!(parse(&huge).is_err());
        assert!(from_hex("0G").is_err());
    }
}
