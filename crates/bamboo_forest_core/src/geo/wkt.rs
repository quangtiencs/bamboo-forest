//! Well-known text (OGC WKT, also EWKT with an `SRID=n;` prefix).
//!
//! Every geometry type of the simple-features model is read, with optional `Z`,
//! `M` or `ZM` ordinates (dropped: Bamboo Forest works in two dimensions) and `EMPTY`
//! parts. Both `MULTIPOINT (1 2, 3 4)` and `MULTIPOINT ((1 2), (3 4))` are accepted.

use super::{Coord, Geometry};
use crate::error::{BambooForestError, Result};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Num(f64),
    Open,
    Close,
    Comma,
}

fn err(msg: impl std::fmt::Display) -> BambooForestError {
    BambooForestError::InvalidData(format!("invalid WKT: {msg}"))
}

fn tokenize(text: &str) -> Result<Vec<Tok>> {
    let s = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        match c {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'(' => {
                out.push(Tok::Open);
                i += 1;
            }
            b')' => {
                out.push(Tok::Close);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'a'..=b'z' | b'A'..=b'Z' => {
                let start = i;
                while i < s.len() && s[i].is_ascii_alphabetic() {
                    i += 1;
                }
                out.push(Tok::Word(text[start..i].to_ascii_uppercase()));
            }
            b'-' | b'+' | b'.' | b'0'..=b'9' => {
                let start = i;
                i += 1;
                while i < s.len()
                    && (s[i].is_ascii_digit() || matches!(s[i], b'.' | b'e' | b'E' | b'-' | b'+'))
                {
                    i += 1;
                }
                let v: f64 = text[start..i]
                    .parse()
                    .map_err(|_| err(format!("bad number '{}'", &text[start..i])))?;
                out.push(Tok::Num(v));
            }
            _ => return Err(err(format!("unexpected character '{}'", c as char))),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.i)
    }

    fn next(&mut self) -> Result<Tok> {
        let t = self
            .toks
            .get(self.i)
            .cloned()
            .ok_or_else(|| err("unexpected end"))?;
        self.i += 1;
        Ok(t)
    }

    fn expect(&mut self, t: Tok) -> Result<()> {
        let got = self.next()?;
        if got == t {
            Ok(())
        } else {
            Err(err(format!("expected {t:?}, got {got:?}")))
        }
    }

    /// `EMPTY` (consumed, returns true) or an opening parenthesis (consumed).
    fn open_or_empty(&mut self) -> Result<bool> {
        match self.next()? {
            Tok::Word(w) if w == "EMPTY" => Ok(true),
            Tok::Open => Ok(false),
            t => Err(err(format!("expected '(' or EMPTY, got {t:?}"))),
        }
    }

    /// One coordinate: 2 to 4 numbers, the first two kept.
    fn coord(&mut self) -> Result<Coord> {
        let mut v = Vec::with_capacity(4);
        while let Some(Tok::Num(x)) = self.peek() {
            v.push(*x);
            self.i += 1;
        }
        if !(2..=4).contains(&v.len()) {
            return Err(err(format!("a coordinate has {} values", v.len())));
        }
        Ok([v[0], v[1]])
    }

    /// Comma-separated items up to the closing parenthesis (consumed).
    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let mut out = vec![item(self)?];
        loop {
            match self.next()? {
                Tok::Comma => out.push(item(self)?),
                Tok::Close => return Ok(out),
                t => return Err(err(format!("expected ',' or ')', got {t:?}"))),
            }
        }
    }

    fn coords(&mut self) -> Result<Vec<Coord>> {
        if self.open_or_empty()? {
            return Ok(Vec::new());
        }
        self.list(Self::coord)
    }

    fn rings(&mut self) -> Result<Vec<Vec<Coord>>> {
        if self.open_or_empty()? {
            return Ok(Vec::new());
        }
        self.list(Self::coords)
    }

    fn geometry(&mut self, out: &mut Geometry) -> Result<()> {
        let kind = match self.next()? {
            Tok::Word(w) => w,
            t => return Err(err(format!("expected a geometry type, got {t:?}"))),
        };
        // Dimension tags: `POINT Z (...)`, `POINT ZM (...)`, `POINTM (...)` is
        // tokenised as one word and handled by stripping the suffix below.
        if let Some(Tok::Word(w)) = self.peek()
            && matches!(w.as_str(), "Z" | "M" | "ZM")
        {
            self.i += 1;
        }
        let base = [
            "POINT",
            "LINESTRING",
            "POLYGON",
            "MULTIPOINT",
            "MULTILINESTRING",
        ]
        .into_iter()
        .chain(["MULTIPOLYGON", "GEOMETRYCOLLECTION", "TRIANGLE"])
        .find(|b| {
            kind == *b
                || kind
                    .strip_prefix(b)
                    .is_some_and(|s| matches!(s, "Z" | "M" | "ZM"))
        })
        .ok_or_else(|| err(format!("unknown geometry type '{kind}'")))?;
        match base {
            "POINT" => {
                if !self.open_or_empty()? {
                    out.points.push(self.coord()?);
                    self.expect(Tok::Close)?;
                }
            }
            "LINESTRING" => {
                let c = self.coords()?;
                if !c.is_empty() {
                    out.lines.push(c);
                }
            }
            "POLYGON" | "TRIANGLE" => {
                let r = self.rings()?;
                if !r.is_empty() {
                    out.polygons.push(r);
                }
            }
            "MULTIPOINT" => {
                if !self.open_or_empty()? {
                    let pts = self.list(|p| match p.peek() {
                        Some(Tok::Open) => {
                            p.i += 1;
                            let c = p.coord()?;
                            p.expect(Tok::Close)?;
                            Ok(Some(c))
                        }
                        Some(Tok::Word(w)) if w == "EMPTY" => {
                            p.i += 1;
                            Ok(None)
                        }
                        _ => p.coord().map(Some),
                    })?;
                    out.points.extend(pts.into_iter().flatten());
                }
            }
            "MULTILINESTRING" => {
                let lines = self.rings()?;
                out.lines
                    .extend(lines.into_iter().filter(|l| !l.is_empty()));
            }
            "MULTIPOLYGON" => {
                if !self.open_or_empty()? {
                    let polys = self.list(Self::rings)?;
                    out.polygons
                        .extend(polys.into_iter().filter(|p| !p.is_empty()));
                }
            }
            _ => {
                if !self.open_or_empty()? {
                    self.list(|p| p.geometry(out))?;
                }
            }
        }
        Ok(())
    }
}

/// Parse a WKT (or EWKT) geometry.
pub fn parse(text: &str) -> Result<Geometry> {
    let body = match text
        .trim_start()
        .strip_prefix("SRID=")
        .or_else(|| text.trim_start().strip_prefix("srid="))
    {
        Some(rest) => {
            rest.split_once(';')
                .ok_or_else(|| err("EWKT prefix without ';'"))?
                .1
        }
        None => text,
    };
    let mut p = Parser {
        toks: tokenize(body)?,
        i: 0,
    };
    let mut g = Geometry::default();
    p.geometry(&mut g)?;
    if p.i != p.toks.len() {
        return Err(err("trailing tokens"));
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn reads_every_type() {
        let g = parse("POINT (1 2)").unwrap();
        assert_eq!(g.points, vec![[1.0, 2.0]]);
        let g = parse("linestring z (0 0 1, 1 1 2)").unwrap();
        assert_eq!(g.lines, vec![vec![[0.0, 0.0], [1.0, 1.0]]]);
        let g = parse("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 1))").unwrap();
        assert_eq!(g.polygons[0].len(), 2);
        let g = parse("MULTIPOINT ((1 2), EMPTY, (3 4))").unwrap();
        assert_eq!(g.points.len(), 2);
        let g = parse("MULTIPOINT (1 2, 3 4)").unwrap();
        assert_eq!(g.points.len(), 2);
        let g =
            parse("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), EMPTY, ((5 5, 6 5, 6 6, 5 5)))").unwrap();
        assert_eq!(g.polygons.len(), 2);
        let g = parse(
            "SRID=4326;GEOMETRYCOLLECTION (POINT (1 2), LINESTRING EMPTY, POINTZM (3 4 5 6))",
        )
        .unwrap();
        assert_eq!(g.points, vec![[1.0, 2.0], [3.0, 4.0]]);
        assert!(parse("POINT EMPTY").unwrap().is_empty());
    }

    #[test]
    fn rejects_malformed_text() {
        for bad in [
            "POINT (1)",
            "POINT (1 2",
            "CIRCLE (1 2)",
            "POINT (1 2) x",
            "LINESTRING (1 2,)",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
