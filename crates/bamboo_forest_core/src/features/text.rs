//! Text features: tokens of text columns as 0/1 features.
//!
//! A token is a maximal run of Unicode alphanumeric characters or `_`, lower-cased.
//! The *terms* of a text are its distinct n-grams of 1 to `ngrams` consecutive
//! tokens, joined by single spaces. Fitting keeps, per column, the `max_tokens`
//! terms found in at least `min_count` rows (most frequent first, ties in
//! code-point order); each becomes the feature `column:term` ("the text contains
//! the term"). Unseen terms are ignored and missing texts contain no term.

use std::collections::HashMap;

use super::{DerivedColumn, Values, check_keys, index_field, spec_err, str_field};
use crate::data::{Dataset, FeatureKind, TextView};
use crate::error::{Result, ensure_data, ensure_param};
use crate::json::Json;
use crate::parallel;

/// Tokenisation settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextConfig {
    /// Maximum vocabulary size per column.
    pub max_tokens: usize,
    /// Minimum number of training rows containing a term.
    pub min_count: usize,
    /// Longest n-gram (1 = single tokens).
    pub ngrams: usize,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            max_tokens: 1000,
            min_count: 2,
            ngrams: 1,
        }
    }
}

/// One text column and its vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub struct TextColumn {
    pub name: String,
    /// Position among the dataset's text columns.
    pub column: u32,
    /// Learned tokens (`None` before fitting).
    pub vocabulary: Option<Vec<String>>,
}

/// Text columns turned into token indicators.
#[derive(Debug, Clone, PartialEq)]
pub struct TextFeatures {
    pub config: TextConfig,
    pub columns: Vec<TextColumn>,
}

/// Distinct terms (n-grams of 1 to `ngrams` tokens) of `text`, sorted.
pub fn terms(text: &str, ngrams: usize) -> Vec<String> {
    let seq = token_sequence(text);
    let mut out: Vec<String> = Vec::with_capacity(seq.len() * ngrams);
    for n in 1..=ngrams.min(seq.len()) {
        out.extend(seq.windows(n).map(|w| w.join(" ")));
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Tokens of `text` in order.
fn token_sequence(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

impl TextFeatures {
    pub(super) fn from_json(v: &Json) -> Result<Self> {
        check_keys(
            v,
            &["columns", "max_tokens", "min_count", "ngrams"],
            "'text'",
        )?;
        let defaults = TextConfig::default();
        let count = |key: &str, default: usize| -> Result<usize> {
            match v.get(key) {
                None | Some(Json::Null) => Ok(default),
                Some(Json::Number(x)) if *x >= 0.0 && x.fract() == 0.0 => Ok(*x as usize),
                Some(_) => Err(spec_err(format!("'{key}' must be a non-negative integer"))),
            }
        };
        let config = TextConfig {
            max_tokens: count("max_tokens", defaults.max_tokens)?,
            min_count: count("min_count", defaults.min_count)?,
            ngrams: count("ngrams", defaults.ngrams)?,
        };
        ensure_param!(
            (1..=8).contains(&config.ngrams),
            "feature pipeline: 'ngrams' must be between 1 and 8"
        );
        ensure_param!(
            config.min_count >= 1,
            "feature pipeline: 'min_count' must be at least 1"
        );
        let columns = v
            .get("columns")
            .and_then(Json::as_array)
            .ok_or_else(|| spec_err("'text' needs a 'columns' array"))?
            .iter()
            .map(|c| {
                check_keys(c, &["name", "column"], "a text column")?;
                let name = str_field(c, "name", "a text column")?.to_string();
                Ok(TextColumn {
                    column: index_field(c, "column", &format!("text column '{name}'"))?,
                    name,
                    vocabulary: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure_param!(
            !columns.is_empty(),
            "feature pipeline: 'text' has no column"
        );
        Ok(Self { config, columns })
    }

    fn view<'a>(&self, data: &Dataset<'a>, c: &TextColumn) -> Result<TextView<'a>> {
        data.texts()
            .get(c.column as usize)
            .map(|t| t.1)
            .ok_or_else(|| {
                crate::BambooForestError::InvalidData(format!(
                    "text column '{}' (position {}) is missing ({} text columns)",
                    c.name,
                    c.column,
                    data.texts().len()
                ))
            })
    }

    /// Learn the vocabularies.
    pub(super) fn fit(&mut self, data: &Dataset<'_>) -> Result<()> {
        let cfg = self.config;
        for i in 0..self.columns.len() {
            let view = self.view(data, &self.columns[i])?;
            let mut counts: HashMap<String, usize> = HashMap::new();
            for r in 0..view.len() {
                for t in view
                    .get(r)
                    .map(|t| terms(t, self.config.ngrams))
                    .unwrap_or_default()
                {
                    *counts.entry(t).or_insert(0) += 1;
                }
            }
            let mut kept: Vec<(String, usize)> = counts
                .into_iter()
                .filter(|&(_, c)| c >= cfg.min_count)
                .collect();
            kept.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            kept.truncate(cfg.max_tokens);
            self.columns[i].vocabulary = Some(kept.into_iter().map(|(t, _)| t).collect());
        }
        Ok(())
    }

    pub(super) fn output_specs(&self) -> Vec<(String, FeatureKind)> {
        self.columns
            .iter()
            .flat_map(|c| {
                c.vocabulary
                    .iter()
                    .flatten()
                    .map(move |t| (format!("{}:{t}", c.name), FeatureKind::Numerical))
            })
            .collect()
    }

    pub(super) fn transform(&self, data: &Dataset<'_>, n_jobs: i32) -> Result<Vec<DerivedColumn>> {
        let n = data.n_rows();
        let threads = parallel::resolve_threads(n_jobs);
        const CHUNK: usize = 4096;
        let mut out = Vec::new();
        for c in &self.columns {
            let vocab = c.vocabulary.as_ref().ok_or_else(|| {
                crate::BambooForestError::NotFitted(format!(
                    "text column '{}' has no vocabulary",
                    c.name
                ))
            })?;
            let view = self.view(data, c)?;
            ensure_data!(
                view.len() == n,
                "text column '{}' has {} rows",
                c.name,
                view.len()
            );
            let index: HashMap<&str, u32> = vocab
                .iter()
                .enumerate()
                .map(|(j, t)| (t.as_str(), j as u32))
                .collect();
            // (row, token) hits, by chunks of rows.
            let hits = parallel::map_indexed(n.div_ceil(CHUNK), threads, |k| {
                let mut h: Vec<(u32, u32)> = Vec::new();
                for r in k * CHUNK..((k + 1) * CHUNK).min(n) {
                    for t in view
                        .get(r)
                        .map(|t| terms(t, self.config.ngrams))
                        .unwrap_or_default()
                    {
                        if let Some(&j) = index.get(t.as_str()) {
                            h.push((r as u32, j));
                        }
                    }
                }
                h
            });
            let mut cols: Vec<Vec<u8>> = vec![vec![0; n]; vocab.len()];
            for (r, j) in hits.into_iter().flatten() {
                cols[j as usize][r as usize] = 1;
            }
            out.extend(vocab.iter().zip(cols).map(|(t, v)| DerivedColumn {
                name: format!("{}:{t}", c.name),
                values: Values::U8(v),
                cardinality: None,
            }));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TextBuffer;
    use crate::features::FeaturePipeline;

    #[test]
    fn tokens_are_lowercase_word_runs() {
        assert_eq!(terms("Cheap PILLS, cheap!", 1), ["cheap", "pills"]);
        assert_eq!(terms("Hà Nội_2024 -- x", 1), ["hà", "nội_2024", "x"]);
        assert!(terms(" ,; ", 1).is_empty());
    }

    #[test]
    fn ngrams_join_consecutive_tokens() {
        assert_eq!(
            terms("Not good, not bad", 2),
            ["bad", "good", "good not", "not", "not bad", "not good"]
        );
        assert_eq!(terms("a b c", 3).len(), 6);
        assert_eq!(terms("a", 3), ["a"]);
        let spec = r#"{"text": {"columns": [{"name": "m", "column": 0}], "ngrams": 9}}"#;
        assert!(FeaturePipeline::from_json(spec).is_err());
    }

    #[test]
    fn vocabulary_by_document_frequency() {
        let texts = ["b a", "a c", "a b", "d", "c"];
        let buf = TextBuffer::from_values(texts.iter().map(|t| Some(*t)).chain([None]));
        let mut ds = Dataset::new();
        ds.push_text("msg", buf.view()).unwrap();
        let spec = r#"{"text": {"columns": [{"name": "msg", "column": 0}], "max_tokens": 2}}"#;
        let mut p = FeaturePipeline::from_json(spec).unwrap();
        assert!(p.transform(&ds, 1).is_err()); // not fitted
        p.fit(&ds).unwrap();
        // a: 3 rows, b: 2, c: 2 (b before c), d: 1 (below min_count).
        let names: Vec<String> = p.output_specs().into_iter().map(|s| s.0).collect();
        assert_eq!(names, ["msg:a", "msg:b"]);
        let d = p.transform(&ds, 1).unwrap();
        assert_eq!(d[0].values, Values::U8(vec![1, 1, 1, 0, 0, 0]));
        assert_eq!(d[1].values, Values::U8(vec![1, 0, 1, 0, 0, 0]));
        let mut big = Dataset::new();
        let many: Vec<String> = (0..10_000).map(|i| format!("w{} a b", i % 7)).collect();
        let buf = TextBuffer::from_values(many.iter().map(|s| Some(s.as_str())));
        big.push_text("msg", buf.view()).unwrap();
        assert_eq!(p.transform(&big, 1).unwrap(), p.transform(&big, 4).unwrap());
    }
}
