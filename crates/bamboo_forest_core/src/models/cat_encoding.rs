//! Target-statistics encoding of categorical features for boosting (CatBoost-style).
//!
//! A categorical feature with many categories is replaced by numerical features:
//! the smoothed mean target of its category, `(sum + a * prior) / (count + a)`, one
//! per statistic (the target for regression and binary losses, each class indicator
//! for multiclass). Training rows use *ordered* statistics computed only from the
//! rows before them in a random permutation, so a row's own target never leaks
//! into its feature (Prokhorenkova et al., NeurIPS 2018). Prediction uses the
//! statistics of all training rows.
//!
//! With `combinations >= 2`, every pair of categorical features also becomes one
//! categorical feature (the pairs of codes seen in training, CatBoost's feature
//! combinations, static rather than greedy) encoded the same way: target
//! statistics of a pair capture interactions that one tree would need two splits
//! (and enough rows in both branches) to find. Pairs unseen in training get the
//! prior.

use crate::data::{CategoricalView, ColumnData, Dataset, NumericView};
use crate::encoding::OrderedTargetEncoder;
use crate::error::Result;
use crate::objective::Loss;
use crate::rng::Rng;

/// How boosting handles categorical features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatEncoding {
    /// Native categorical splits for every categorical feature.
    Native,
    /// Target statistics for every categorical feature.
    Target,
    /// Target statistics above [`AUTO_NATIVE_MAX`] categories, native splits below.
    Auto,
}

/// `Auto` keeps native splits up to this many categories.
pub const AUTO_NATIVE_MAX: u32 = 16;

/// Statistics describing each encoded feature (CatBoost's CTR types).
#[derive(Debug, Clone, PartialEq)]
pub struct StatsConfig {
    /// Weight `a` of the prior.
    pub prior_weight: f64,
    /// Priors as fractions of each statistic target's range `[min, max]`, one
    /// statistic each (CatBoost: 0, 0.5 and 1 of a 0/1 target); empty: one
    /// statistic whose prior is the target mean. Several priors tell a tree how
    /// many rows a statistic rests on: with `a = 1`, priors 0 and 1 differ by
    /// `1 / (count + 1)`.
    pub priors: Vec<f64>,
    /// Add the category frequency, `count / largest count` over all training rows
    /// (CatBoost's `Counter`; not ordered, as it does not use the target).
    pub counter: bool,
}

impl Default for StatsConfig {
    fn default() -> Self {
        Self {
            prior_weight: 1.0,
            priors: Vec::new(),
            counter: false,
        }
    }
}

/// Encoders of one categorical feature (one per statistic).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedFeature {
    /// Index of the categorical feature in the input dataset.
    pub feature: usize,
    /// One per statistic target and prior (targets outer, priors inner).
    pub encoders: Vec<OrderedTargetEncoder>,
    /// Frequency of every category (the last entry: missing / unseen).
    pub counter: Option<Vec<f64>>,
}

impl EncodedFeature {
    /// Number of columns.
    pub fn n_columns(&self) -> usize {
        self.encoders.len() + usize::from(self.counter.is_some())
    }

    /// Lookup table of every column, indexed by category code.
    pub fn tables(&self) -> Vec<Vec<f64>> {
        let mut out: Vec<Vec<f64>> = self.encoders.iter().map(|e| e.table()).collect();
        out.extend(self.counter.clone());
        out
    }
}

/// Target statistics of a combination of categorical features.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedCombination {
    /// Input categorical features, increasing.
    pub features: Vec<usize>,
    /// Their cardinalities (code `c` of feature `i` contributes `c` in radix
    /// `cardinality + 1`, the last digit being missing / unseen).
    pub cardinalities: Vec<u32>,
    /// Combined keys seen in training, sorted: the compact code of a key is its index.
    pub keys: Vec<u64>,
    pub encoders: Vec<OrderedTargetEncoder>,
    pub counter: Option<Vec<f64>>,
}

impl EncodedCombination {
    /// Number of columns.
    pub fn n_columns(&self) -> usize {
        self.encoders.len() + usize::from(self.counter.is_some())
    }

    /// Combined key of every row (`None` when the radix overflows `u64`).
    fn row_keys(views: &[CategoricalView<'_>]) -> Option<Vec<u64>> {
        let mut radix = 1u64;
        let mut keys = vec![0u64; views.first().map_or(0, |v| v.len())];
        for v in views {
            let card = u64::from(v.cardinality);
            for (i, key) in keys.iter_mut().enumerate() {
                let c = v.get(i).map_or(card, |c| u64::from(c).min(card));
                *key += c * radix;
            }
            radix = radix.checked_mul(card + 1)?;
        }
        Some(keys)
    }

    /// Compact codes of `views` (`-1` for combinations unseen in training).
    fn codes(&self, views: &[CategoricalView<'_>]) -> Vec<i32> {
        // Cardinalities are fixed by the schema, so the training radix holds.
        let keys = Self::row_keys(views).unwrap_or_default();
        keys.iter()
            .map(|k| self.keys.binary_search(k).map_or(-1, |c| c as i32))
            .collect()
    }
}

/// Owned columns of the encoded dataset (borrowed by [`TargetEncoding::dataset`]).
#[derive(Debug)]
pub struct EncodedColumns(Vec<Vec<f64>>);

/// Fitted target encoding: which features are encoded and their statistics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TargetEncoding {
    pub features: Vec<EncodedFeature>,
    pub combinations: Vec<EncodedCombination>,
}

/// Statistics targets for a loss: `y` itself, one indicator per class, or one
/// column per output of a multi-output regression.
fn statistic_targets(loss: Loss, y: &[f64]) -> Vec<Vec<f64>> {
    match loss {
        Loss::MultiSquaredError { n_outputs: k } => (0..k)
            .map(|j| y.iter().skip(j).step_by(k).copied().collect())
            .collect(),
        Loss::MultiLogLoss { n_classes } => (0..n_classes)
            .map(|c| y.iter().map(|&v| f64::from(v as usize == c)).collect())
            .collect(),
        _ => vec![y.to_vec()],
    }
}

impl TargetEncoding {
    /// Whether no feature is encoded (the dataset is used as is).
    pub fn is_empty(&self) -> bool {
        self.features.is_empty() && self.combinations.is_empty()
    }

    /// Choose the features to encode and compute the ordered training statistics.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        loss: Loss,
        mode: CatEncoding,
        stats: &StatsConfig,
        combinations: CatCombinations,
        may_interact: &dyn Fn(&[usize]) -> bool,
        seed: u64,
    ) -> Result<(Self, EncodedColumns)> {
        let mut features = Vec::new();
        let mut columns = Vec::new();
        let targets = statistic_targets(loss, y);
        let mut rng = Rng::new(seed);
        for (j, col) in ds.columns().iter().enumerate() {
            let ColumnData::Categorical(view) = col else {
                continue;
            };
            let encode = match mode {
                CatEncoding::Native => false,
                CatEncoding::Target => true,
                CatEncoding::Auto => view.cardinality > AUTO_NATIVE_MAX,
            };
            if !encode {
                continue;
            }
            // One permutation per feature, shared by its statistics.
            let perm_seed = rng.next_u64();
            let (encoders, counter) = encode_view(view, &targets, stats, perm_seed, &mut columns)?;
            features.push(EncodedFeature {
                feature: j,
                encoders,
                counter,
            });
        }
        let mut pairs = Vec::new();
        if mode != CatEncoding::Native {
            let (cats, order) = match combinations {
                CatCombinations::UpTo(m) => {
                    let cats: Vec<usize> = (0..ds.n_features())
                        .filter(|&j| matches!(ds.column(j), ColumnData::Categorical(_)))
                        .collect();
                    (cats, m)
                }
                CatCombinations::Auto => {
                    let cats: Vec<usize> = features.iter().map(|f| f.feature).collect();
                    let order = auto_combination_order(cats.len());
                    (cats, order)
                }
            };
            for subset in subsets(&cats, order) {
                if !may_interact(&subset) {
                    continue;
                }
                let views: Vec<CategoricalView<'_>> =
                    subset.iter().map(|&f| categorical(ds, f)).collect();
                let Some(row_keys) = EncodedCombination::row_keys(&views) else {
                    continue;
                };
                let mut keys = row_keys.clone();
                keys.sort_unstable();
                keys.dedup();
                let codes: Vec<i32> = row_keys
                    .iter()
                    .map(|k| keys.binary_search(k).expect("own key") as i32)
                    .collect();
                let view = CategoricalView::from_i32(&codes, keys.len() as u32);
                let perm_seed = rng.next_u64();
                let (encoders, counter) =
                    encode_view(&view, &targets, stats, perm_seed, &mut columns)?;
                pairs.push(EncodedCombination {
                    cardinalities: views.iter().map(|v| v.cardinality).collect(),
                    features: subset,
                    keys,
                    encoders,
                    counter,
                });
            }
        }
        Ok((
            Self {
                features,
                combinations: pairs,
            },
            EncodedColumns(columns),
        ))
    }

    /// Statistics of all training rows, for new data.
    pub fn transform(&self, ds: &Dataset<'_>) -> EncodedColumns {
        let mut columns = Vec::new();
        for f in &self.features {
            let view = categorical(ds, f.feature);
            for enc in &f.encoders {
                columns.push(enc.transform(&view));
            }
            if let Some(t) = &f.counter {
                columns.push(lookup(t, &view));
            }
        }
        for c in &self.combinations {
            let views: Vec<CategoricalView<'_>> =
                c.features.iter().map(|&f| categorical(ds, f)).collect();
            let codes = c.codes(&views);
            let view = CategoricalView::from_i32(&codes, c.keys.len() as u32);
            for enc in &c.encoders {
                columns.push(enc.transform(&view));
            }
            if let Some(t) = &c.counter {
                columns.push(lookup(t, &view));
            }
        }
        EncodedColumns(columns)
    }

    /// The dataset the trees see: the input's non-encoded columns, in order, then
    /// the encoded statistics.
    pub fn dataset<'a>(
        &self,
        ds: &Dataset<'a>,
        encoded: &'a EncodedColumns,
    ) -> Result<Dataset<'a>> {
        let mut out = Dataset::new();
        let is_encoded = self.encoded_mask(ds.n_features());
        for (j, col) in ds.columns().iter().enumerate() {
            if !is_encoded[j] {
                out.push(ds.names()[j].clone(), *col)?;
            }
        }
        let mut c = 0;
        let mut push = |out: &mut Dataset<'a>, base: String, n_enc: usize, counter: bool| {
            let names = (0..n_enc)
                .map(|s| format!("{base}#ts{s}"))
                .chain(counter.then(|| format!("{base}#count")));
            for name in names {
                out.push(
                    name,
                    ColumnData::Numerical(NumericView::from_f64(&encoded.0[c])),
                )?;
                c += 1;
            }
            Ok::<(), crate::error::BambooForestError>(())
        };
        for f in &self.features {
            let base = ds.names()[f.feature].clone();
            push(&mut out, base, f.encoders.len(), f.counter.is_some())?;
        }
        for comb in &self.combinations {
            let names: Vec<&str> = comb
                .features
                .iter()
                .map(|&f| ds.names()[f].as_str())
                .collect();
            push(
                &mut out,
                names.join("*"),
                comb.encoders.len(),
                comb.counter.is_some(),
            )?;
        }
        Ok(out)
    }

    fn encoded_mask(&self, n_features: usize) -> Vec<bool> {
        let mut mask = vec![false; n_features];
        for f in &self.features {
            mask[f.feature] = true;
        }
        mask
    }

    /// Input features of each column of [`Self::dataset`]: one, or several for a
    /// combination.
    pub fn column_sources(&self, n_features: usize) -> Vec<Vec<usize>> {
        let mask = self.encoded_mask(n_features);
        let mut out: Vec<Vec<usize>> = (0..n_features)
            .filter(|&j| !mask[j])
            .map(|j| vec![j])
            .collect();
        for f in &self.features {
            out.extend(std::iter::repeat_n(vec![f.feature], f.n_columns()));
        }
        for c in &self.combinations {
            out.extend(std::iter::repeat_n(c.features.clone(), c.n_columns()));
        }
        out
    }

    /// Number of columns of [`Self::dataset`].
    pub fn n_columns(&self, n_features: usize) -> usize {
        self.column_sources(n_features).len()
    }

    /// Output column of each column of [`Self::dataset`] for explanations: its input
    /// feature, or `n_features + i` for the `i`-th combination column; with
    /// [`Self::fold_columns`] to share combination columns among their features.
    pub fn explain_map(&self, n_features: usize) -> (Vec<usize>, usize) {
        let mut extra = n_features;
        let map = self
            .column_sources(n_features)
            .into_iter()
            .map(|s| {
                if s.len() == 1 {
                    s[0]
                } else {
                    extra += 1;
                    extra - 1
                }
            })
            .collect();
        (map, extra)
    }

    /// Weights `(input feature, share)` of every explanation column of
    /// [`Self::explain_map`]: combination columns are shared equally.
    pub fn fold_columns(&self, n_features: usize) -> Vec<Vec<(usize, f64)>> {
        let mut out: Vec<Vec<(usize, f64)>> = (0..n_features).map(|j| vec![(j, 1.0)]).collect();
        for s in self.column_sources(n_features) {
            if s.len() > 1 {
                let w = 1.0 / s.len() as f64;
                out.push(s.iter().map(|&f| (f, w)).collect());
            }
        }
        out
    }
}

/// Encoders (targets outer, priors inner) and frequency table of one categorical
/// view, their ordered training columns appended to `columns`.
fn encode_view(
    view: &CategoricalView<'_>,
    targets: &[Vec<f64>],
    stats: &StatsConfig,
    perm_seed: u64,
    columns: &mut Vec<Vec<f64>>,
) -> Result<(Vec<OrderedTargetEncoder>, Option<Vec<f64>>)> {
    let mut encoders = Vec::new();
    for t in targets {
        let priors: Vec<Option<f64>> = if stats.priors.is_empty() {
            vec![None]
        } else {
            let lo = t.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.0, 0.0) };
            stats
                .priors
                .iter()
                .map(|p| Some(lo + p * (hi - lo)))
                .collect()
        };
        for prior in priors {
            let mut enc = OrderedTargetEncoder::new(stats.prior_weight)?;
            columns.push(enc.fit_transform_with_prior(view, t, perm_seed, prior)?);
            encoders.push(enc);
        }
    }
    let counter = stats.counter.then(|| {
        let card = view.cardinality as usize;
        let mut counts = vec![0.0; card + 1];
        for i in 0..view.len() {
            counts[view.get(i).map_or(card, |c| (c as usize).min(card))] += 1.0;
        }
        let top = counts.iter().copied().fold(1.0, f64::max);
        let table: Vec<f64> = counts.iter().map(|c| c / top).collect();
        columns.push(lookup(&table, view));
        table
    });
    Ok((encoders, counter))
}

/// `table[code]` of every row (missing / out-of-range codes: the last entry).
fn lookup(table: &[f64], view: &CategoricalView<'_>) -> Vec<f64> {
    let last = table.len() - 1;
    (0..view.len())
        .map(|i| table[view.get(i).map_or(last, |c| (c as usize).min(last))])
        .collect()
}

/// Which categorical features are combined into one (`cat_combinations`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatCombinations {
    /// Every subset of 2 to `m` categorical features, native or encoded
    /// (`UpTo(1)`: none).
    UpTo(usize),
    /// The features encoded by target statistics only, at the largest order (at
    /// most 4) that adds at most [`AUTO_COMBINATIONS_MAX`] combinations.
    /// Native features are split on directly, so a tree already finds their
    /// interactions; an encoded feature is one statistic, which loses them.
    Auto,
}

/// Most combinations `CatCombinations::Auto` adds.
pub const AUTO_COMBINATIONS_MAX: usize = 256;

/// Largest order (at most 4) whose subsets of `n` features stay within
/// [`AUTO_COMBINATIONS_MAX`]; 1 (none) when even pairs exceed it.
fn auto_combination_order(n: usize) -> usize {
    let choose = |k: usize| (0..k).fold(1usize, |acc, i| acc * (n - i) / (i + 1));
    let mut total = 0;
    let mut order = 1;
    for k in 2..=4.min(n) {
        total += choose(k);
        if total > AUTO_COMBINATIONS_MAX {
            break;
        }
        order = k;
    }
    order
}

/// Subsets of `items` with 2 to `max_size` elements, by size then lexicographically.
fn subsets(items: &[usize], max_size: usize) -> Vec<Vec<usize>> {
    fn extend(items: &[usize], size: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == size {
            out.push(cur.clone());
            return;
        }
        for (i, &x) in items.iter().enumerate() {
            cur.push(x);
            extend(&items[i + 1..], size, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    for size in 2..=max_size.min(items.len()) {
        extend(items, size, &mut Vec::new(), &mut out);
    }
    out
}

/// Categorical view of column `f` (empty when it is numerical, which the schema
/// check rules out).
fn categorical<'a>(ds: &Dataset<'a>, f: usize) -> CategoricalView<'a> {
    match ds.column(f) {
        ColumnData::Categorical(v) => *v,
        ColumnData::Numerical(_) => CategoricalView::from_i32(&[], 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::NumericView;

    #[test]
    fn auto_encodes_only_high_cardinality_and_keeps_column_order() {
        let n: usize = 200;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let low: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
        let high: Vec<i32> = (0..n).map(|i| (i % 50) as i32).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 50 < 10)).collect();
        let mut ds = Dataset::new();
        ds.push(
            "high",
            ColumnData::Categorical(CategoricalView::from_i32(&high, 50)),
        )
        .unwrap();
        ds.push("x", ColumnData::Numerical(NumericView::from_f64(&x)))
            .unwrap();
        ds.push(
            "low",
            ColumnData::Categorical(CategoricalView::from_i32(&low, 3)),
        )
        .unwrap();
        let (enc, cols) = TargetEncoding::fit(
            &ds,
            &y,
            Loss::BinaryLogLoss,
            CatEncoding::Auto,
            &StatsConfig::default(),
            CatCombinations::UpTo(1),
            &|_| true,
            0,
        )
        .unwrap();
        assert_eq!(enc.features.len(), 1);
        assert_eq!(enc.features[0].feature, 0);
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.names(), ["x", "low", "high#ts0"]);
        assert_eq!(enc.column_sources(3), vec![vec![1], vec![2], vec![0]]);
        // Ordered statistics never use the row's own target: the first row of each
        // category in the permutation gets exactly the prior.
        let prior = y.iter().sum::<f64>() / n as f64;
        let n_prior = cols.0[0]
            .iter()
            .filter(|&&v| (v - prior).abs() < 1e-12)
            .count();
        assert_eq!(n_prior, 50);
        // Prediction-time statistics use all rows: category 0 has y = 1 four times.
        let full = enc.transform(&ds);
        assert!((full.0[0][0] - (4.0 + prior) / 5.0).abs() < 1e-12);
    }

    #[test]
    fn multiclass_gets_one_statistic_per_class() {
        let codes: Vec<i32> = (0..90).map(|i| i % 30).collect();
        let y: Vec<f64> = (0..90).map(|i| (i % 3) as f64).collect();
        let mut ds = Dataset::new();
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 30)),
        )
        .unwrap();
        let loss = Loss::MultiLogLoss { n_classes: 3 };
        let (enc, cols) = TargetEncoding::fit(
            &ds,
            &y,
            loss,
            CatEncoding::Target,
            &StatsConfig::default(),
            CatCombinations::UpTo(1),
            &|_| true,
            0,
        )
        .unwrap();
        assert_eq!(enc.features[0].encoders.len(), 3);
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.n_features(), 3);
    }

    #[test]
    fn auto_combinations_join_the_encoded_features_only() {
        // Orders that stay within AUTO_COMBINATIONS_MAX subsets.
        let orders: Vec<usize> = [0, 1, 2, 9, 10, 11, 19, 23, 24]
            .map(auto_combination_order)
            .into();
        assert_eq!(orders, [1, 1, 2, 4, 3, 3, 2, 2, 1]);
        // Two features of 20 categories are encoded and combined; the native
        // one (3 categories) is left out of the combination.
        let n: usize = 400;
        let a: Vec<i32> = (0..n).map(|i| (i % 20) as i32).collect();
        let b: Vec<i32> = (0..n).map(|i| (i / 20 % 20) as i32).collect();
        let c: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from((a[i] + b[i]) % 2 == 0)).collect();
        let mut ds = Dataset::new();
        for (name, codes, card) in [("a", &a, 20), ("b", &b, 20), ("c", &c, 3)] {
            let view = CategoricalView::from_i32(codes, card);
            ds.push(name, ColumnData::Categorical(view)).unwrap();
        }
        let fit = |combinations| {
            let stats = StatsConfig::default();
            let loss = Loss::BinaryLogLoss;
            TargetEncoding::fit(
                &ds,
                &y,
                loss,
                CatEncoding::Auto,
                &stats,
                combinations,
                &|_| true,
                0,
            )
            .unwrap()
            .0
        };
        let auto = fit(CatCombinations::Auto);
        assert_eq!(auto.features.len(), 2);
        let joined: Vec<&[usize]> = auto.combinations.iter().map(|c| &c.features[..]).collect();
        assert_eq!(joined, [&[0, 1][..]]);
        // An integer combines every categorical feature, native ones included.
        assert_eq!(fit(CatCombinations::UpTo(2)).combinations.len(), 3);
        assert!(fit(CatCombinations::UpTo(1)).combinations.is_empty());
    }

    #[test]
    fn pairs_get_their_own_statistics_and_unseen_pairs_the_prior() {
        // y depends on the pair only: each feature alone carries no signal.
        let n: usize = 400;
        let a: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
        let b: Vec<i32> = (0..n).map(|i| (i / 4 % 5) as i32).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from((a[i] + b[i]) % 2 == 0)).collect();
        let mut ds = Dataset::new();
        ds.push(
            "a",
            ColumnData::Categorical(CategoricalView::from_i32(&a, 4)),
        )
        .unwrap();
        ds.push(
            "b",
            ColumnData::Categorical(CategoricalView::from_i32(&b, 5)),
        )
        .unwrap();
        let loss = Loss::BinaryLogLoss;
        let (enc, cols) = TargetEncoding::fit(
            &ds,
            &y,
            loss,
            CatEncoding::Auto,
            &StatsConfig::default(),
            CatCombinations::UpTo(2),
            &|_| true,
            0,
        )
        .unwrap();
        assert!(enc.features.is_empty());
        assert_eq!(enc.combinations.len(), 1);
        assert_eq!(enc.combinations[0].keys.len(), 20);
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.names(), ["a", "b", "a*b#ts0"]);
        assert_eq!(enc.column_sources(2), vec![vec![0], vec![1], vec![0, 1]]);
        assert_eq!(enc.explain_map(2), (vec![0, 1, 2], 3));
        // Full statistics separate the pairs: (20 rows of y = 1 + 0.5) / 21.
        let full = enc.transform(&ds);
        let hi = (20.0 + 0.5) / 21.0;
        for i in 0..n {
            let want = if y[i] == 1.0 { hi } else { 1.0 - hi };
            assert!((full.0[0][i] - want).abs() < 1e-12);
        }
        // A pair never seen in training (and a missing code) gets the prior.
        let (na, nb) = ([3, -1], [0, 2]);
        let mut new = Dataset::new();
        new.push(
            "a",
            ColumnData::Categorical(CategoricalView::from_i32(&na, 4)),
        )
        .unwrap();
        new.push(
            "b",
            ColumnData::Categorical(CategoricalView::from_i32(&nb, 5)),
        )
        .unwrap();
        let seen = enc.transform(&new).0[0][0];
        assert!((seen - (1.0 - hi)).abs() < 1e-12);
        assert!((enc.transform(&new).0[0][1] - 0.5).abs() < 1e-12);
        // Interaction constraints that keep a and b apart forbid the pair.
        let (none, _) = TargetEncoding::fit(
            &ds,
            &y,
            loss,
            CatEncoding::Auto,
            &StatsConfig::default(),
            CatCombinations::UpTo(2),
            &|_| false,
            0,
        )
        .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn catboost_statistics_and_subsets() {
        assert_eq!(
            subsets(&[0, 2, 5], 3),
            vec![vec![0, 2], vec![0, 5], vec![2, 5], vec![0, 2, 5]]
        );
        // Three rows of category 0 (y = 1, 1, 0), one of category 1 (y = 0).
        let codes = [0, 0, 0, 1];
        let y = [1.0, 1.0, 0.0, 0.0];
        let mut ds = Dataset::new();
        ds.push(
            "c",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 2)),
        )
        .unwrap();
        let stats = StatsConfig {
            prior_weight: 1.0,
            priors: vec![0.0, 0.5, 1.0],
            counter: true,
        };
        let loss = Loss::BinaryLogLoss;
        let (enc, cols) = TargetEncoding::fit(
            &ds,
            &y,
            loss,
            CatEncoding::Target,
            &stats,
            CatCombinations::UpTo(1),
            &|_| true,
            0,
        )
        .unwrap();
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.names(), ["c#ts0", "c#ts1", "c#ts2", "c#count"]);
        let f = &enc.features[0];
        assert_eq!(f.n_columns(), 4);
        // (sum + prior) / (count + 1) for category 0, then its frequency 3 / 3.
        let full = enc.transform(&ds);
        let want = [2.0 / 4.0, 2.5 / 4.0, 3.0 / 4.0, 1.0];
        for (col, w) in full.0.iter().zip(want) {
            assert!((col[0] - w).abs() < 1e-12);
        }
        // Category 1 is a third as frequent; unseen categories get the missing slot.
        assert!((full.0[3][3] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(f.tables()[3], vec![1.0, 1.0 / 3.0, 0.0]);
        // The frequency column is not ordered: training rows see the full counts.
        assert_eq!(cols.0[3], full.0[3]);
    }
}
