//! Target-statistics encoding of categorical features for boosting (CatBoost-style).
//!
//! A categorical feature with many categories is replaced by numerical features:
//! the smoothed mean target of its category, `(sum + a * prior) / (count + a)`, one
//! per statistic (the target for regression and binary losses, each class indicator
//! for multiclass). Training rows use *ordered* statistics computed only from the
//! rows before them in a random permutation, so a row's own target never leaks
//! into its feature (Prokhorenkova et al., NeurIPS 2018). Prediction uses the
//! statistics of all training rows.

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

/// Encoders of one categorical feature (one per statistic).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedFeature {
    /// Index of the categorical feature in the input dataset.
    pub feature: usize,
    pub encoders: Vec<OrderedTargetEncoder>,
}

/// Owned columns of the encoded dataset (borrowed by [`TargetEncoding::dataset`]).
#[derive(Debug)]
pub struct EncodedColumns(Vec<Vec<f64>>);

/// Fitted target encoding: which features are encoded and their statistics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TargetEncoding {
    pub features: Vec<EncodedFeature>,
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
        self.features.is_empty()
    }

    /// Choose the features to encode and compute the ordered training statistics.
    pub fn fit(
        ds: &Dataset<'_>,
        y: &[f64],
        loss: Loss,
        mode: CatEncoding,
        prior_weight: f64,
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
            let mut encoders = Vec::with_capacity(targets.len());
            for t in &targets {
                let mut enc = OrderedTargetEncoder::new(prior_weight)?;
                columns.push(enc.fit_transform(view, t, perm_seed)?);
                encoders.push(enc);
            }
            features.push(EncodedFeature {
                feature: j,
                encoders,
            });
        }
        Ok((Self { features }, EncodedColumns(columns)))
    }

    /// Statistics of all training rows, for new data.
    pub fn transform(&self, ds: &Dataset<'_>) -> EncodedColumns {
        let mut columns = Vec::new();
        for f in &self.features {
            let view = match ds.column(f.feature) {
                ColumnData::Categorical(v) => *v,
                // The schema check guarantees a categorical column; stay total anyway.
                ColumnData::Numerical(_) => CategoricalView::from_i32(&[], 0),
            };
            for enc in &f.encoders {
                columns.push(enc.transform(&view));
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
        for f in &self.features {
            for s in 0..f.encoders.len() {
                let name = format!("{}#ts{s}", ds.names()[f.feature]);
                out.push(
                    name,
                    ColumnData::Numerical(NumericView::from_f64(&encoded.0[c])),
                )?;
                c += 1;
            }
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

    /// Input feature of each column of [`Self::dataset`].
    pub fn source_features(&self, n_features: usize) -> Vec<usize> {
        let mask = self.encoded_mask(n_features);
        let mut out: Vec<usize> = (0..n_features).filter(|&j| !mask[j]).collect();
        for f in &self.features {
            out.extend(std::iter::repeat_n(f.feature, f.encoders.len()));
        }
        out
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
        let (enc, cols) =
            TargetEncoding::fit(&ds, &y, Loss::BinaryLogLoss, CatEncoding::Auto, 1.0, 0).unwrap();
        assert_eq!(enc.features.len(), 1);
        assert_eq!(enc.features[0].feature, 0);
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.names(), ["x", "low", "high#ts0"]);
        assert_eq!(enc.source_features(3), vec![1, 2, 0]);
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
        let (enc, cols) = TargetEncoding::fit(&ds, &y, loss, CatEncoding::Target, 1.0, 0).unwrap();
        assert_eq!(enc.features[0].encoders.len(), 3);
        let t = enc.dataset(&ds, &cols).unwrap();
        assert_eq!(t.n_features(), 3);
    }
}
