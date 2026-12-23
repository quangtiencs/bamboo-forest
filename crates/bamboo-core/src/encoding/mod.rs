//! Standalone categorical encoders.
//!
//! Trees handle categorical features natively (gradient-sorted partitions, see
//! `tree::split`). These encoders are additional building blocks, e.g. for
//! high-cardinality features:
//!
//! * [`OrderedTargetEncoder`] — CatBoost's ordered target statistics
//!   (Prokhorenkova et al. 2018): each training row is encoded using only the rows
//!   that precede it in a random permutation, which avoids target leakage.
//! * [`frequency_encode`] — relative category frequencies.

use crate::data::CategoricalView;
use crate::error::{Result, ensure_data, ensure_param};
use crate::rng::Rng;

/// Ordered target statistics encoder for one categorical feature.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderedTargetEncoder {
    /// Smoothing weight of the prior.
    pub prior_weight: f64,
    /// Prior (target mean when fitted).
    pub prior: f64,
    /// Per-category target sums; the last slot is the missing / unseen category.
    pub sums: Vec<f64>,
    /// Per-category counts, same layout as `sums`.
    pub counts: Vec<f64>,
}

impl OrderedTargetEncoder {
    /// New encoder with prior weight `a` (CatBoost default 1).
    pub fn new(prior_weight: f64) -> Result<Self> {
        ensure_param!(prior_weight > 0.0, "prior_weight must be > 0");
        Ok(Self {
            prior_weight,
            prior: 0.0,
            sums: Vec::new(),
            counts: Vec::new(),
        })
    }

    /// Fit on `(codes, y)` and return leakage-free training encodings.
    pub fn fit_transform(
        &mut self,
        codes: &CategoricalView<'_>,
        y: &[f64],
        seed: u64,
    ) -> Result<Vec<f64>> {
        self.fit_transform_with_prior(codes, y, seed, None)
    }

    /// [`Self::fit_transform`] with a given prior (`None`: the target mean).
    pub fn fit_transform_with_prior(
        &mut self,
        codes: &CategoricalView<'_>,
        y: &[f64],
        seed: u64,
        prior: Option<f64>,
    ) -> Result<Vec<f64>> {
        let n = codes.len();
        ensure_data!(y.len() == n, "target length mismatch");
        let card = codes.cardinality as usize;
        self.prior = prior.unwrap_or_else(|| y.iter().sum::<f64>() / n.max(1) as f64);
        self.sums = vec![0.0; card + 1];
        self.counts = vec![0.0; card + 1];
        let mut perm: Vec<usize> = (0..n).collect();
        Rng::new(seed).shuffle(&mut perm);
        let mut out = vec![0.0; n];
        let a = self.prior_weight;
        for &i in &perm {
            let c = codes.get(i).map_or(card, |c| c as usize);
            out[i] = (self.sums[c] + a * self.prior) / (self.counts[c] + a);
            self.sums[c] += y[i];
            self.counts[c] += 1.0;
        }
        Ok(out)
    }

    /// Encoding of every category (the last entry: missing / unseen).
    pub fn table(&self) -> Vec<f64> {
        let a = self.prior_weight;
        self.sums
            .iter()
            .zip(&self.counts)
            .map(|(s, c)| (s + a * self.prior) / (c + a))
            .collect()
    }

    /// Encode new data with the full training statistics.
    pub fn transform(&self, codes: &CategoricalView<'_>) -> Vec<f64> {
        let card = self.sums.len().saturating_sub(1);
        let a = self.prior_weight;
        (0..codes.len())
            .map(|i| {
                let c = codes.get(i).map_or(card, |c| (c as usize).min(card));
                (self.sums[c] + a * self.prior) / (self.counts[c] + a)
            })
            .collect()
    }
}

/// Relative frequency of each row's category (missing rows get the missing frequency).
pub fn frequency_encode(codes: &CategoricalView<'_>) -> Vec<f64> {
    let n = codes.len();
    let card = codes.cardinality as usize;
    let mut counts = vec![0.0; card + 1];
    for i in 0..n {
        counts[codes.get(i).map_or(card, |c| c as usize)] += 1.0;
    }
    (0..n)
        .map(|i| counts[codes.get(i).map_or(card, |c| c as usize)] / n as f64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_occurrence_gets_prior() {
        let codes = [0, 0, 0, 1];
        let view = CategoricalView::from_i32(&codes, 2);
        let y = [1.0, 1.0, 1.0, 0.0];
        let mut enc = OrderedTargetEncoder::new(1.0).unwrap();
        let tr = enc.fit_transform(&view, &y, 0).unwrap();
        // The row of category 1 is the first (and only) one: prior only.
        assert!((tr[3] - 0.75).abs() < 1e-12);
        let te = enc.transform(&view);
        assert!((te[0] - (3.0 + 0.75) / 4.0).abs() < 1e-12);
    }
}
