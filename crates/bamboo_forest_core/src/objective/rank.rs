//! Learning-to-rank losses: gradients of losses defined over the rows of a
//! query (a *group*), never across groups.
//!
//! A ranking loss sees the scores of every row of a group at once, so the
//! gradients are computed group by group ([`RankLoss::gradients`]); each group
//! draws its random numbers from its own key (the smallest number of its rows),
//! so results depend neither on the number of threads nor on where the group
//! lives in a distributed fit.
//!
//! Objectives (references in `docs/algorithms/ranking.rst`):
//!
//! * pairwise logistic loss (RankNet, Burges et al. 2005);
//! * LambdaMART (Burges 2010): pairwise logistic loss whose pairs are weighted
//!   by the change of NDCG or MAP when the two rows swap places;
//! * XE-NDCG (Bruch et al. 2019): cross-entropy between the softmax of the
//!   scores and a randomised distribution of the gains;
//! * YetiRank (Gulin et al. 2011): pairwise logistic loss on neighbours of
//!   randomly perturbed rankings, with weights decaying down the list, and its
//!   generalisation to NDCG / MAP weights (YetiLoss, Lyzhin et al. 2023);
//! * query RMSE and query softmax: squared error up to a shift per group, and
//!   cross-entropy of the softmax of the scores within each group.

use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::parallel;
use crate::rng::Rng;

/// Rows grouped by query.
#[derive(Debug, Clone, PartialEq)]
pub struct Groups {
    /// Rows of group `g`: `rows[offsets[g]..offsets[g + 1]]`, in input order.
    offsets: Vec<usize>,
    rows: Vec<u32>,
    /// Key of each group: the smallest number of its rows. Seeds its draws.
    keys: Vec<u64>,
    /// Weight of each group (`None`: 1).
    weights: Option<Vec<f64>>,
}

impl Groups {
    /// Group rows by their group ids (`ids[i]` for row `i`, in any order).
    /// `row_keys` numbers the rows (their positions when `None`): rows of a
    /// group are ordered by number and a group's key is its smallest number, so
    /// neither depends on where the rows are stored. Sample weights are per
    /// group: the rows of a group must share their weight.
    pub fn new(
        ids: &[u64],
        row_keys: Option<&[u64]>,
        sample_weight: Option<&[f64]>,
    ) -> Result<Self> {
        let n = ids.len();
        ensure_data!(
            u32::try_from(n).is_ok(),
            "ranking supports at most 2^32 rows per worker"
        );
        if let Some(k) = row_keys {
            ensure_data!(k.len() == n, "{} row numbers for {n} rows", k.len());
        }
        let key = |r: u32| row_keys.map_or(u64::from(r), |k| k[r as usize]);
        let mut rows: Vec<u32> = (0..n as u32).collect();
        rows.sort_unstable_by_key(|&r| (ids[r as usize], key(r), r));
        let mut offsets = Vec::with_capacity(n.min(1 << 20) + 1);
        offsets.push(0);
        for i in 1..n {
            if ids[rows[i] as usize] != ids[rows[i - 1] as usize] {
                offsets.push(i);
            }
        }
        if n > 0 {
            offsets.push(n);
        }
        let n_groups = offsets.len() - 1;
        let keys: Vec<u64> = (0..n_groups).map(|g| key(rows[offsets[g]])).collect();
        let weights = match sample_weight {
            None => None,
            Some(w) => {
                ensure_data!(
                    w.len() == n,
                    "sample_weight has {} values for {n} rows",
                    w.len()
                );
                let mut out = Vec::with_capacity(n_groups);
                for g in 0..n_groups {
                    let rs = &rows[offsets[g]..offsets[g + 1]];
                    let first = w[rs[0] as usize];
                    ensure_data!(
                        rs.iter().all(|&r| w[r as usize] == first),
                        "ranking weights are per group: the rows of group {} have different \
                         sample weights",
                        ids[rs[0] as usize]
                    );
                    out.push(first);
                }
                Some(out)
            }
        };
        Ok(Self {
            offsets,
            rows,
            keys,
            weights,
        })
    }

    /// Number of groups.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether there is no group.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// Rows of group `g`, in input order.
    pub fn rows(&self, g: usize) -> &[u32] {
        &self.rows[self.offsets[g]..self.offsets[g + 1]]
    }

    /// Weight of group `g`.
    pub fn weight(&self, g: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |w| w[g])
    }

    /// Key of group `g` (smallest number of its rows).
    pub fn key(&self, g: usize) -> u64 {
        self.keys[g]
    }

    /// Consecutive ranges of groups holding about `rows` rows each.
    fn blocks(&self, rows: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut start = 0;
        for g in 0..self.len() {
            if self.offsets[g + 1] - self.offsets[start] >= rows {
                out.push((start, g + 1));
                start = g + 1;
            }
        }
        if start < self.len() {
            out.push((start, self.len()));
        }
        out
    }
}

/// How a ranking loss treats a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankObjective {
    /// Pairwise logistic loss over every pair of rows with different labels.
    Pairwise,
    /// LambdaMART: pairwise logistic loss weighted by `|Δ metric|`.
    LambdaRank,
    /// Cross-entropy between softmax scores and randomised gains (XE-NDCG).
    XeNdcg,
    /// Pairwise logistic loss on neighbours of randomly perturbed rankings.
    YetiRank,
    /// Squared error up to a shift per group.
    QueryRmse,
    /// Cross-entropy of the softmax of the scores within each group.
    QuerySoftmax,
}

/// The ranking metric that weights pairs (LambdaMART, YetiRank).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairMetric {
    /// YetiRank's own weights: label difference times `decay^position`.
    Classic,
    /// Change of NDCG.
    Ndcg,
    /// Change of average precision (relevant: label > 0).
    Map,
}

/// A ranking loss and its settings (identity link; raw scores rank rows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankLoss {
    pub objective: RankObjective,
    pub metric: PairMetric,
    /// Pairs need a row in the top `top_k` of the current ranking (LambdaMART,
    /// pairwise); NDCG / MAP truncation of YetiRank's weights. `None`: all.
    pub top_k: Option<usize>,
    /// Instead of every pair: this many random partners with a different
    /// label per row (pairwise, LambdaMART).
    pub pairs_per_sample: Option<usize>,
    /// Scale of the score difference in the pair sigmoid (softmax temperature
    /// of the query softmax).
    pub sigma: f64,
    /// Gains `2^label - 1` (else the label itself).
    pub exp_gain: bool,
    /// LambdaMART: scale a group's gradients by `log2(1 + Λ) / Λ`, `Λ` the sum
    /// of its pair gradients (groups with many pairs do not dominate).
    pub normalize: bool,
    /// LambdaMART: divide pair weights by `0.01 + |score difference|`.
    pub score_normalize: bool,
    /// YetiRank: perturbed rankings per group and iteration.
    pub permutations: usize,
    /// YetiRank: weight decay per position down the ranking.
    pub decay: f64,
    /// YetiRank with NDCG / MAP weights: pairs of rows at most this many
    /// positions apart.
    pub neighbors: usize,
}

impl RankLoss {
    /// Default settings of an objective.
    pub fn new(objective: RankObjective) -> Self {
        Self {
            objective,
            metric: match objective {
                RankObjective::YetiRank => PairMetric::Classic,
                _ => PairMetric::Ndcg,
            },
            top_k: None,
            pairs_per_sample: None,
            sigma: 1.0,
            exp_gain: true,
            normalize: true,
            score_normalize: true,
            permutations: 10,
            decay: 0.85,
            neighbors: 1,
        }
    }

    /// Parse a loss name; `None` when the name is not a ranking loss.
    pub fn parse(name: &str) -> Option<Self> {
        let (objective, metric) = match name {
            "pairwise" | "pair_logit" | "ranknet" | "rank:pairwise" => {
                (RankObjective::Pairwise, None)
            }
            "lambdarank" | "lambdamart" | "rank:ndcg" => (RankObjective::LambdaRank, None),
            "rank:map" => (RankObjective::LambdaRank, Some(PairMetric::Map)),
            "xendcg" | "xe_ndcg" | "rank_xendcg" => (RankObjective::XeNdcg, None),
            "yetirank" | "yeti_rank" => (RankObjective::YetiRank, None),
            "query_rmse" => (RankObjective::QueryRmse, None),
            "query_softmax" => (RankObjective::QuerySoftmax, None),
            _ => return None,
        };
        let mut out = Self::new(objective);
        if let Some(m) = metric {
            out.metric = m;
        }
        Some(out)
    }

    /// Canonical name of the objective.
    pub fn name(&self) -> &'static str {
        match self.objective {
            RankObjective::Pairwise => "pairwise",
            RankObjective::LambdaRank => "lambdarank",
            RankObjective::XeNdcg => "xendcg",
            RankObjective::YetiRank => "yetirank",
            RankObjective::QueryRmse => "query_rmse",
            RankObjective::QuerySoftmax => "query_softmax",
        }
    }

    /// Check the settings.
    pub fn validate_params(&self) -> Result<()> {
        ensure_param!(
            self.sigma > 0.0 && self.sigma.is_finite(),
            "rank_sigma must be > 0"
        );
        ensure_param!(self.top_k != Some(0), "rank_top_k must be >= 1");
        ensure_param!(
            self.pairs_per_sample != Some(0),
            "rank_pairs_per_sample must be >= 1"
        );
        ensure_param!(self.permutations >= 1, "rank_permutations must be >= 1");
        ensure_param!(
            self.decay > 0.0 && self.decay <= 1.0,
            "rank_decay must be in (0, 1]"
        );
        ensure_param!(self.neighbors >= 1, "rank_neighbors must be >= 1");
        match self.objective {
            RankObjective::LambdaRank => ensure_param!(
                self.metric != PairMetric::Classic,
                "rank_metric='classic' is only for loss='yetirank'"
            ),
            RankObjective::YetiRank => {}
            _ => ensure_param!(
                self.metric == PairMetric::Ndcg,
                "rank_metric is only used by loss='lambdarank' and loss='yetirank'"
            ),
        }
        ensure_param!(
            self.pairs_per_sample.is_none()
                || matches!(
                    self.objective,
                    RankObjective::Pairwise | RankObjective::LambdaRank
                ),
            "rank_pairs_per_sample is only used by loss='pairwise' and loss='lambdarank'"
        );
        ensure_param!(
            self.pairs_per_sample.is_none() || self.top_k.is_none(),
            "rank_pairs_per_sample and rank_top_k are two ways of choosing pairs: set one"
        );
        Ok(())
    }

    /// Check the labels.
    pub fn validate(&self, y: &[f64]) -> Result<()> {
        self.validate_params()?;
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        let gains = matches!(
            self.objective,
            RankObjective::LambdaRank | RankObjective::XeNdcg | RankObjective::QuerySoftmax
        ) || self.metric != PairMetric::Classic;
        if gains {
            ensure_data!(
                y.iter().all(|&v| v >= 0.0),
                "loss '{}' needs relevance labels >= 0",
                self.name()
            );
        }
        if (self.exp_gain && self.metric == PairMetric::Ndcg && gains)
            || self.objective == RankObjective::XeNdcg
        {
            ensure_data!(
                y.iter().all(|&v| v <= 31.0),
                "exponential gains 2^label - 1 need labels <= 31 (set rank_exp_gain=False \
                 for larger relevance scores)"
            );
        }
        Ok(())
    }

    /// Gradients and hessians of every row (`grad` / `hess` have one value per
    /// row of `groups`). `seed` drives the random draws of this iteration;
    /// each group mixes in its key.
    pub fn gradients(
        &self,
        groups: &Groups,
        y: &[f64],
        raw: &[f64],
        seed: u64,
        grad: &mut [f64],
        hess: &mut [f64],
        threads: usize,
    ) {
        let blocks = groups.blocks(4096);
        let threads = if groups.n_rows() >= 16_384 {
            threads
        } else {
            1
        };
        let parts = parallel::map_indexed(blocks.len(), threads, |b| {
            let (g0, g1) = blocks[b];
            let start = groups.offsets[g0];
            let len = groups.offsets[g1] - start;
            let (mut gb, mut hb) = (vec![0.0; len], vec![0.0; len]);
            let mut s = Scratch::default();
            for g in g0..g1 {
                let rows = groups.rows(g);
                s.y.clear();
                s.y.extend(rows.iter().map(|&r| y[r as usize]));
                s.f.clear();
                s.f.extend(rows.iter().map(|&r| raw[r as usize]));
                let (a, e) = (groups.offsets[g] - start, groups.offsets[g + 1] - start);
                let mut rng = Rng::new(seed ^ groups.key(g).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let (y, f) = (std::mem::take(&mut s.y), std::mem::take(&mut s.f));
                self.group_gradients(&y, &f, &mut rng, &mut s, &mut gb[a..e], &mut hb[a..e]);
                (s.y, s.f) = (y, f);
                let w = groups.weight(g);
                if w != 1.0 {
                    gb[a..e].iter_mut().for_each(|v| *v *= w);
                    hb[a..e].iter_mut().for_each(|v| *v *= w);
                }
            }
            (gb, hb)
        });
        for (&(g0, g1), (gb, hb)) in blocks.iter().zip(parts) {
            let rows = &groups.rows[groups.offsets[g0]..groups.offsets[g1]];
            for (j, &r) in rows.iter().enumerate() {
                grad[r as usize] = gb[j];
                hess[r as usize] = hb[j];
            }
        }
    }

    /// Gradients of one group with labels `y` and scores `f` (zeroed first).
    fn group_gradients(
        &self,
        y: &[f64],
        f: &[f64],
        rng: &mut Rng,
        s: &mut Scratch,
        g: &mut [f64],
        h: &mut [f64],
    ) {
        g.iter_mut().for_each(|v| *v = 0.0);
        h.iter_mut().for_each(|v| *v = 0.0);
        if y.len() < 2 {
            return;
        }
        match self.objective {
            RankObjective::Pairwise | RankObjective::LambdaRank => self.lambdas(y, f, rng, s, g, h),
            RankObjective::YetiRank => self.yeti(y, f, rng, s, g, h),
            RankObjective::XeNdcg => xe_ndcg(y, f, rng, g, h),
            RankObjective::QueryRmse => {
                let m = y.len() as f64;
                let mean = y.iter().zip(f).map(|(a, b)| b - a).sum::<f64>() / m;
                for i in 0..y.len() {
                    g[i] = f[i] - y[i] - mean;
                    h[i] = 1.0;
                }
            }
            RankObjective::QuerySoftmax => {
                let beta = self.sigma;
                let total: f64 = y.iter().sum();
                if total <= 0.0 {
                    return;
                }
                let top = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = f.iter().map(|v| (beta * (v - top)).exp()).collect();
                let z: f64 = e.iter().sum();
                for i in 0..y.len() {
                    let p = e[i] / z;
                    g[i] = beta * (total * p - y[i]);
                    h[i] = (beta * beta * total * p * (1.0 - p)).max(1e-16);
                }
            }
        }
    }

    /// Pairwise / LambdaMART gradients.
    fn lambdas(
        &self,
        y: &[f64],
        f: &[f64],
        rng: &mut Rng,
        s: &mut Scratch,
        g: &mut [f64],
        h: &mut [f64],
    ) {
        let m = y.len();
        let lambda = self.objective == RankObjective::LambdaRank;
        let metric = if lambda {
            self.metric
        } else {
            PairMetric::Classic
        };
        // Current ranking: scores descending, ties in input order.
        sort_desc(f, None, &mut s.order);
        s.pos.resize(m, 0);
        for (p, &i) in s.order.iter().enumerate() {
            s.pos[i] = p;
        }
        let ctx = match metric {
            PairMetric::Ndcg => {
                match MetricContext::ndcg(y, self.exp_gain, self.top_k, &mut s.gains) {
                    Some(c) => c,
                    None => return,
                }
            }
            PairMetric::Map => match MetricContext::map(y, &s.order, &mut s.prefix) {
                Some(c) => c,
                None => return,
            },
            PairMetric::Classic => MetricContext::None,
        };
        let differ = |i: usize, j: usize| match metric {
            PairMetric::Map => (y[i] > 0.0) != (y[j] > 0.0),
            _ => y[i] != y[j],
        };
        let spread = f[s.order[0]] != f[s.order[m - 1]];
        let mut sum_lambda = 0.0;
        let mut pair = |i: usize, j: usize, g: &mut [f64], h: &mut [f64]| {
            let (hi, lo) = if y[i] > y[j] { (i, j) } else { (j, i) };
            let delta = f[hi] - f[lo];
            let mut w = ctx.delta(&s.gains, &s.prefix, &s.order, s.pos[hi], s.pos[lo], y);
            if lambda && self.score_normalize && spread {
                w /= 0.01 + delta.abs();
            }
            if w == 0.0 {
                return;
            }
            let p = 1.0 / (1.0 + (self.sigma * delta).min(700.0).exp());
            let lam = self.sigma * w * p;
            let hs = self.sigma * self.sigma * w * p * (1.0 - p);
            g[hi] -= lam;
            g[lo] += lam;
            h[hi] += hs;
            h[lo] += hs;
            sum_lambda += 2.0 * lam;
        };
        if let Some(n_pairs) = self.pairs_per_sample {
            // Random partners with a different label: rows sorted by label,
            // partners drawn outside the row's run of equal labels.
            s.by_label.clear();
            s.by_label.extend(0..m);
            s.by_label.sort_by(|&a, &b| {
                let (ka, kb) = if metric == PairMetric::Map {
                    (f64::from(y[a] > 0.0), f64::from(y[b] > 0.0))
                } else {
                    (y[a], y[b])
                };
                ka.total_cmp(&kb)
            });
            let mut lo = 0;
            while lo < m {
                let mut hi = lo + 1;
                while hi < m && !differ(s.by_label[lo], s.by_label[hi]) {
                    hi += 1;
                }
                let others = m - (hi - lo);
                if others > 0 {
                    for t in lo..hi {
                        let i = s.by_label[t];
                        for _ in 0..n_pairs {
                            let u = rng.below(others);
                            let j = s.by_label[if u < lo { u } else { u + hi - lo }];
                            pair(i, j, g, h);
                        }
                    }
                }
                lo = hi;
            }
        } else {
            let top = self.top_k.unwrap_or(m).min(m);
            for a in 0..top {
                for b in a + 1..m {
                    let (i, j) = (s.order[a], s.order[b]);
                    if differ(i, j) {
                        pair(i, j, g, h);
                    }
                }
            }
        }
        if lambda && self.normalize && sum_lambda > 0.0 {
            let factor = (1.0 + sum_lambda).log2() / sum_lambda;
            g.iter_mut().for_each(|v| *v *= factor);
            h.iter_mut().for_each(|v| *v *= factor);
        }
    }

    /// YetiRank gradients: neighbours of `permutations` rankings of the scores
    /// plus logistic noise, pairwise logistic loss on the actual scores.
    fn yeti(
        &self,
        y: &[f64],
        f: &[f64],
        rng: &mut Rng,
        s: &mut Scratch,
        g: &mut [f64],
        h: &mut [f64],
    ) {
        let m = y.len();
        let ctx = match self.metric {
            PairMetric::Ndcg => {
                match MetricContext::ndcg(y, self.exp_gain, self.top_k, &mut s.gains) {
                    Some(c) => c,
                    None => return,
                }
            }
            PairMetric::Map if !y.iter().any(|&v| v > 0.0) => return,
            _ => MetricContext::None,
        };
        let neighbors = match self.metric {
            PairMetric::Classic => 1,
            _ => self.neighbors,
        };
        let scale = 1.0 / self.permutations as f64;
        s.noisy.resize(m, 0.0);
        s.pos.resize(m, 0);
        for _ in 0..self.permutations {
            for (v, &x) in s.noisy.iter_mut().zip(f) {
                // Logistic noise log(u / (1 - u)), u in (0, 1).
                let u = (rng.next_f64() + 0.5 / (1u64 << 53) as f64).min(1.0 - 1e-16);
                *v = x + (u / (1.0 - u)).ln();
            }
            // Ties: the less relevant row first (the worst ranking).
            sort_desc(&s.noisy, Some(y), &mut s.order);
            for (p, &i) in s.order.iter().enumerate() {
                s.pos[i] = p;
            }
            let ctx = match self.metric {
                PairMetric::Map => match MetricContext::map(y, &s.order, &mut s.prefix) {
                    Some(c) => c,
                    None => return,
                },
                _ => ctx,
            };
            let mut decay = 1.0;
            for t in 1..m {
                for d in 1..=neighbors.min(t) {
                    let (i, j) = (s.order[t - d], s.order[t]);
                    let differ = match self.metric {
                        PairMetric::Map => (y[i] > 0.0) != (y[j] > 0.0),
                        _ => y[i] != y[j],
                    };
                    if !differ {
                        continue;
                    }
                    let (hi, lo) = if y[i] > y[j] { (i, j) } else { (j, i) };
                    let w = scale
                        * match self.metric {
                            PairMetric::Classic => decay * (y[hi] - y[lo]),
                            _ => ctx.delta(&s.gains, &s.prefix, &s.order, s.pos[hi], s.pos[lo], y),
                        };
                    if w == 0.0 {
                        continue;
                    }
                    let delta = f[hi] - f[lo];
                    let p = 1.0 / (1.0 + delta.min(700.0).exp());
                    g[hi] -= w * p;
                    g[lo] += w * p;
                    let hs = w * p * (1.0 - p);
                    h[hi] += hs;
                    h[lo] += hs;
                }
                decay *= self.decay;
            }
        }
    }
}

/// Reusable buffers of one thread.
#[derive(Debug, Default)]
struct Scratch {
    y: Vec<f64>,
    f: Vec<f64>,
    order: Vec<usize>,
    pos: Vec<usize>,
    by_label: Vec<usize>,
    gains: Vec<f64>,
    prefix: Vec<(f64, f64)>,
    noisy: Vec<f64>,
}

/// Indices sorted by `score` descending; ties by `tie` ascending (the less
/// relevant row first), then by index.
pub(crate) fn sort_desc(score: &[f64], tie: Option<&[f64]>, out: &mut Vec<usize>) {
    out.clear();
    out.extend(0..score.len());
    out.sort_by(|&a, &b| {
        score[b]
            .total_cmp(&score[a])
            .then_with(|| match tie {
                Some(t) => t[a].total_cmp(&t[b]),
                None => std::cmp::Ordering::Equal,
            })
            .then(a.cmp(&b))
    });
}

/// Gain of a label.
#[inline]
pub(crate) fn gain(label: f64, exp_gain: bool) -> f64 {
    if exp_gain { label.exp2() - 1.0 } else { label }
}

/// DCG discount of 0-based position `p`.
#[inline]
pub(crate) fn discount(p: usize) -> f64 {
    1.0 / ((p + 2) as f64).log2()
}

/// What the change of a metric when two rows swap places needs.
#[derive(Debug, Clone, Copy)]
enum MetricContext {
    /// Unit weights.
    None,
    /// NDCG@k: gains in `Scratch::gains`, `1 / max DCG@k`.
    Ndcg { inv_max: f64, top: usize },
    /// Average precision: `Scratch::prefix` holds `(relevant rows, Σ rel / pos)`
    /// over the first `p` positions; `relevant` rows in all.
    Map { relevant: f64 },
}

impl MetricContext {
    /// NDCG context; `None` when the group has no gain (any order is ideal).
    fn ndcg(y: &[f64], exp_gain: bool, top_k: Option<usize>, gains: &mut Vec<f64>) -> Option<Self> {
        gains.clear();
        gains.extend(y.iter().map(|&v| gain(v, exp_gain)));
        let top = top_k.unwrap_or(y.len()).min(y.len());
        let mut sorted = gains.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let max: f64 = (0..top).map(|p| sorted[p] * discount(p)).sum();
        (max > 0.0).then_some(Self::Ndcg {
            inv_max: 1.0 / max,
            top,
        })
    }

    /// Average-precision context for the ranking `order`.
    fn map(y: &[f64], order: &[usize], prefix: &mut Vec<(f64, f64)>) -> Option<Self> {
        prefix.clear();
        prefix.push((0.0, 0.0));
        let (mut n, mut acc) = (0.0, 0.0);
        for (p, &i) in order.iter().enumerate() {
            if y[i] > 0.0 {
                n += 1.0;
                acc += 1.0 / (p + 1) as f64;
            }
            prefix.push((n, acc));
        }
        (n > 0.0 && n < y.len() as f64).then_some(Self::Map { relevant: n })
    }

    /// `|Δ metric|` when the rows at 0-based positions `pa` and `pb` swap.
    fn delta(
        &self,
        gains: &[f64],
        prefix: &[(f64, f64)],
        order: &[usize],
        pa: usize,
        pb: usize,
        y: &[f64],
    ) -> f64 {
        match *self {
            Self::None => 1.0,
            Self::Ndcg { inv_max, top } => {
                let (i, j) = (order[pa], order[pb]);
                let d = |p: usize| if p < top { discount(p) } else { 0.0 };
                // LambdaMART keeps the discount of rows below the cut (pairs are
                // chosen by `top_k` instead); YetiRank's NDCG@k weights do not.
                let (da, db) = if top == order.len() {
                    (discount(pa), discount(pb))
                } else {
                    (d(pa), d(pb))
                };
                (gains[i] - gains[j]).abs() * (da - db).abs() * inv_max
            }
            Self::Map { relevant } => {
                // 1-based positions a < b; AP · R changes by the moved row's
                // precision and ±1/p for the relevant rows in between.
                let (a, b) = if pa < pb {
                    (pa + 1, pb + 1)
                } else {
                    (pb + 1, pa + 1)
                };
                let between = prefix[b - 1].1 - prefix[a].1;
                let (na, nb) = (prefix[a].0, prefix[b].0);
                let top_relevant = y[order[a - 1]] > 0.0;
                let d = if top_relevant {
                    nb / b as f64 - na / a as f64 - between
                } else {
                    (na + 1.0) / a as f64 - nb / b as f64 + between
                };
                d.abs() / relevant
            }
        }
    }
}

/// XE-NDCG gradients (Bruch et al. 2019): softmax scores `ρ` against the
/// distribution `φ_i ∝ 2^{y_i} - γ_i`, `γ_i ~ U(0, 1)`, with the third-order
/// approximation of the gradient of the cross-entropy.
fn xe_ndcg(y: &[f64], f: &[f64], rng: &mut Rng, g: &mut [f64], h: &mut [f64]) {
    let m = y.len();
    let top = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut rho: Vec<f64> = f.iter().map(|v| (v - top).exp()).collect();
    let z: f64 = rho.iter().sum();
    rho.iter_mut().for_each(|v| *v /= z);
    let mut phi: Vec<f64> = y.iter().map(|&l| l.exp2() - rng.next_f64()).collect();
    let total: f64 = phi.iter().sum::<f64>().max(1e-15);
    let mut sum1 = 0.0;
    for i in 0..m {
        let t = rho[i] - phi[i] / total;
        g[i] = t;
        phi[i] = t / (1.0 - rho[i]).max(1e-15);
        sum1 += phi[i];
    }
    let mut sum2 = 0.0;
    for i in 0..m {
        let t = rho[i] * (sum1 - phi[i]);
        g[i] += t;
        phi[i] = t / (1.0 - rho[i]).max(1e-15);
        sum2 += phi[i];
    }
    for i in 0..m {
        g[i] += rho[i] * (sum2 - phi[i]);
        h[i] = (rho[i] * (1.0 - rho[i])).max(1e-16);
    }
}

/// Error for a ranking loss fitted without groups.
pub fn missing_groups() -> BambooForestError {
    BambooForestError::InvalidData("ranking needs the query group of every row (group ids)".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ndcg(y: &[f64], f: &[f64]) -> f64 {
        let mut order = Vec::new();
        sort_desc(f, Some(y), &mut order);
        let dcg: f64 = order
            .iter()
            .enumerate()
            .map(|(p, &i)| gain(y[i], true) * discount(p))
            .sum();
        let mut s = y.to_vec();
        s.sort_by(|a, b| b.total_cmp(a));
        let ideal: f64 = s
            .iter()
            .enumerate()
            .map(|(p, &v)| gain(v, true) * discount(p))
            .sum();
        dcg / ideal
    }

    fn ap(y: &[f64], f: &[f64]) -> f64 {
        let mut order = Vec::new();
        sort_desc(f, Some(y), &mut order);
        let (mut n, mut acc) = (0.0, 0.0);
        for (p, &i) in order.iter().enumerate() {
            if y[i] > 0.0 {
                n += 1.0;
                acc += n / (p + 1) as f64;
            }
        }
        acc / n
    }

    #[test]
    fn swap_deltas_match_recomputed_metrics() {
        let y = [0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 0.0];
        let f = [0.9, 0.1, 0.5, 0.7, -0.2, 0.3, 0.0];
        let mut order = Vec::new();
        sort_desc(&f, None, &mut order);
        let (mut gains, mut prefix) = (Vec::new(), Vec::new());
        let nd = MetricContext::ndcg(&y, true, None, &mut gains).unwrap();
        let mp = MetricContext::map(&y, &order, &mut prefix).unwrap();
        for pa in 0..y.len() {
            for pb in pa + 1..y.len() {
                let (i, j) = (order[pa], order[pb]);
                let mut swapped = f;
                swapped.swap(i, j);
                let want = (ndcg(&y, &swapped) - ndcg(&y, &f)).abs();
                let got = nd.delta(&gains, &prefix, &order, pa, pb, &y);
                assert!((want - got).abs() < 1e-12, "ndcg {pa} {pb}: {want} {got}");
                let want = (ap(&y, &swapped) - ap(&y, &f)).abs();
                let got = if (y[i] > 0.0) != (y[j] > 0.0) {
                    mp.delta(&gains, &prefix, &order, pa, pb, &y)
                } else {
                    0.0
                };
                assert!((want - got).abs() < 1e-12, "map {pa} {pb}: {want} {got}");
            }
        }
    }

    #[test]
    fn groups_are_formed_from_ids_in_any_order() {
        let ids = [7, 3, 7, 3, 9];
        let gr = Groups::new(&ids, None, Some(&[2.0, 1.0, 2.0, 1.0, 5.0])).unwrap();
        assert_eq!(gr.len(), 3);
        assert_eq!(gr.rows(0), &[1, 3]);
        assert_eq!(gr.rows(1), &[0, 2]);
        assert_eq!((gr.key(0), gr.key(1), gr.key(2)), (1, 0, 4));
        assert_eq!((gr.weight(0), gr.weight(2)), (1.0, 5.0));
        assert!(Groups::new(&ids, None, Some(&[2.0, 1.0, 3.0, 1.0, 5.0])).is_err());
        let gr = Groups::new(&ids, Some(&[14, 11, 12, 13, 10]), None).unwrap();
        assert_eq!((gr.key(0), gr.key(1), gr.key(2)), (11, 12, 10));
        assert_eq!(gr.rows(1), &[2, 0]);
    }

    /// Numerical gradient of a smooth group loss.
    fn check_gradient(loss: RankLoss, value: &dyn Fn(&[f64], &[f64]) -> f64) {
        let y = [0.0, 2.0, 1.0, 0.0, 3.0];
        let f = [0.3, -0.1, 0.4, 0.2, 0.0];
        let ids = [0u64; 5];
        let gr = Groups::new(&ids, None, None).unwrap();
        let (mut g, mut h) = ([0.0; 5], [0.0; 5]);
        loss.gradients(&gr, &y, &f, 1, &mut g, &mut h, 1);
        for i in 0..5 {
            let eps = 1e-6;
            let (mut a, mut b) = (f, f);
            a[i] += eps;
            b[i] -= eps;
            let num = (value(&y, &a) - value(&y, &b)) / (2.0 * eps);
            assert!(
                (g[i] - num).abs() < 1e-6,
                "{:?} row {i}: {} vs {num}",
                loss.objective,
                g[i]
            );
            assert!(h[i] > 0.0);
        }
    }

    #[test]
    fn smooth_losses_have_exact_gradients() {
        check_gradient(RankLoss::new(RankObjective::Pairwise), &|y, f| {
            let mut s = 0.0;
            for i in 0..y.len() {
                for j in 0..y.len() {
                    if y[i] > y[j] {
                        s += (1.0 + (-(f[i] - f[j])).exp()).ln();
                    }
                }
            }
            s
        });
        check_gradient(RankLoss::new(RankObjective::QueryRmse), &|y, f| {
            let m = y.len() as f64;
            let mean = y.iter().zip(f).map(|(a, b)| b - a).sum::<f64>() / m;
            y.iter()
                .zip(f)
                .map(|(a, b)| 0.5 * (b - a - mean).powi(2))
                .sum()
        });
        let mut soft = RankLoss::new(RankObjective::QuerySoftmax);
        soft.sigma = 0.7;
        check_gradient(soft, &|y, f| {
            let z: f64 = f.iter().map(|v| (0.7 * v).exp()).sum();
            -y.iter()
                .zip(f)
                .map(|(t, v)| t * (0.7 * v - z.ln()))
                .sum::<f64>()
        });
    }

    #[test]
    fn lambdas_push_relevant_rows_up_and_sum_to_zero() {
        let y = [0.0, 2.0, 1.0, 0.0, 3.0, 1.0];
        let f = [0.0; 6];
        let gr = Groups::new(&[5u64; 6], None, None).unwrap();
        for (objective, metric) in [
            (RankObjective::LambdaRank, PairMetric::Ndcg),
            (RankObjective::LambdaRank, PairMetric::Map),
            (RankObjective::YetiRank, PairMetric::Classic),
            (RankObjective::YetiRank, PairMetric::Ndcg),
            (RankObjective::YetiRank, PairMetric::Map),
            (RankObjective::Pairwise, PairMetric::Ndcg),
            (RankObjective::XeNdcg, PairMetric::Ndcg),
        ] {
            let mut loss = RankLoss::new(objective);
            loss.metric = metric;
            for pairs in [None, Some(3)] {
                if pairs.is_some() && objective != RankObjective::LambdaRank {
                    continue;
                }
                loss.pairs_per_sample = pairs;
                let (mut g, mut h) = ([0.0; 6], [0.0; 6]);
                loss.gradients(&gr, &y, &f, 3, &mut g, &mut h, 1);
                assert!(g.iter().sum::<f64>().abs() < 1e-9, "{objective:?} {g:?}");
                assert!(g[4] < 0.0 && g[0] > 0.0, "{objective:?} {metric:?} {g:?}");
                assert!(h.iter().all(|&v| v >= 0.0));
            }
        }
        // A group whose rows share a label gives no gradient.
        let loss = RankLoss::new(RankObjective::LambdaRank);
        let (mut g, mut h) = ([1.0; 3], [1.0; 3]);
        let gr = Groups::new(&[1u64; 3], None, None).unwrap();
        loss.gradients(&gr, &[1.0; 3], &[0.1, 0.2, 0.3], 0, &mut g, &mut h, 1);
        assert_eq!(g, [0.0; 3]);
    }

    #[test]
    fn gradients_do_not_depend_on_threads_or_row_order() {
        let mut rng = Rng::new(1);
        let n = 40_000;
        let ids: Vec<u64> = (0..n).map(|i| (i / 37) as u64).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.below(5) as f64).collect();
        let f: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let gr = Groups::new(&ids, None, None).unwrap();
        for objective in [RankObjective::YetiRank, RankObjective::XeNdcg] {
            let loss = RankLoss::new(objective);
            let (mut g1, mut h1) = (vec![0.0; n], vec![0.0; n]);
            let (mut g4, mut h4) = (vec![0.0; n], vec![0.0; n]);
            loss.gradients(&gr, &y, &f, 9, &mut g1, &mut h1, 1);
            loss.gradients(&gr, &y, &f, 9, &mut g4, &mut h4, 4);
            assert_eq!((&g1, &h1), (&g4, &h4));
            // Reversed rows keeping their numbers: the same draws per row.
            let rev = |v: &[f64]| v.iter().rev().copied().collect::<Vec<f64>>();
            let ids_r: Vec<u64> = ids.iter().rev().copied().collect();
            let keys: Vec<u64> = (0..n as u64).rev().collect();
            let gr_r = Groups::new(&ids_r, Some(&keys), None).unwrap();
            let (mut g_r, mut h_r) = (vec![0.0; n], vec![0.0; n]);
            loss.gradients(&gr_r, &rev(&y), &rev(&f), 9, &mut g_r, &mut h_r, 4);
            assert_eq!((rev(&g_r), rev(&h_r)), (g1, h1));
        }
    }
}
