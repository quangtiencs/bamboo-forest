//! Collective communication between the workers of a distributed fit (ADR-25).
//!
//! A distributed fit runs the same learner on every worker (SPMD): each worker
//! holds a shard of the rows, the statistics a decision depends on (node totals,
//! gradient histograms, ...) are summed across workers, and every worker takes
//! the same decision from the same sums. The model is therefore the one a single
//! machine would grow from all the rows, up to floating-point summation order,
//! and every worker ends with a copy of it. Nothing is averaged across workers.
//!
//! [`Communicator`] is the transport: [`Single`] (one worker), [`InProc`]
//! (workers as threads of one process, for tests) and [`Tcp`] (std sockets, a
//! ring per lane). Frameworks (Spark, Dask, Ray, ...) only start the workers and
//! exchange the addresses of their [`Listener`]s; nothing here knows about them.
//!
//! [`Reducer`] is what the tree learner sees: [`Local`] does nothing, a [`Lane`]
//! reduces through one lane of a communicator. A lane is used by one thread at a
//! time and its operations happen in the same order on every worker, so several
//! trees can grow concurrently on different lanes.

mod inproc;
mod tcp;

use std::sync::Mutex;

pub use inproc::InProc;
pub use tcp::{Listener, Tcp, TcpOptions};

use crate::error::{BambooForestError, Result};

/// Element-wise reduction of an allreduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Min,
}

impl ReduceOp {
    #[inline]
    fn apply(self, acc: &mut [f64], other: &[f64]) {
        match self {
            Self::Sum => acc.iter_mut().zip(other).for_each(|(a, b)| *a += b),
            Self::Min => acc.iter_mut().zip(other).for_each(|(a, b)| *a = a.min(*b)),
        }
    }
}

/// Transport between the workers of one distributed fit.
///
/// Every operation is collective: all workers call it, on the same lane, in the
/// same order. Results are identical on every worker (reductions happen in an
/// order fixed by the number of workers).
pub trait Communicator: Send + Sync + std::fmt::Debug {
    /// This worker's index in `0..world_size()`.
    fn rank(&self) -> usize;
    /// Number of workers.
    fn world_size(&self) -> usize;
    /// Number of independent lanes (at least 1).
    fn lanes(&self) -> usize;
    /// Reduce `buf` element-wise across workers, in place.
    fn allreduce(&self, lane: usize, buf: &mut [f64], op: ReduceOp) -> Result<()>;
    /// Every worker's `data`, in rank order.
    fn allgather(&self, lane: usize, data: &[u8]) -> Result<Vec<Vec<u8>>>;
    /// Make pending and later operations fail on every worker instead of waiting
    /// (called by a worker that cannot go on).
    fn abort(&self);
}

/// The communicator of a single worker: every operation is the identity.
#[derive(Debug, Clone, Copy, Default)]
pub struct Single;

impl Communicator for Single {
    fn rank(&self) -> usize {
        0
    }
    fn world_size(&self) -> usize {
        1
    }
    fn lanes(&self) -> usize {
        usize::MAX
    }
    fn allreduce(&self, _: usize, _: &mut [f64], _: ReduceOp) -> Result<()> {
        Ok(())
    }
    fn allgather(&self, _: usize, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        Ok(vec![data.to_vec()])
    }
    fn abort(&self) {}
}

/// Error of a failed collective operation.
pub(crate) fn comm_error(what: impl std::fmt::Display) -> BambooForestError {
    BambooForestError::Communication(what.to_string())
}

/// How the tree learner combines statistics across workers.
pub trait Reducer: Sync {
    /// True when statistics must be reduced (more than one worker, or a
    /// distributed fit forced on one worker): the learner then takes every
    /// decision from reduced statistics only.
    fn is_distributed(&self) -> bool;
    /// This worker's number (0 for a standalone fit).
    fn rank(&self) -> usize {
        0
    }
    /// Sum `buf` across workers, in place.
    fn sum(&self, buf: &mut [f64]);
    /// Element-wise minimum across workers, in place.
    fn min(&self, buf: &mut [f64]);
    /// Every worker's bytes in rank order (`None` after a failure).
    fn gather(&self, data: &[u8]) -> Option<Vec<Vec<u8>>> {
        Some(vec![data.to_vec()])
    }
    /// True once an operation failed: callers stop early (the fit then
    /// returns the recorded error).
    fn failed(&self) -> bool {
        false
    }
}

/// No reduction: the standalone learner.
#[derive(Debug, Clone, Copy, Default)]
pub struct Local;

impl Reducer for Local {
    fn is_distributed(&self) -> bool {
        false
    }
    fn sum(&self, _: &mut [f64]) {}
    fn min(&self, _: &mut [f64]) {}
}

/// First error of a distributed fit, shared by its lanes.
#[derive(Debug, Default)]
pub struct Failure(Mutex<Option<BambooForestError>>);

impl Failure {
    /// Keep `e` unless an error is already recorded.
    pub fn set(&self, e: BambooForestError) {
        let mut slot = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// True once an operation failed.
    pub fn failed(&self) -> bool {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).is_some()
    }

    /// `Err` with the first error, if any.
    pub fn check(&self) -> Result<()> {
        match self.0.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
}

/// A [`Reducer`] over one lane of a communicator.
///
/// Operations cannot fail from the learner's point of view: a failure is
/// recorded in the shared [`Failure`], every worker is aborted and the buffer is
/// filled with NaN, on which no split has a gain, so the learner finishes its
/// tree quickly; the fit then returns the recorded error.
#[derive(Debug, Clone, Copy)]
pub struct Lane<'a> {
    pub comm: &'a dyn Communicator,
    pub lane: usize,
    pub failure: &'a Failure,
    /// Reduce even with one worker (tests compare one and many workers).
    pub forced: bool,
}

impl<'a> Lane<'a> {
    pub fn new(comm: &'a dyn Communicator, lane: usize, failure: &'a Failure) -> Self {
        Self {
            comm,
            lane,
            failure,
            forced: false,
        }
    }

    fn reduce(&self, buf: &mut [f64], op: ReduceOp) {
        if self.comm.world_size() == 1 {
            return;
        }
        if self.failure.failed() {
            buf.fill(f64::NAN);
            return;
        }
        if let Err(e) = self.comm.allreduce(self.lane, buf, op) {
            self.failure.set(e);
            self.comm.abort();
            buf.fill(f64::NAN);
        }
    }

    fn gather_bytes(&self, data: &[u8]) -> Option<Vec<Vec<u8>>> {
        if self.failure.failed() {
            return None;
        }
        match self.comm.allgather(self.lane, data) {
            Ok(v) => Some(v),
            Err(e) => {
                self.failure.set(e);
                self.comm.abort();
                None
            }
        }
    }
}

impl Reducer for Lane<'_> {
    fn is_distributed(&self) -> bool {
        self.forced || self.comm.world_size() > 1
    }
    fn rank(&self) -> usize {
        self.comm.rank()
    }
    fn sum(&self, buf: &mut [f64]) {
        self.reduce(buf, ReduceOp::Sum);
    }
    fn min(&self, buf: &mut [f64]) {
        self.reduce(buf, ReduceOp::Min);
    }
    fn gather(&self, data: &[u8]) -> Option<Vec<Vec<u8>>> {
        self.gather_bytes(data)
    }
    fn failed(&self) -> bool {
        self.failure.failed()
    }
}

/// Stable numbers of a worker's rows, unique over every worker, kept as runs
/// of consecutive numbers `(first, length)`. Counter-based sampling
/// ([`uniform_at`]) keys on them, so a row draws the same values whatever
/// worker holds it and whatever its position there.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowKeys {
    runs: Vec<(u64, u64)>,
    len: usize,
}

impl RowKeys {
    /// No rows.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append rows `first, first + 1, ..., first + len - 1`.
    pub fn push_run(&mut self, first: u64, len: usize) {
        if len == 0 {
            return;
        }
        match self.runs.last_mut() {
            Some((a, l)) if a.checked_add(*l) == Some(first) => *l += len as u64,
            _ => self.runs.push((first, len as u64)),
        }
        self.len += len;
    }

    /// Append rows with these numbers.
    pub fn push_ids(&mut self, ids: &[u64]) {
        for &id in ids {
            self.push_run(id, 1);
        }
    }

    /// Rows held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no row is held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The numbers of the rows, in order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.runs.iter().flat_map(|&(a, l)| a..a + l)
    }

    /// The same rows with every number increased by `by`.
    pub fn shifted(&self, by: u64) -> Self {
        Self {
            runs: self.runs.iter().map(|&(a, l)| (a + by, l)).collect(),
            len: self.len,
        }
    }

    /// Bytes held.
    pub fn memory_bytes(&self) -> usize {
        self.runs.capacity() * 16
    }

    /// Whether a number appears twice.
    pub fn has_repeats(&self) -> bool {
        let mut runs = self.runs.clone();
        runs.sort_unstable();
        runs.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0)
    }
}

/// Which rows a fit sees: all of them, or a worker's shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowIds<'a> {
    /// Every row is here (standalone fit: sequential generators, as always).
    Local,
    /// A shard of a distributed fit: its rows' numbers and the rows over every worker.
    Shard { keys: &'a RowKeys, total: usize },
}

impl RowIds<'_> {
    /// Rows over every worker (`n_local` when standalone).
    pub fn total(&self, n_local: usize) -> usize {
        match *self {
            Self::Local => n_local,
            Self::Shard { total, .. } => total,
        }
    }
}

/// Uniform value in `[0, 1)` drawn from `(seed, index)` alone (counter-based):
/// a row draws the same value whichever worker holds it, so row sampling does
/// not depend on how the rows are split across workers.
#[inline]
pub fn uniform_at(seed: u64, index: u64) -> f64 {
    let mut z = seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // A second round decorrelates consecutive indices of nearby seeds.
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Poisson(`lambda`) count for the uniform `u` (inverse CDF). Bootstrap
/// multiplicities of distributed forests: drawing `n` rows with replacement
/// gives each row a Binomial(`n`, `1/n`) multiplicity, Poisson(1) in the limit
/// (the Poisson bootstrap, Oza & Russell 2001).
#[inline]
pub fn poisson_count(lambda: f64, u: f64) -> u32 {
    let mut p = (-lambda).exp();
    let mut cdf = p;
    let mut k = 0u32;
    while u >= cdf && k < 64 {
        k += 1;
        p *= lambda / f64::from(k);
        cdf += p;
    }
    k
}

/// Order-preserving map of finite floats to integers (`total_cmp` order).
#[inline]
fn key_of(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

#[inline]
fn value_of(k: u64) -> f64 {
    f64::from_bits(if k >> 63 == 1 { k & !(1 << 63) } else { !k })
}

/// Lower weighted `alpha`-quantile of each group over every worker's values:
/// the smallest value whose cumulative weight reaches `alpha` of the group's
/// total, as [`crate::objective::weighted_quantile`] computes on one machine
/// (`0.0` for groups without values anywhere). `groups[g]` holds this worker's
/// `(value, weight)` pairs, with finite values.
///
/// Exact: a bisection on the bit patterns of the values, with one reduction of
/// every group's cumulative weight per step (at most 64 steps).
pub fn weighted_quantiles(
    red: &dyn Reducer,
    groups: &mut [Vec<(f64, f64)>],
    alpha: f64,
) -> Vec<f64> {
    let n_groups = groups.len();
    // Cumulative weights after sorting make each step a binary search.
    let mut cumulative: Vec<Vec<f64>> = Vec::with_capacity(n_groups);
    for g in groups.iter_mut() {
        g.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0.0;
        cumulative.push(
            g.iter()
                .map(|&(_, w)| {
                    acc += w;
                    acc
                })
                .collect(),
        );
    }
    // Totals, minima and (negated) maxima in one reduction each.
    let mut totals: Vec<f64> = cumulative
        .iter()
        .map(|c| c.last().copied().unwrap_or(0.0))
        .collect();
    let mut counts: Vec<f64> = groups.iter().map(|g| g.len() as f64).collect();
    let mut sums = Vec::with_capacity(2 * n_groups);
    sums.append(&mut totals);
    sums.append(&mut counts);
    red.sum(&mut sums);
    let (totals, counts) = sums.split_at(n_groups);
    let mut bounds: Vec<f64> = groups
        .iter()
        .map(|g| g.first().map_or(f64::INFINITY, |v| v.0))
        .chain(
            groups
                .iter()
                .map(|g| g.last().map_or(f64::INFINITY, |v| -v.0)),
        )
        .collect();
    red.min(&mut bounds);
    let mut lo: Vec<u64> = Vec::with_capacity(n_groups);
    let mut hi: Vec<u64> = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let (a, b) = (bounds[g], -bounds[n_groups + g]);
        if counts[g] > 0.0 && a.is_finite() && b.is_finite() && a <= b {
            lo.push(key_of(a));
            hi.push(key_of(b));
        } else {
            lo.push(0);
            hi.push(0);
        }
    }
    let target: Vec<f64> = totals.iter().map(|t| alpha * t).collect();
    let mut below = vec![0.0; n_groups];
    while lo.iter().zip(&hi).any(|(l, h)| l < h) {
        for g in 0..n_groups {
            below[g] = if lo[g] < hi[g] {
                let t = value_of(lo[g] + (hi[g] - lo[g]) / 2);
                let i = groups[g].partition_point(|v| v.0 <= t);
                if i == 0 { 0.0 } else { cumulative[g][i - 1] }
            } else {
                0.0
            };
        }
        red.sum(&mut below);
        let mut stalled = true;
        for g in 0..n_groups {
            if lo[g] >= hi[g] {
                continue;
            }
            let mid = lo[g] + (hi[g] - lo[g]) / 2;
            // NaN (a failed reduction) leaves the group where it is: stop.
            if below[g].is_nan() {
                hi[g] = lo[g];
            } else if below[g] >= target[g] {
                hi[g] = mid;
            } else {
                lo[g] = mid + 1;
            }
            stalled = false;
        }
        if stalled {
            break;
        }
    }
    (0..n_groups)
        .map(|g| {
            if counts[g] > 0.0 {
                value_of(lo[g])
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objective::weighted_quantile;

    #[test]
    fn keys_preserve_order() {
        let xs = [-1e300, -2.5, -0.0, 0.0, 1e-300, 3.0, 1e300];
        for w in xs.windows(2) {
            assert!(key_of(w[0]) <= key_of(w[1]));
            assert_eq!(value_of(key_of(w[0])).to_bits(), w[0].to_bits());
        }
    }

    #[test]
    fn uniform_and_poisson_are_sane() {
        let n = 200_000;
        let mean: f64 = (0..n).map(|i| uniform_at(7, i)).sum::<f64>() / n as f64;
        assert!((mean - 0.5).abs() < 0.005);
        let counts: Vec<u32> = (0..n)
            .map(|i| poisson_count(1.0, uniform_at(3, i)))
            .collect();
        let m = counts.iter().map(|&c| f64::from(c)).sum::<f64>() / n as f64;
        assert!((m - 1.0).abs() < 0.01);
        let zeros = counts.iter().filter(|&&c| c == 0).count() as f64 / n as f64;
        assert!((zeros - (-1.0f64).exp()).abs() < 0.005);
    }

    #[test]
    fn single_worker_quantiles_match_the_sequential_ones() {
        let mut rng = crate::rng::Rng::new(1);
        for alpha in [0.0, 0.1, 0.5, 0.9, 1.0] {
            let y: Vec<f64> = (0..101).map(|_| rng.normal()).collect();
            let w: Vec<f64> = (0..101).map(|_| rng.next_f64()).collect();
            let mut groups = vec![
                y.iter().copied().zip(w.iter().copied()).collect(),
                Vec::new(),
            ];
            let failure = Failure::default();
            let lane = Lane {
                forced: true,
                ..Lane::new(&Single, 0, &failure)
            };
            let q = weighted_quantiles(&lane, &mut groups, alpha);
            assert_eq!(
                q[0],
                weighted_quantile(&y, Some(&w), alpha),
                "alpha {alpha}"
            );
            assert_eq!(q[1], 0.0);
        }
    }
}
