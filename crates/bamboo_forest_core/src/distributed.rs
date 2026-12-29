//! Fitting on rows split across workers (ADR-25).
//!
//! A framework (Spark, Dask, Ray, ...) runs the same three steps whatever it is:
//!
//! 1. On the driver, [`Plan::fit`] checks the parameters and learns the bins from
//!    a sample of the rows (as a standalone fit learns them from a subsample of
//!    at most `subsample` rows), then the plan is sent to every worker.
//! 2. Every worker bins its rows chunk by chunk into a [`Shard`] (the raw chunk
//!    can be dropped as soon as it is pushed: one byte per value is kept).
//! 3. Every worker calls [`fit`] with a [`Communicator`] connected to the others;
//!    every worker returns the same model.
//!
//! Only parameters whose result does not change when the rows are split are
//! accepted; the others are rejected by [`Plan::fit`] with an `Unsupported`
//! error naming them rather than silently approximated.

use crate::binning::{BinnedMatrix, Binner, BinningConfig, BinningMethod, FeatureBins};
use crate::collective::{Communicator, Failure, Lane, RowKeys};
use crate::data::{Dataset, FeatureKind, FeatureSpec, check_sample_weight};
use crate::error::{BambooForestError, Result, ensure_data};
use crate::io::Model;
use crate::models::boosting::{BoostConfig, Booster, BoostingType, EvalSet};
use crate::models::cat_encoding::{AUTO_NATIVE_MAX, CatEncoding};
use crate::models::forest::{ForestConfig, ForestTask, RandomForest};
use crate::params::{self, Params};
use crate::tree::LeafEstimation;

/// Model kinds that can be fitted on distributed rows.
pub const KINDS: &[&str] = &["forest", "boost", "rank"];

/// Parsed parameters of a distributed fit.
#[derive(Debug, Clone)]
enum Config {
    Forest(ForestTask, Box<ForestConfig>),
    Boost(Box<BoostConfig>),
}

impl Config {
    fn parse(kind: &str, params_json: &str) -> Result<Self> {
        if !KINDS.contains(&kind) {
            return Err(BambooForestError::Unsupported(format!(
                "distributed fits support the model kinds {KINDS:?}, not '{kind}'"
            )));
        }
        let mut p = Params::from_json(params_json)?;
        let cfg = match kind {
            "forest" => {
                let task = params::forest_task(&mut p)?;
                let explicit_honest = p.is_set("honest");
                let mut cfg = params::forest_config(&mut p, task)?;
                // Honest leaves are a default of classification forests that
                // a distributed fit cannot honour: it grows adaptive leaves
                // unless they were asked for (then `unsupported` says why not).
                if !explicit_honest {
                    cfg.tree.leaf_estimation = LeafEstimation::Shared;
                }
                Self::Forest(task, Box::new(cfg))
            }
            "rank" => Self::Boost(Box::new(params::rank_config(&mut p)?)),
            _ => Self::Boost(Box::new(params::boost_config(&mut p)?)),
        };
        p.finish()?;
        Ok(cfg)
    }

    fn binning(&self) -> BinningConfig {
        let (b, seed) = match self {
            Self::Forest(_, c) => (&c.binning, c.seed),
            Self::Boost(c) => (&c.binning, c.seed),
        };
        BinningConfig { seed, ..b.clone() }
    }

    fn n_jobs(&self) -> i32 {
        match self {
            Self::Forest(_, c) => c.n_jobs,
            Self::Boost(c) => c.n_jobs,
        }
    }

    /// Whether rows come with their query group (ranking losses).
    fn ranking(&self) -> bool {
        matches!(self, Self::Boost(c) if c.loss.is_ranking())
    }

    /// Values per row of the target.
    fn target_width(&self) -> usize {
        match self {
            Self::Forest(ForestTask::Regression { n_targets }, _) => *n_targets,
            Self::Forest(ForestTask::Classification { .. }, _) => 1,
            Self::Boost(c) => c.loss.target_width(),
        }
    }
}

/// Parameters a distributed fit of this configuration cannot honour on
/// `specs` (empty when it can): each entry names the parameter and says why.
fn unsupported(cfg: &Config, specs: &[FeatureSpec]) -> Vec<String> {
    let mut out = Vec::new();
    let (tree, binning) = match cfg {
        Config::Forest(_, c) => (&c.tree, &c.binning),
        Config::Boost(c) => (&c.tree, &c.binning),
    };
    if matches!(tree.leaf_estimation, LeafEstimation::Honest(_)) {
        out.push("honest=True (honest leaves draw their held-out rows by position)".into());
    }
    if tree.oblique.is_some() {
        out.push("oblique=True (projection thresholds are searched on every row of a node)".into());
    }
    if binning.method == BinningMethod::Exact {
        out.push("binning='exact' (needs every distinct value of every row)".into());
    }
    match cfg {
        Config::Forest(_, c) => {
            if c.store_leaf_targets {
                out.push(
                    "quantile forests (store_leaf_targets) keep every training target per leaf"
                        .into(),
                );
            }
        }
        Config::Boost(c) => {
            if c.boosting_type == BoostingType::Ordered {
                out.push(
                    "boosting_type='ordered' (supporting models follow a permutation of all rows)"
                        .into(),
                );
            }
            for s in specs {
                let FeatureKind::Categorical { cardinality } = s.kind else {
                    continue;
                };
                let encoded = match c.cat_encoding {
                    CatEncoding::Native => false,
                    CatEncoding::Target => true,
                    CatEncoding::Auto => cardinality > AUTO_NATIVE_MAX,
                };
                if encoded {
                    out.push(format!(
                        "target statistics for categorical feature '{}' ({cardinality} \
                         categories; ordered statistics follow a permutation of all rows): \
                         pass cat_encoding='native'",
                        s.name
                    ));
                }
            }
        }
    }
    out
}

/// What every worker needs before seeing its rows: the model kind, its
/// parameters, the features and their bins.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub kind: String,
    pub params: String,
    pub specs: Vec<FeatureSpec>,
    pub binner: Binner,
}

impl Plan {
    /// Check that `kind` with `params_json` can be fitted on distributed rows and
    /// learn the bins from `sample`, rows drawn uniformly from the whole data set
    /// (a standalone fit learns them from at most `subsample` of its rows; a
    /// larger sample is subsampled the same way).
    pub fn fit(kind: &str, sample: &Dataset<'_>, params_json: &str) -> Result<Self> {
        let cfg = Config::parse(kind, params_json)?;
        ensure_data!(
            sample.texts().is_empty(),
            "text columns need a feature pipeline, which distributed fits do not support"
        );
        ensure_data!(sample.n_rows() > 0, "the sample of the rows is empty");
        let specs = sample.specs();
        let problems = unsupported(&cfg, &specs);
        if !problems.is_empty() {
            return Err(BambooForestError::Unsupported(format!(
                "not available in distributed fits: {}",
                problems.join("; ")
            )));
        }
        let binner = Binner::fit(sample, &cfg.binning(), cfg.n_jobs())?;
        Ok(Self {
            kind: kind.to_string(),
            params: params_json.to_string(),
            specs,
            binner,
        })
    }

    /// Serialise (to send it to the workers).
    pub fn to_bytes(&self) -> Vec<u8> {
        crate::io::encode_plan(&self.kind, &self.params, &self.specs, &self.binner)
    }

    /// Inverse of [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (kind, params, specs, binner) = crate::io::decode_plan(bytes)?;
        Ok(Self {
            kind,
            params,
            specs,
            binner,
        })
    }
}

/// A worker's rows, binned with the plan's bins.
#[derive(Debug, Clone)]
pub struct Shard {
    bins: BinnedMatrix,
    y: Vec<f64>,
    weight: Option<Vec<f64>>,
    /// Query group of every row (ranking).
    group: Option<Vec<u64>>,
    ranking: bool,
    /// Row numbers: given with the chunks, or positions in this shard.
    keys: RowKeys,
    keyed: Option<bool>,
    target_width: usize,
    n_jobs: i32,
}

impl Shard {
    /// An empty shard for `plan`.
    pub fn new(plan: &Plan) -> Result<Self> {
        let cfg = Config::parse(&plan.kind, &plan.params)?;
        Ok(Self {
            bins: plan.binner.empty_matrix(),
            y: Vec::new(),
            weight: None,
            group: None,
            ranking: cfg.ranking(),
            keys: RowKeys::new(),
            keyed: None,
            target_width: cfg.target_width(),
            n_jobs: cfg.n_jobs(),
        })
    }

    /// Bin and append a chunk of rows: features `data` (the plan's schema),
    /// targets `y` (row-major, as the standalone fit takes them) and optional
    /// sample weights (every chunk of a shard has them, or none does). Rows
    /// are numbered by worker, in rank order (see [`Shard::push_keyed`]).
    pub fn push(
        &mut self,
        plan: &Plan,
        data: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
    ) -> Result<()> {
        self.push_keyed(plan, data, y, sample_weight, ChunkKeys::Position, None)
    }

    /// [`Shard::push`] with the rows' numbers: unique over every worker and
    /// stable (positions in the original data set), so that row sampling does
    /// not depend on which worker holds a row nor on the order of the rows. Every
    /// chunk of every worker has numbers, or none does.
    ///
    /// Ranking losses need the query `group` of every row, and every row of a
    /// group on the same worker (checked by [`fit`]).
    pub fn push_keyed(
        &mut self,
        plan: &Plan,
        data: &Dataset<'_>,
        y: &[f64],
        sample_weight: Option<&[f64]>,
        keys: ChunkKeys<'_>,
        group: Option<&[u64]>,
    ) -> Result<()> {
        data.check_schema(&plan.specs)?;
        let n = data.n_rows();
        match group {
            Some(g) => {
                ensure_data!(self.ranking, "query groups are only used by ranking losses");
                ensure_data!(g.len() == n, "group has {} values for {n} rows", g.len());
            }
            None => ensure_data!(
                !self.ranking,
                "ranking needs the query group of every row (group ids)"
            ),
        }
        let keyed = !matches!(keys, ChunkKeys::Position);
        ensure_data!(
            self.keyed.is_none_or(|k| k == keyed),
            "row numbers must be given for every chunk of rows or for none"
        );
        match keys {
            ChunkKeys::Position => {}
            ChunkKeys::Start(first) => ensure_data!(
                first.checked_add(n as u64).is_some(),
                "row numbers overflow: {first} + {n} rows"
            ),
            ChunkKeys::Ids(ids) => {
                ensure_data!(ids.len() == n, "{} row numbers for {n} rows", ids.len());
                ensure_data!(
                    ids.iter().all(|&i| i < u64::MAX),
                    "row numbers must be below 2^64 - 1"
                );
            }
        }
        ensure_data!(
            y.len() == n * self.target_width,
            "target length {} != {} rows x {} outputs",
            y.len(),
            n,
            self.target_width
        );
        ensure_data!(
            y.iter().all(|v| v.is_finite()),
            "target contains NaN or infinite values"
        );
        ensure_data!(
            self.bins.n_rows == 0 || sample_weight.is_some() == self.weight.is_some(),
            "sample weights must be given for every chunk of rows or for none"
        );
        if let Some(w) = sample_weight {
            ensure_data!(
                w.len() == n,
                "sample_weight has {} values for {n} rows",
                w.len()
            );
            ensure_data!(
                w.iter().all(|v| v.is_finite() && *v >= 0.0),
                "sample_weight must be finite and >= 0"
            );
        }
        if n == 0 {
            return Ok(());
        }
        plan.binner
            .transform_append(data, &mut self.bins, self.n_jobs)?;
        self.y.extend_from_slice(y);
        if let Some(g) = group {
            self.group.get_or_insert_with(Vec::new).extend_from_slice(g);
        }
        self.keyed = Some(keyed);
        match keys {
            ChunkKeys::Position => self.keys.push_run(self.keys.len() as u64, n),
            ChunkKeys::Start(first) => self.keys.push_run(first, n),
            ChunkKeys::Ids(ids) => self.keys.push_ids(ids),
        }
        match (&mut self.weight, sample_weight) {
            (Some(all), Some(w)) => all.extend_from_slice(w),
            (None, Some(w)) => self.weight = Some(w.to_vec()),
            _ => {}
        }
        Ok(())
    }

    /// Rows held.
    pub fn n_rows(&self) -> usize {
        self.bins.n_rows
    }

    /// Bytes held by the binned rows, targets and weights.
    pub fn memory_bytes(&self) -> usize {
        let bins: usize = self
            .bins
            .n_bins
            .iter()
            .map(|&b| if b <= 256 { 1 } else { 2 })
            .sum::<usize>()
            * self.bins.n_rows;
        bins + 8
            * (self.y.len()
                + self.weight.as_ref().map_or(0, Vec::len)
                + self.group.as_ref().map_or(0, Vec::len))
            + self.keys.memory_bytes()
    }
}

/// Numbers of the rows of a chunk (see [`Shard::push_keyed`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkKeys<'a> {
    /// None: rows are numbered by worker in rank order, then by position.
    Position,
    /// Consecutive numbers from this one.
    Start(u64),
    /// One number per row.
    Ids(&'a [u64]),
}

/// A worker's rows as the models see them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShardData<'a> {
    pub bins: &'a BinnedMatrix,
    pub feature_bins: &'a [FeatureBins],
    pub specs: &'a [FeatureSpec],
    pub y: &'a [f64],
    pub sample_weight: Option<&'a [f64]>,
    /// Query group of every row (ranking).
    pub group: Option<&'a [u64]>,
    /// Numbers of this worker's rows, and rows over every worker.
    pub keys: &'a RowKeys,
    pub total: usize,
    /// Reduce even with one worker (tests).
    pub forced: bool,
}

/// Settings of a distributed fit that are not model parameters.
#[derive(Debug, Clone, Default)]
pub struct FitOptions {
    /// Bytes a worker may use for training (its shard included). `None`: no
    /// limit, as many concurrent trees as threads. Otherwise fewer trees grow at
    /// once, and a worker that cannot grow even one fails before training.
    pub memory_limit: Option<usize>,
    /// Take the distributed code path even with one worker (tests use it to
    /// compare one worker with many).
    pub force_distributed: bool,
    /// A user's early stopping rule (boosting), called by the first worker
    /// only; every worker follows its decision.
    pub stop: Option<crate::metrics::StopHook>,
}

/// Estimated bytes of training: a fixed part and a part per concurrent tree.
fn memory_estimate(cfg: &Config, shard: &Shard) -> (usize, usize) {
    let n = shard.n_rows();
    let (k, tree, max_samples) = match cfg {
        Config::Forest(task, c) => (task.n_outputs(), &c.tree, c.max_samples),
        Config::Boost(c) => (c.loss.n_outputs(), &c.tree, 1.0),
    };
    let s = 2 * k + 1;
    // One histogram of every feature.
    let hist: usize = shard.bins.n_bins.iter().sum::<usize>() * s * 8;
    // Gradients and hessians (+ raw scores for boosting).
    let per_row = match cfg {
        Config::Forest(..) => 16 * k,
        Config::Boost(_) => 24 * k + 8,
    };
    let fixed = shard.memory_bytes() + n * per_row;
    let depth = tree.max_depth.unwrap_or(32).min(64);
    let rows = ((n as f64) * max_samples.max(1.0) * 1.2) as usize * 8;
    let hists = match tree.growth {
        crate::tree::GrowthPolicy::Oblivious => (1usize << depth.min(20)).min(64) * 3 * hist,
        _ => (2 * depth + 2) * hist,
    };
    (fixed, rows + hists)
}

/// Fit `plan`'s model on this worker's `shard`; every worker of `comm` calls it
/// at the same time and gets the same model. `eval` (boosting only) is the same
/// held-out data on every worker. On error every worker is aborted, and errors
/// found while checking the shards (bad targets, too little memory) are
/// reported identically by every worker.
pub fn fit(
    plan: &Plan,
    shard: &Shard,
    eval: Option<crate::api::Eval<'_, '_>>,
    comm: &dyn Communicator,
    opts: &FitOptions,
) -> Result<Model> {
    let failure = Failure::default();
    let mut agreed = false;
    let out = fit_inner(plan, shard, eval, comm, opts, &failure, &mut agreed);
    // Workers that agreed on an error all return it: aborting would only break
    // the exchange the slower ones are still reading.
    if out.is_err() && !agreed {
        comm.abort();
    }
    out
}

/// Bytes of a worker's status before its error message: rows, weight sum,
/// concurrent trees it can afford, whether it has sample weights, whether its
/// rows are numbered (0: no rows, 1: no, 2: yes).
const STATUS: usize = 26;

fn fit_inner(
    plan: &Plan,
    shard: &Shard,
    eval: Option<crate::api::Eval<'_, '_>>,
    comm: &dyn Communicator,
    opts: &FitOptions,
    failure: &Failure,
    agreed: &mut bool,
) -> Result<Model> {
    let mut cfg = Config::parse(&plan.kind, &plan.params)?;
    match &mut cfg {
        Config::Boost(c) => {
            // Rows cannot be held out across workers: an automatic number of
            // trees stops early on the eval set, or falls back to a fixed one.
            **c = c.without_holdout(eval.is_some());
            c.stop_hook = opts.stop.clone();
        }
        Config::Forest(..) if opts.stop.is_some() => {
            return Err(BambooForestError::InvalidParameter(
                "random forests do not stop early (early_stopping is for boosting)".into(),
            ));
        }
        Config::Forest(..) => {}
    }
    let n = shard.n_rows();
    // Local checks, then one exchange so that every worker reports the same
    // first problem instead of a lost connection.
    let mut problem = String::new();
    if let Some(e) = &eval {
        if matches!(cfg, Config::Forest(..)) {
            problem = "eval sets are only used by boosting".into();
        } else if let Err(e) = e.data.check_schema(&plan.specs).and_then(|()| {
            check_sample_weight(e.sample_weight, e.data.n_rows(), "eval sample_weight")
        }) {
            problem = e.to_string();
        }
    }
    if let Config::Boost(c) = &cfg
        && problem.is_empty()
        && let Err(e) = c.loss.validate(&shard.y)
    {
        problem = e.to_string();
    }
    if problem.is_empty() && shard.keyed == Some(true) && shard.keys.has_repeats() {
        problem = "row numbers repeat: each row needs its own number (e.g. its position \
                   in the data set)"
            .into();
    }
    let (fixed, per_tree) = memory_estimate(&cfg, shard);
    let mut lanes = usize::MAX;
    if let Some(limit) = opts.memory_limit
        && problem.is_empty()
    {
        if fixed + per_tree > limit {
            problem = format!(
                "training needs about {} MiB on this worker ({} rows), more than \
                 memory_limit = {} MiB: use more workers or raise the limit",
                (fixed + per_tree) >> 20,
                n,
                limit >> 20
            );
        } else {
            lanes = (limit - fixed) / per_tree.max(1);
        }
    }
    // Concurrent trees: as many as threads (and memory) allow on the most
    // constrained worker, since every worker must assign trees to lanes alike.
    lanes = lanes.min(crate::parallel::resolve_threads(cfg.n_jobs()));
    let weight_sum: f64 = shard.weight.as_ref().map_or(n as f64, |w| w.iter().sum());
    let mut mine = Vec::with_capacity(STATUS + problem.len());
    mine.extend_from_slice(&(n as u64).to_le_bytes());
    mine.extend_from_slice(&weight_sum.to_le_bytes());
    mine.extend_from_slice(&(lanes as u64).to_le_bytes());
    mine.push(u8::from(shard.weight.is_some()));
    mine.push(match shard.keyed {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    });
    mine.extend_from_slice(problem.as_bytes());
    let lane0 = Lane::new(comm, 0, failure);
    let Some(all) = crate::collective::Reducer::gather(&lane0, &mine) else {
        failure.check()?;
        return Err(BambooForestError::Communication(
            "the workers could not exchange their status".into(),
        ));
    };
    let mut counts = Vec::with_capacity(all.len());
    let (mut total_weight, mut weighted) = (0.0, Vec::with_capacity(all.len()));
    let mut keyed = Vec::with_capacity(all.len());
    for (rank, b) in all.iter().enumerate() {
        ensure_data!(b.len() >= STATUS, "worker {rank} sent a malformed status");
        let msg = String::from_utf8_lossy(&b[STATUS..]);
        if !msg.is_empty() {
            *agreed = true;
            let text = format!("worker {rank}: {msg}");
            // Keep the kind of error users act on (bad data vs. parameters).
            return Err(if msg.starts_with("invalid parameter") {
                BambooForestError::InvalidParameter(text)
            } else {
                BambooForestError::InvalidData(text)
            });
        }
        counts.push(u64::from_le_bytes(b[0..8].try_into().expect("8 bytes")));
        total_weight += f64::from_le_bytes(b[8..16].try_into().expect("8 bytes"));
        let theirs = u64::from_le_bytes(b[16..24].try_into().expect("8 bytes"));
        lanes = lanes.min(usize::try_from(theirs).unwrap_or(usize::MAX));
        weighted.push(b[24] == 1);
        keyed.push(b[25]);
    }
    let total: u64 = counts.iter().sum();
    ensure_data!(total > 0, "empty dataset: no worker holds rows");
    let mut holders = weighted
        .iter()
        .zip(&counts)
        .filter(|(_, c)| **c > 0)
        .map(|(w, _)| *w);
    let first = holders.next().unwrap_or(false);
    ensure_data!(
        holders.all(|w| w == first),
        "sample weights must be given on every worker or on none"
    );
    ensure_data!(
        total_weight > 0.0,
        "sample_weight must have a positive value"
    );
    let mut kinds = keyed.iter().filter(|&&k| k != 0);
    let first = kinds.next().copied();
    ensure_data!(
        kinds.all(|&k| Some(k) == first),
        "row numbers must be given on every worker or on none"
    );
    if cfg.ranking() {
        check_groups_unsplit(shard, &lane0, agreed)?;
    }
    // Without numbers, rows are numbered by worker in rank order.
    let shifted;
    let keys = if shard.keyed == Some(true) {
        &shard.keys
    } else {
        shifted = shard.keys.shifted(counts[..comm.rank()].iter().sum());
        &shifted
    };
    let data = ShardData {
        bins: &shard.bins,
        feature_bins: &plan.binner.features,
        specs: &plan.specs,
        y: &shard.y,
        sample_weight: shard.weight.as_deref(),
        group: shard.group.as_deref(),
        keys,
        total: total as usize,
        forced: opts.force_distributed,
    };
    let model = match cfg {
        Config::Forest(task, c) => Model::Forest(RandomForest::fit_shard(
            data, task, &c, comm, failure, lanes,
        )?),
        Config::Boost(c) => {
            let ev = eval.map(|e| EvalSet {
                data: e.data,
                y: e.y,
                sample_weight: e.sample_weight,
                group: e.group,
            });
            Model::Boost(Booster::fit_shard(
                data,
                ev,
                &plan.binner,
                &c,
                comm,
                failure,
            )?)
        }
    };
    failure.check()?;
    Ok(model)
}

/// Ranking: every group must live on one worker (its gradients need all its
/// rows). The workers exchange their sorted group ids and all reach the same
/// verdict.
fn check_groups_unsplit(shard: &Shard, red: &Lane<'_>, agreed: &mut bool) -> Result<()> {
    let mut ids: Vec<u64> = shard.group.clone().unwrap_or_default();
    ids.sort_unstable();
    ids.dedup();
    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let Some(all) = crate::collective::Reducer::gather(red, &bytes) else {
        return Err(BambooForestError::Communication(
            "the workers could not exchange their query groups".into(),
        ));
    };
    // (id, worker) for every worker's groups; a repeated id spans workers.
    let mut seen: Vec<(u64, usize)> = Vec::new();
    for (rank, b) in all.iter().enumerate() {
        seen.extend(
            b.chunks_exact(8)
                .map(|c| (u64::from_le_bytes(c.try_into().expect("8 bytes")), rank)),
        );
    }
    seen.sort_unstable();
    if let Some(w) = seen.windows(2).find(|w| w[0].0 == w[1].0) {
        *agreed = true;
        return Err(BambooForestError::InvalidData(format!(
            "query group {} has rows on workers {} and {}: every row of a group must be \
             on the same worker (partition the rows by group)",
            w[0].0, w[0].1, w[1].1
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
