//! Feature effects: how a model's prediction changes with one input column.
//!
//! For a column `j` and a grid of values `v`, computed on a sample of rows:
//!
//! - *individual conditional expectation* (ICE; Goldstein et al. 2015): the
//!   prediction of every row with column `j` set to each `v`;
//! - *partial dependence* (Friedman 2001) is their mean over the rows. Setting
//!   one column while keeping the others builds rows that may not exist when
//!   columns are correlated (Hooker, Mentch & Zhou 2021);
//! - *accumulated local effects* (ALE; Apley & Zhu 2020) avoid those rows: the
//!   prediction difference across each grid interval is averaged over the
//!   rows that fall in it, then accumulated and centred so the mean over the
//!   rows equals the mean prediction (numerical columns only);
//! - *conditional means*: rows grouped by the grid value nearest their own
//!   value, with their mean prediction and mean target (what the data show,
//!   effects of correlated columns included);
//! - the prediction of every row with column `j` missing.
//!
//! The grid holds the quantiles of the column between two levels (all its
//! distinct values when there are few), or its most frequent categories. Rows
//! are sampled from a seed, so results do not depend on `n_jobs`.
//!
//! ICE curves are summarized as they are computed (mean, quantiles, spread),
//! a few columns at a time, and only a sample of them is kept: memory grows
//! with the number of columns times the curves kept, not with the rows.

use crate::api;
use crate::data::{CategoricalView, ColumnData, Dataset, NumericBuffer, NumericView, TextBuffer};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::importance::{default_scoring, is_classifier};
use crate::io::Model;
use crate::parallel;
use crate::rng::Rng;

/// Prediction views whose effects can be computed (one value per output and
/// row, no extra input).
pub const VIEWS: [&str; 8] = [
    "predict",
    "raw",
    "params",
    "variance",
    "score_samples",
    "decision_function",
    "density",
    "log_density",
];

/// Quantile levels of the ICE curves kept at every grid value.
pub const QUANTILE_LEVELS: [f64; 7] = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95];

/// Most bytes of predictions held at once while computing (the full ICE
/// curves of the columns computed together).
const BATCH_BYTES: usize = 64 << 20;

/// How the grid and the rows are chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Most grid values of a column.
    pub grid_size: usize,
    /// Quantile levels bounding the grid of a numerical column.
    pub lower: f64,
    pub upper: f64,
    /// Most rows the effects are computed on (sampled without replacement).
    pub n_samples: usize,
    /// Most ICE curves kept per column (rows of the sample, drawn from `seed`).
    pub n_ice: usize,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            grid_size: 30,
            lower: 0.025,
            upper: 0.975,
            n_samples: 2000,
            n_ice: 100,
            seed: 0,
        }
    }
}

/// Effects of one column. Matrices are row-major; `k` is the number of
/// outputs of the view and `kt` that of the target.
#[derive(Debug, Clone, PartialEq)]
pub struct Effect {
    /// Index of the column among the feature columns of the data.
    pub column: usize,
    pub categorical: bool,
    /// Grid values (category codes for a categorical column), increasing.
    pub grid: Vec<f64>,
    /// Partial dependence: `G x k` mean of the ICE curves over all rows.
    pub average: Vec<f64>,
    /// `Q x G x k` quantiles of the ICE curves at [`QUANTILE_LEVELS`].
    pub quantiles: Vec<f64>,
    /// `Q x G x k` quantiles of the curves shifted to start at zero (each
    /// curve minus its value at the first grid value).
    pub centered_quantiles: Vec<f64>,
    /// `k` spread of the curves' shapes: each curve shifted to mean zero over
    /// the grid, the standard deviation across rows averaged over the grid.
    pub spread: Vec<f64>,
    /// `m x G x k` ICE curves of the rows `Effects::ice_rows`.
    pub ice: Vec<f64>,
    /// `m x k` predictions of those rows with the column missing.
    pub missing: Vec<f64>,
    /// `k` mean over all rows of the predictions with the column missing,
    /// and their `Q x k` quantiles, plain and minus the curve's first value.
    pub missing_average: Vec<f64>,
    pub missing_quantiles: Vec<f64>,
    pub centered_missing_quantiles: Vec<f64>,
    /// `G x k` accumulated local effects at the grid values, on the scale of
    /// the predictions (empty for a categorical column).
    pub ale: Vec<f64>,
    /// Rows of the sample whose value is nearest each grid value (`G`).
    pub counts: Vec<usize>,
    /// `G x k` mean prediction of those rows (NaN for an empty group).
    pub mean_prediction: Vec<f64>,
    /// `G x kt` mean target of those rows (empty without target).
    pub mean_target: Vec<f64>,
    /// Rows of the sample with the column missing, their mean prediction
    /// (`k`) and mean target (`kt`).
    pub missing_count: usize,
    pub missing_prediction: Vec<f64>,
    pub missing_target: Vec<f64>,
    /// The column's value in every row of the sample (`n`).
    pub values: Vec<f64>,
}

/// Effects of several columns on the same rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Effects {
    /// Sampled rows (indices into the data, increasing).
    pub rows: Vec<usize>,
    /// Rows whose ICE curves are kept (positions in `rows`, increasing).
    pub ice_rows: Vec<usize>,
    /// `n x k` predictions of the sampled rows.
    pub predictions: Vec<f64>,
    pub k: usize,
    /// Outputs of the target (0 without target).
    pub kt: usize,
    pub effects: Vec<Effect>,
}

/// Owned copies of the sampled rows of a dataset.
struct Rows {
    columns: Vec<Vec<f64>>,
    texts: Vec<TextBuffer>,
}

impl Rows {
    fn take(data: &Dataset<'_>, rows: &[usize]) -> Self {
        Self {
            columns: data
                .columns()
                .iter()
                .map(|c| rows.iter().map(|&i| c.value(i)).collect())
                .collect(),
            texts: data
                .texts()
                .iter()
                .map(|(_, t)| TextBuffer::from_values(rows.iter().map(|&i| t.get(i))))
                .collect(),
        }
    }

    /// The rows as a dataset, with column `replace.0` (if any) holding
    /// `replace.1` instead.
    fn dataset<'a>(
        &'a self,
        like: &Dataset<'_>,
        replace: Option<(usize, &'a [f64])>,
    ) -> Result<Dataset<'a>> {
        let mut ds = Dataset::new();
        for (j, ((name, col), own)) in like
            .names()
            .iter()
            .zip(like.columns())
            .zip(&self.columns)
            .enumerate()
        {
            let v: &[f64] = match replace {
                Some((r, values)) if r == j => values,
                _ => own,
            };
            let col = match col {
                ColumnData::Numerical(_) => ColumnData::Numerical(NumericView::from_f64(v)),
                ColumnData::Categorical(c) => ColumnData::Categorical(CategoricalView::new(
                    NumericBuffer::F64(v),
                    0,
                    1,
                    v.len(),
                    c.cardinality,
                )?),
            };
            ds.push(name.clone(), col)?;
        }
        for ((name, _), t) in like.texts().iter().zip(&self.texts) {
            ds.push_text(name.clone(), t.view())?;
        }
        Ok(ds)
    }
}

/// Quantile of sorted `v` at level `q` (linear interpolation).
fn quantile(v: &[f64], q: f64) -> f64 {
    let pos = q * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// Grid of a column over all rows of `data` (see the module docs).
fn grid(col: &ColumnData<'_>, n: usize, opts: &Options) -> Vec<f64> {
    match col {
        ColumnData::Categorical(c) => {
            let mut counts = vec![0usize; c.cardinality as usize];
            for i in 0..n {
                if let Some(code) = c.get(i) {
                    counts[code as usize] += 1;
                }
            }
            let mut seen: Vec<usize> = (0..counts.len()).filter(|&c| counts[c] > 0).collect();
            // Most frequent first (ties by code), then back in code order.
            seen.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
            seen.truncate(opts.grid_size);
            seen.sort_unstable();
            seen.into_iter().map(|c| c as f64).collect()
        }
        ColumnData::Numerical(v) => {
            let mut values: Vec<f64> = (0..n).map(|i| v.get(i)).filter(|x| !x.is_nan()).collect();
            values.sort_by(f64::total_cmp);
            let mut distinct = values.clone();
            distinct.dedup();
            if distinct.len() <= opts.grid_size {
                return distinct;
            }
            let steps = (opts.grid_size - 1).max(1) as f64;
            let mut g: Vec<f64> = (0..opts.grid_size)
                .map(|s| {
                    let q = opts.lower + (opts.upper - opts.lower) * s as f64 / steps;
                    quantile(&values, q)
                })
                .collect();
            g.dedup();
            g
        }
    }
}

/// Group of a value: the nearest grid value (the equal code for categories),
/// `None` when missing or not in the grid.
fn group(x: f64, grid: &[f64], categorical: bool) -> Option<usize> {
    if x.is_nan() || grid.is_empty() {
        return None;
    }
    if categorical {
        return grid.iter().position(|&g| g == x);
    }
    let t = grid.partition_point(|&g| g < x);
    Some(if t == 0 {
        0
    } else if t == grid.len() || x - grid[t - 1] <= grid[t] - x {
        t - 1
    } else {
        t
    })
}

/// Targets as values comparable with the `predict` view: one-hot class codes
/// for classifiers with several probability columns, else the values.
fn encode_target(
    model: &Model,
    view: &str,
    y: &[f64],
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, usize)> {
    ensure_param!(
        view == "predict",
        "a target is compared with the 'predict' view only, not '{view}'"
    );
    let scoring = default_scoring(model).map_err(|_| {
        BambooForestError::InvalidParameter("a target needs a supervised model".into())
    })?;
    ensure_param!(
        !scoring.starts_with("ndcg"),
        "a target is not comparable with ranking scores"
    );
    if is_classifier(model) {
        ensure_data!(y.len() == n, "y has {} values for {n} rows", y.len());
        let classes = k.max(2);
        ensure_data!(
            y.iter()
                .all(|&c| c >= 0.0 && c.fract() == 0.0 && (c as usize) < classes),
            "classification targets must be class codes 0..{classes}"
        );
        if k == 1 {
            return Ok((y.to_vec(), 1));
        }
        let mut out = vec![0.0; n * k];
        for (i, &c) in y.iter().enumerate() {
            out[i * k + c as usize] = 1.0;
        }
        return Ok((out, k));
    }
    ensure_data!(
        y.len() == n * k,
        "y has {} values for {n} rows and {k} outputs",
        y.len()
    );
    Ok((y.to_vec(), k))
}

/// Effects of the feature `columns` of `data` on the `view` of `model` (one of
/// [`VIEWS`]). `target` (one value per row of `data`, or `n_rows x
/// n_outputs`, row-major) adds the mean target of each group; it needs the
/// `predict` view of a supervised model that is not a ranker.
pub fn effects(
    model: &Model,
    data: &Dataset<'_>,
    columns: &[usize],
    view: &str,
    target: Option<&[f64]>,
    opts: &Options,
    n_jobs: i32,
) -> Result<Effects> {
    effects_in_batches(
        model,
        data,
        columns,
        view,
        target,
        opts,
        n_jobs,
        BATCH_BYTES,
    )
}

/// [`effects`], computing together the columns whose full curves fit in
/// `batch_bytes` (at least one).
#[allow(clippy::too_many_arguments)]
fn effects_in_batches(
    model: &Model,
    data: &Dataset<'_>,
    columns: &[usize],
    view: &str,
    target: Option<&[f64]>,
    opts: &Options,
    n_jobs: i32,
    batch_bytes: usize,
) -> Result<Effects> {
    ensure_param!(
        VIEWS.contains(&view),
        "effects are computed on one of the views {VIEWS:?}, not '{view}'"
    );
    ensure_param!(opts.grid_size >= 2, "grid_size must be >= 2");
    ensure_param!(
        0.0 <= opts.lower && opts.lower < opts.upper && opts.upper <= 1.0,
        "the quantile levels must satisfy 0 <= lower < upper <= 1"
    );
    ensure_param!(opts.n_samples >= 1, "n_samples must be >= 1");
    let n_all = data.n_rows();
    ensure_data!(n_all > 0, "effects need at least one row");
    for (a, &j) in columns.iter().enumerate() {
        ensure_param!(
            j < data.n_features(),
            "column index {j} out of range ({} feature columns)",
            data.n_features()
        );
        ensure_param!(!columns[..a].contains(&j), "column {j} repeated");
    }
    let rows: Vec<usize> = if opts.n_samples >= n_all {
        (0..n_all).collect()
    } else {
        let mut r = Rng::new(opts.seed).sample_indices(n_all, opts.n_samples);
        r.sort_unstable();
        r
    };
    let n = rows.len();
    let sample = Rows::take(data, &rows);
    let base = sample.dataset(data, None)?;
    let (predictions, k) = api::predict(model, &base, view, None, n_jobs)?;
    let (target, kt) = match target {
        None => (Vec::new(), 0),
        Some(y) => {
            let (all, kt) = encode_target(model, view, y, n_all, k)?;
            let t = rows
                .iter()
                .flat_map(|&i| all[i * kt..(i + 1) * kt].iter().copied())
                .collect();
            (t, kt)
        }
    };

    // What each column varies: its grid, its values and ALE intervals.
    let mut preps = Vec::with_capacity(columns.len());
    for &j in columns {
        let col = data.column(j);
        let categorical = matches!(col, ColumnData::Categorical(_));
        let grid = grid(col, n_all, opts);
        ensure_data!(
            !grid.is_empty(),
            "column '{}' has no value to vary (all missing)",
            data.names()[j]
        );
        let interval =
            (!categorical && grid.len() >= 2).then(|| ale_intervals(&grid, &sample.columns[j]));
        preps.push((j, categorical, grid, interval));
    }
    let m = opts.n_ice.min(n);
    let ice_rows: Vec<usize> = if m == n {
        (0..n).collect()
    } else {
        let mut r = Rng::new(opts.seed ^ 0x1CE5_EED5).sample_indices(n, m);
        r.sort_unstable();
        r
    };
    let threads = parallel::resolve_threads(n_jobs);
    let mut out = Vec::with_capacity(columns.len());
    let mut preps = preps.into_iter().peekable();
    while preps.peek().is_some() {
        // A few columns at a time, so the full curves stay within batch_bytes.
        let mut batch = Vec::new();
        let mut bytes = 0;
        while let Some(p) = preps.peek() {
            let b = n * (p.2.len() + 3) * k * 8;
            if !batch.is_empty() && bytes + b > batch_bytes {
                break;
            }
            bytes += b;
            batch.push(preps.next().expect("peeked"));
        }
        // One prediction of the sampled rows per task, tasks run in parallel
        // (a sample is often too small to split by rows). Each prediction is
        // computed on one thread, so results do not depend on `n_jobs`.
        let mut tasks = Vec::new();
        for (c, (_, _, grid, interval)) in batch.iter().enumerate() {
            tasks.extend((0..grid.len()).map(|g| Task::Grid(c, g)));
            tasks.push(Task::Missing(c));
            if interval.is_some() {
                tasks.extend([Task::Ale(c, 0), Task::Ale(c, 1)]);
            }
        }
        let results = parallel::map_indexed(tasks.len(), threads, |t| {
            let (c, vals) = match tasks[t] {
                Task::Grid(c, g) => (c, vec![batch[c].2[g]; n]),
                Task::Missing(c) => (c, vec![f64::NAN; n]),
                Task::Ale(c, side) => {
                    let (_, _, grid, interval) = &batch[c];
                    let interval = interval.as_deref().unwrap_or_default();
                    (c, ale_ends(grid, interval, side))
                }
            };
            let ds = sample.dataset(data, Some((batch[c].0, &vals)))?;
            Ok(api::predict(model, &ds, view, None, 1)?.0)
        });
        // Each column's predictions, then their summaries (in parallel too).
        let mut results = results.into_iter();
        let mut next = || -> Result<Vec<f64>> { results.next().expect("one result per task") };
        let mut raw = Vec::with_capacity(batch.len());
        for (_, _, grid, interval) in &batch {
            let by_grid = (0..grid.len())
                .map(|_| next())
                .collect::<Result<Vec<_>>>()?;
            let missing = next()?;
            let ends = match interval {
                Some(_) => Some((next()?, next()?)),
                None => None,
            };
            raw.push((by_grid, missing, ends));
        }
        let done = parallel::map_indexed(batch.len(), threads, |c| {
            let (j, categorical, grid, interval) = &batch[c];
            let (by_grid, missing, ends) = &raw[c];
            let ale = match (interval, ends) {
                (Some(interval), Some((lower, upper))) => {
                    ale_accumulate(grid, interval, lower, upper, &predictions, k)
                }
                _ if *categorical => Vec::new(),
                _ => mean_rows(&predictions, k),
            };
            let curves = Curves::summarize(by_grid, missing, k, &ice_rows);
            let values = sample.columns[*j].clone();
            let groups = Groups::of(&values, grid, *categorical, &predictions, &target, k, kt);
            Effect {
                column: *j,
                categorical: *categorical,
                grid: grid.clone(),
                average: curves.average,
                quantiles: curves.quantiles,
                centered_quantiles: curves.centered_quantiles,
                spread: curves.spread,
                ice: curves.ice,
                missing: curves.missing,
                missing_average: curves.missing_average,
                missing_quantiles: curves.missing_quantiles,
                centered_missing_quantiles: curves.centered_missing_quantiles,
                ale,
                counts: groups.counts,
                mean_prediction: groups.mean_prediction,
                mean_target: groups.mean_target,
                missing_count: groups.missing_count,
                missing_prediction: groups.missing_prediction,
                missing_target: groups.missing_target,
                values,
            }
        });
        out.extend(done);
    }
    Ok(Effects {
        rows,
        ice_rows,
        predictions,
        k,
        kt,
        effects: out,
    })
}

/// Summaries of the ICE curves of one column, from the `n x k` predictions
/// at each grid value and with the column missing.
struct Curves {
    average: Vec<f64>,
    quantiles: Vec<f64>,
    centered_quantiles: Vec<f64>,
    spread: Vec<f64>,
    ice: Vec<f64>,
    missing: Vec<f64>,
    missing_average: Vec<f64>,
    missing_quantiles: Vec<f64>,
    centered_missing_quantiles: Vec<f64>,
}

impl Curves {
    fn summarize(by_grid: &[Vec<f64>], missing: &[f64], k: usize, keep: &[usize]) -> Self {
        let g_len = by_grid.len();
        let n = missing.len() / k.max(1);
        let q_len = QUANTILE_LEVELS.len();
        let mut average = vec![0.0; g_len * k];
        let mut quantiles = vec![0.0; q_len * g_len * k];
        let mut centered_quantiles = vec![0.0; q_len * g_len * k];
        let mut spread = vec![0.0; k];
        let mut missing_average = vec![0.0; k];
        let mut missing_quantiles = vec![0.0; q_len * k];
        let mut centered_missing_quantiles = vec![0.0; q_len * k];
        let mut column = vec![0.0; n];
        let mut shifted = vec![0.0; n];
        // Quantiles of `v` into `out[q * stride + offset]`.
        let put_quantiles = |v: &mut [f64], out: &mut [f64], stride: usize, offset: usize| {
            v.sort_by(f64::total_cmp);
            for (q, &level) in QUANTILE_LEVELS.iter().enumerate() {
                out[q * stride + offset] = quantile(v, level);
            }
        };
        for o in 0..k {
            let first = |i: usize| by_grid[0][i * k + o];
            // Each row's mean over the grid, for the spread of the shapes.
            let row_mean: Vec<f64> = (0..n)
                .map(|i| by_grid.iter().map(|p| p[i * k + o]).sum::<f64>() / g_len as f64)
                .collect();
            let mut spread_sum = 0.0;
            for (g, p) in by_grid.iter().enumerate() {
                let mut sum = 0.0;
                for i in 0..n {
                    column[i] = p[i * k + o];
                    shifted[i] = column[i] - first(i);
                    sum += column[i];
                }
                let mean = sum / n as f64;
                average[g * k + o] = mean;
                // Deviations from the row means, around their mean over rows.
                let dev_mean = mean - row_mean.iter().sum::<f64>() / n as f64;
                let var = (0..n)
                    .map(|i| (column[i] - row_mean[i] - dev_mean).powi(2))
                    .sum::<f64>()
                    / n as f64;
                spread_sum += var.sqrt();
                put_quantiles(&mut column, &mut quantiles, g_len * k, g * k + o);
                put_quantiles(&mut shifted, &mut centered_quantiles, g_len * k, g * k + o);
            }
            spread[o] = spread_sum / g_len as f64;
            let mut sum = 0.0;
            for i in 0..n {
                column[i] = missing[i * k + o];
                shifted[i] = column[i] - first(i);
                sum += column[i];
            }
            missing_average[o] = sum / n as f64;
            put_quantiles(&mut column, &mut missing_quantiles, k, o);
            put_quantiles(&mut shifted, &mut centered_missing_quantiles, k, o);
        }
        let mut ice = Vec::with_capacity(keep.len() * g_len * k);
        let mut kept_missing = Vec::with_capacity(keep.len() * k);
        for &i in keep {
            for p in by_grid {
                ice.extend_from_slice(&p[i * k..(i + 1) * k]);
            }
            kept_missing.extend_from_slice(&missing[i * k..(i + 1) * k]);
        }
        Self {
            average,
            quantiles,
            centered_quantiles,
            spread,
            ice,
            missing: kept_missing,
            missing_average,
            missing_quantiles,
            centered_missing_quantiles,
        }
    }
}

/// Rows grouped by the grid value nearest their own value (see [`group`]):
/// counts, mean prediction and mean target, and those of the missing rows.
struct Groups {
    counts: Vec<usize>,
    mean_prediction: Vec<f64>,
    mean_target: Vec<f64>,
    missing_count: usize,
    missing_prediction: Vec<f64>,
    missing_target: Vec<f64>,
}

impl Groups {
    fn of(
        values: &[f64],
        grid: &[f64],
        categorical: bool,
        predictions: &[f64],
        target: &[f64],
        k: usize,
        kt: usize,
    ) -> Self {
        let g_len = grid.len();
        let mut counts = vec![0usize; g_len];
        let mut mean_prediction = vec![0.0; g_len * k];
        let mut mean_target = vec![0.0; g_len * kt];
        let (mut missing_count, mut missing_prediction, mut missing_target) =
            (0, vec![0.0; k], vec![0.0; kt]);
        for (i, &x) in values.iter().enumerate() {
            let (p, t) = (
                &predictions[i * k..(i + 1) * k],
                &target[i * kt..(i + 1) * kt],
            );
            let (count, mp, mt) = match group(x, grid, categorical) {
                Some(g) => (
                    &mut counts[g],
                    &mut mean_prediction[g * k..(g + 1) * k],
                    &mut mean_target[g * kt..(g + 1) * kt],
                ),
                None if x.is_nan() => (
                    &mut missing_count,
                    &mut missing_prediction[..],
                    &mut missing_target[..],
                ),
                None => continue, // a rare category outside the grid
            };
            *count += 1;
            mp.iter_mut().zip(p).for_each(|(a, b)| *a += b);
            mt.iter_mut().zip(t).for_each(|(a, b)| *a += b);
        }
        let average = |sums: &mut [f64], count: usize| {
            let c = count as f64;
            sums.iter_mut()
                .for_each(|s| *s = if count == 0 { f64::NAN } else { *s / c });
        };
        for g in 0..g_len {
            average(&mut mean_prediction[g * k..(g + 1) * k], counts[g]);
            average(&mut mean_target[g * kt..(g + 1) * kt], counts[g]);
        }
        average(&mut missing_prediction, missing_count);
        average(&mut missing_target, missing_count);
        Self {
            counts,
            mean_prediction,
            mean_target,
            missing_count,
            missing_prediction,
            missing_target,
        }
    }
}

/// A prediction of the sampled rows with one column replaced, by column (an
/// index into the prepared columns).
#[derive(Debug, Clone, Copy)]
enum Task {
    /// The column set to grid value `g`.
    Grid(usize, usize),
    /// The column missing.
    Missing(usize),
    /// Every row's column at the lower (0) or upper (1) end of its ALE interval.
    Ale(usize, usize),
}

/// Mean of `n x k` values over the rows (`k`).
fn mean_rows(v: &[f64], k: usize) -> Vec<f64> {
    let n = v.len() / k.max(1);
    (0..k)
        .map(|o| (0..n).map(|i| v[i * k + o]).sum::<f64>() / n.max(1) as f64)
        .collect()
}

/// ALE interval `t` of every value (`grid` has at least two values): the
/// interval `(grid[t-1], grid[t]]` that holds it, rows below the grid in the
/// first interval and above it in the last; `None` when missing.
fn ale_intervals(grid: &[f64], values: &[f64]) -> Vec<Option<usize>> {
    let last = grid.len() - 1;
    values
        .iter()
        .map(|&x| (!x.is_nan()).then(|| grid.partition_point(|&g| g < x).clamp(1, last)))
        .collect()
}

/// Every row's value at the lower (`side` 0) or upper (1) end of its interval
/// (the first grid value for missing rows, whose predictions are not used).
fn ale_ends(grid: &[f64], interval: &[Option<usize>], side: usize) -> Vec<f64> {
    interval
        .iter()
        .map(|t| t.map_or(grid[0], |t| grid[t - 1 + side]))
        .collect()
}

/// Accumulated local effects at the `grid` values (`G x k`) from the
/// predictions of the rows at the `lower` and `upper` ends of their
/// intervals. The local effect of an interval is the mean difference between
/// its two ends over its rows; their running sum is centred so that its mean
/// over the rows (each at the midpoint of its interval) is the mean of
/// `predictions`.
fn ale_accumulate(
    grid: &[f64],
    interval: &[Option<usize>],
    lower: &[f64],
    upper: &[f64],
    predictions: &[f64],
    k: usize,
) -> Vec<f64> {
    let g_len = grid.len();
    let mean_prediction = mean_rows(predictions, k);
    let mut local = vec![0.0; g_len * k];
    let mut counts = vec![0usize; g_len];
    for (i, t) in interval.iter().enumerate() {
        if let Some(t) = *t {
            counts[t] += 1;
            for o in 0..k {
                local[t * k + o] += upper[i * k + o] - lower[i * k + o];
            }
        }
    }
    let mut out = vec![0.0; g_len * k];
    for t in 1..g_len {
        for o in 0..k {
            let step = if counts[t] == 0 {
                0.0
            } else {
                local[t * k + o] / counts[t] as f64
            };
            out[t * k + o] = out[(t - 1) * k + o] + step;
        }
    }
    let total: usize = counts.iter().sum();
    for o in 0..k {
        let centre = if total == 0 {
            0.0
        } else {
            (1..g_len)
                .map(|t| counts[t] as f64 * (out[(t - 1) * k + o] + out[t * k + o]) / 2.0)
                .sum::<f64>()
                / total as f64
        };
        for t in 0..g_len {
            out[t * k + o] += mean_prediction[o] - centre;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(kind: &str, x: &[f64], y: &[f64], cols: usize, params: &str) -> Model {
        let ds = Dataset::from_row_major_f64(x, y.len(), cols).unwrap();
        api::fit(kind, &ds, Some(y), None, None, None, None, params, None).unwrap()
    }

    /// y = 3 a + b², with a and b uniform on [0, 1] and c noise.
    fn data(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Rng::new(5);
        let mut x = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let (a, b, c) = (rng.next_f64(), rng.next_f64(), rng.next_f64());
            x.extend([a, b, c]);
            y.push(3.0 * a + b * b);
        }
        (x, y)
    }

    #[test]
    fn grid_takes_quantiles_distinct_values_and_frequent_categories() {
        let opts = Options {
            grid_size: 5,
            lower: 0.0,
            upper: 1.0,
            ..Options::default()
        };
        let v: Vec<f64> = (0..101).map(f64::from).collect();
        let col = ColumnData::Numerical(NumericView::from_f64(&v));
        assert_eq!(grid(&col, 101, &opts), vec![0.0, 25.0, 50.0, 75.0, 100.0]);
        let few = [1.0, f64::NAN, 3.0, 1.0, 2.0];
        let col = ColumnData::Numerical(NumericView::from_f64(&few));
        assert_eq!(grid(&col, 5, &opts), vec![1.0, 2.0, 3.0]);
        let codes = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5, 6, 6, 6, -1];
        let col = ColumnData::Categorical(CategoricalView::from_i32(&codes, 8));
        let two = Options {
            grid_size: 3,
            ..opts
        };
        assert_eq!(grid(&col, codes.len(), &two), vec![2.0, 3.0, 6.0]);
    }

    #[test]
    fn groups_go_to_the_nearest_grid_value() {
        let g = [0.0, 1.0, 3.0];
        let at = |x| group(x, &g, false);
        assert_eq!(
            [at(-5.0), at(0.4), at(0.6), at(2.0), at(2.1), at(9.0)],
            [Some(0), Some(0), Some(1), Some(1), Some(2), Some(2)]
        );
        assert_eq!(group(f64::NAN, &g, false), None);
        assert_eq!(group(3.0, &g, true), Some(2));
        assert_eq!(group(2.0, &g, true), None);
    }

    #[test]
    fn effects_recover_an_additive_function() {
        let (x, y) = data(2000);
        let model = fit("boost", &x, &y, 3, r#"{"n_iter":200}"#);
        let ds = Dataset::from_row_major_f64(&x, 2000, 3).unwrap();
        let opts = Options {
            n_samples: 500,
            ..Options::default()
        };
        let run = |n_jobs, batch| {
            effects_in_batches(
                &model,
                &ds,
                &[0, 1, 2],
                "predict",
                Some(&y),
                &opts,
                n_jobs,
                batch,
            )
        };
        let e = run(1, BATCH_BYTES).unwrap();
        // Debug output, as empty groups hold NaN. One column per batch too.
        let same = format!("{e:?}");
        assert_eq!(same, format!("{:?}", run(4, BATCH_BYTES).unwrap()));
        assert_eq!(same, format!("{:?}", run(3, 1).unwrap()));
        assert_eq!(e.rows.len(), 500);
        assert_eq!(e.ice_rows.len(), 100);
        assert!(e.ice_rows.windows(2).all(|w| w[0] < w[1]) && e.ice_rows[99] < 500);
        assert_eq!((e.k, e.kt), (1, 1));
        let n = 500;
        for (eff, slope) in e.effects.iter().zip([3.0, 1.0, 0.0]) {
            let g = eff.grid.len();
            assert!(g > 20 && eff.ale.len() == g && eff.counts.iter().sum::<usize>() == n);
            assert_eq!((eff.ice.len(), eff.missing.len()), (100 * g, 100));
            let pdp = &eff.average;
            let (rise, ale_rise) = (pdp[g - 1] - pdp[0], eff.ale[g - 1] - eff.ale[0]);
            let span = (eff.grid[g - 1] - eff.grid[0]) * slope;
            // b² rises by about b_hi² - b_lo² over the grid.
            let expected = if slope == 1.0 {
                eff.grid[g - 1].powi(2) - eff.grid[0].powi(2)
            } else {
                span
            };
            assert!((rise - expected).abs() < 0.25, "pdp {rise} vs {expected}");
            assert!(
                (ale_rise - expected).abs() < 0.25,
                "ale {ale_rise} vs {expected}"
            );
        }
        // Means of the ALE over the rows and of the predictions agree.
        let a = &e.effects[0];
        let mean_pred = e.predictions.iter().sum::<f64>() / n as f64;
        let ale_mean = a
            .values
            .iter()
            .map(|&v| a.ale[group(v, &a.grid, false).unwrap()])
            .sum::<f64>()
            / n as f64;
        assert!(
            (ale_mean - mean_pred).abs() < 0.1,
            "{ale_mean} vs {mean_pred}"
        );
        // Conditional means follow the target.
        let mid = a.grid.len() / 2;
        assert!((a.mean_prediction[mid] - a.mean_target[mid]).abs() < 0.3);
        assert_eq!(a.missing_count, 0);
        assert!(a.missing_prediction[0].is_nan());
        // c is noise: flat curves, little spread; a adds the same to every row.
        assert!(e.effects[2].spread[0] < 0.05 && e.effects[0].spread[0] < 0.1);
    }

    #[test]
    fn summaries_match_the_full_curves() {
        let (x, y) = data(300);
        let model = fit("forest", &x, &y, 3, r#"{"n_trees":10}"#);
        let ds = Dataset::from_row_major_f64(&x, 300, 3).unwrap();
        let all = Options {
            n_ice: 1000,
            grid_size: 8,
            ..Options::default()
        };
        let e = effects(&model, &ds, &[1], "predict", None, &all, 2).unwrap();
        let eff = &e.effects[0];
        let (n, g) = (300, eff.grid.len());
        assert_eq!(e.ice_rows, (0..n).collect::<Vec<_>>());
        assert_eq!((eff.ice.len(), eff.missing.len()), (n * g, n));
        let curve = |i: usize, t: usize| eff.ice[i * g + t];
        let sorted = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v
        };
        let mut spread = 0.0;
        for t in 0..g {
            let col: Vec<f64> = (0..n).map(|i| curve(i, t)).collect();
            let mean = col.iter().sum::<f64>() / n as f64;
            assert!((eff.average[t] - mean).abs() < 1e-12);
            let (plain, shifted) = (
                sorted(col.clone()),
                sorted((0..n).map(|i| curve(i, t) - curve(i, 0)).collect()),
            );
            for (q, &level) in QUANTILE_LEVELS.iter().enumerate() {
                assert_eq!(eff.quantiles[q * g + t], quantile(&plain, level));
                assert_eq!(eff.centered_quantiles[q * g + t], quantile(&shifted, level));
            }
            let dev: Vec<f64> = (0..n)
                .map(|i| curve(i, t) - (0..g).map(|s| curve(i, s)).sum::<f64>() / g as f64)
                .collect();
            let dm = dev.iter().sum::<f64>() / n as f64;
            spread += (dev.iter().map(|d| (d - dm).powi(2)).sum::<f64>() / n as f64).sqrt();
        }
        assert!((eff.spread[0] - spread / g as f64).abs() < 1e-12);
        let miss = sorted(eff.missing.clone());
        assert!((eff.missing_average[0] - miss.iter().sum::<f64>() / n as f64).abs() < 1e-12);
        assert_eq!(eff.missing_quantiles[1], quantile(&miss, 0.1));
        let cm = sorted((0..n).map(|i| eff.missing[i] - curve(i, 0)).collect());
        assert_eq!(eff.centered_missing_quantiles[5], quantile(&cm, 0.9));
        // Kept curves are those of the full computation.
        let few = Options { n_ice: 7, ..all };
        let f = effects(&model, &ds, &[1], "predict", None, &few, 1).unwrap();
        assert_eq!(f.ice_rows.len(), 7);
        for (r, &i) in f.ice_rows.iter().enumerate() {
            assert_eq!(
                f.effects[0].ice[r * g..(r + 1) * g],
                eff.ice[i * g..(i + 1) * g]
            );
        }
        assert_eq!(f.effects[0].quantiles, eff.quantiles);
        let none = Options { n_ice: 0, ..all };
        let z = effects(&model, &ds, &[1], "predict", None, &none, 1).unwrap();
        assert!(z.ice_rows.is_empty() && z.effects[0].ice.is_empty());
    }

    #[test]
    fn ale_follows_the_data_where_partial_dependence_extrapolates() {
        // f(x1, x2) = x1 x2 with x2 = x1: along the data the effect of x1 is
        // x1² / 2 (ALE), while partial dependence pairs every x1 with every
        // x2 and gives x1 E[x2] = x1 / 2.
        let mut rng = Rng::new(2);
        let x: Vec<f64> = (0..4000).map(|_| rng.next_f64()).collect();
        let f = |vals: &[f64]| -> Result<Vec<f64>> {
            Ok(vals.iter().zip(&x).map(|(v, x2)| v * x2).collect())
        };
        let predictions = f(&x).unwrap();
        let grid: Vec<f64> = (0..=10).map(|t| f64::from(t) / 10.0).collect();
        let interval = ale_intervals(&grid, &x);
        let (lower, upper) = (
            f(&ale_ends(&grid, &interval, 0)).unwrap(),
            f(&ale_ends(&grid, &interval, 1)).unwrap(),
        );
        let a = ale_accumulate(&grid, &interval, &lower, &upper, &predictions, 1);
        for (t, g) in grid.iter().enumerate() {
            assert!(
                (a[t] - a[0] - g * g / 2.0).abs() < 0.01,
                "{t}: {}",
                a[t] - a[0]
            );
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let centred: Vec<f64> = x
            .iter()
            .map(|&v| {
                let t = grid.partition_point(|&g| g < v).clamp(1, 10);
                (a[t - 1] + a[t]) / 2.0
            })
            .collect();
        assert!((mean(&centred) - mean(&predictions)).abs() < 1e-9);
        // Partial dependence at x1 = 0.5 is 0.25 above its value at 0; ALE 0.125.
        let pdp = |g: f64| mean(&f(&vec![g; x.len()]).unwrap());
        assert!((pdp(0.5) - pdp(0.0) - 0.25).abs() < 0.01);
        assert!((a[5] - a[0] - 0.125).abs() < 0.01);
    }

    #[test]
    fn classifiers_categories_missing_values_and_checks() {
        // Category 2 raises the probability of class 1; column 1 has missing values.
        let mut rng = Rng::new(9);
        let n = 600;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..n {
            let c = (i % 4) as f64;
            let v = if i % 10 == 0 {
                f64::NAN
            } else {
                rng.next_f64()
            };
            x.extend([c, v]);
            y.push(f64::from(u8::from(c == 2.0 || rng.next_f64() < 0.1)));
        }
        let codes: Vec<i32> = x.iter().step_by(2).map(|&c| c as i32).collect();
        let num: Vec<f64> = x.iter().skip(1).step_by(2).copied().collect();
        let mut ds = Dataset::new();
        ds.push(
            "cat",
            ColumnData::Categorical(CategoricalView::from_i32(&codes, 4)),
        )
        .unwrap();
        ds.push("num", ColumnData::Numerical(NumericView::from_f64(&num)))
            .unwrap();
        let model = api::fit(
            "forest",
            &ds,
            Some(&y),
            None,
            None,
            None,
            None,
            r#"{"n_trees":20,"task":"classification","n_outputs":2}"#,
            None,
        )
        .unwrap();
        let e = effects(
            &model,
            &ds,
            &[0, 1],
            "predict",
            Some(&y),
            &Options::default(),
            1,
        )
        .unwrap();
        assert_eq!((e.k, e.kt), (2, 2));
        let cat = &e.effects[0];
        assert!(cat.categorical && cat.ale.is_empty());
        assert_eq!(cat.grid, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(cat.counts, vec![150; 4]);
        // Class 1 is (almost) certain for category 2; targets are one-hot.
        assert!(cat.mean_target[2 * 2 + 1] == 1.0 && cat.mean_prediction[2 * 2 + 1] > 0.8);
        assert!(cat.average[2 * 2 + 1] > 0.8, "{}", cat.average[5]);
        assert_eq!(cat.quantiles.len(), QUANTILE_LEVELS.len() * 4 * 2);
        let eff = &e.effects[1];
        assert_eq!(eff.missing_count, 60);
        assert!((eff.missing_target.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(eff.missing.iter().all(|p| p.is_finite()));
        assert!(eff.missing_average.iter().all(|p| p.is_finite()));

        let opts = Options::default();
        let bad = |cols: &[usize], view, t: Option<&[f64]>, o: &Options| {
            effects(&model, &ds, cols, view, t, o, 1).is_err()
        };
        assert!(bad(&[2], "predict", None, &opts));
        assert!(bad(&[0, 0], "predict", None, &opts));
        assert!(bad(&[0], "leaves", None, &opts));
        assert!(bad(&[0], "density", None, &opts)); // not a view of a forest
        let wrong: Vec<f64> = y.iter().map(|v| v + 5.0).collect();
        assert!(bad(&[0], "predict", Some(&wrong), &opts));
        for o in [
            Options {
                grid_size: 1,
                ..opts
            },
            Options {
                lower: 0.6,
                upper: 0.5,
                ..opts
            },
            Options {
                n_samples: 0,
                ..opts
            },
        ] {
            assert!(bad(&[0], "predict", None, &o));
        }
        let iso = fit("isolation", &num, &y, 1, "{}");
        let one = Dataset::from_row_major_f64(&num, n, 1).unwrap();
        assert!(effects(&iso, &one, &[0], "score_samples", None, &opts, 1).is_ok());
        assert!(effects(&iso, &one, &[0], "score_samples", Some(&y), &opts, 1).is_err());
    }
}
