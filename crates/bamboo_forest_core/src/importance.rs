//! Feature importance: model scores, permutation importance and per-tree gain
//! importances.
//!
//! Permutation importance (Breiman 2001; Fisher, Rudin & Dominici 2019) is the
//! drop of a score when the values of one input column, or of a group of
//! columns permuted together, are shuffled across rows: the column's link
//! with the target is broken while its distribution is kept. It works on the
//! *input* columns, so a text column or the coordinates behind derived
//! geographic features are permuted as a whole, and it needs only
//! predictions, so it applies to every supervised model.
//!
//! Gain importances (mean decrease in impurity) are the split gains of every
//! tree, normalised per tree; the models' `feature_importances` are their
//! normalised mean, and [`tree_importances`] gives them tree by tree.

use crate::api;
use crate::data::{
    CategoricalView, ColumnData, Dataset, NumericBuffer, NumericView, TextBuffer,
    check_sample_weight,
};
use crate::error::{BambooForestError, Result, ensure_data, ensure_param};
use crate::io::Model;
use crate::metrics::Metric;
use crate::models::forest::ForestTask;
use crate::objective::rank::Groups;
use crate::rng::Rng;
use crate::tree::TreeModel;

/// What a model is scored with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scoring {
    /// An evaluation metric on the `predict` view (probabilities for
    /// classifiers, the mean for probabilistic regression).
    Metric(Metric),
    /// Mean log-likelihood of probabilistic regression (higher is better).
    LogLikelihood,
    /// Mean CRPS of probabilistic regression (lower is better).
    Crps,
}

impl Scoring {
    /// Parse a scoring name: any [`Metric`] name, `log_likelihood` or `crps`.
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "log_likelihood" => Self::LogLikelihood,
            "crps" => Self::Crps,
            _ => Self::Metric(Metric::parse(name)?),
        })
    }

    /// True if larger scores are better.
    pub fn higher_is_better(&self) -> bool {
        match self {
            Self::Metric(m) => m.higher_is_better(),
            Self::LogLikelihood => true,
            Self::Crps => false,
        }
    }
}

/// Targets of the rows a model is scored on.
#[derive(Debug, Clone, Copy)]
pub struct Target<'a> {
    /// One value per row (class codes for classifiers), or `n_rows x n_outputs`
    /// values, row-major, for multi-output regression.
    pub y: &'a [f64],
    pub sample_weight: Option<&'a [f64]>,
    /// Query group of every row (ranking metrics only).
    pub group: Option<&'a [u64]>,
}

fn inner(model: &Model) -> &Model {
    match model {
        Model::Pipeline(p) => inner(&p.model),
        m => m,
    }
}

pub(crate) fn is_classifier(model: &Model) -> bool {
    match inner(model) {
        Model::Forest(m) => matches!(m.task, ForestTask::Classification { .. }),
        Model::Boost(m) => m.loss.is_classification(),
        _ => false,
    }
}

/// The scoring of the estimators' `score`: accuracy for classifiers, R² for
/// regressors, NDCG@10 for rankers, the mean log-likelihood for
/// probabilistic regression.
pub fn default_scoring(model: &Model) -> Result<&'static str> {
    Ok(match inner(model) {
        Model::Forest(m) => match m.task {
            ForestTask::Classification { .. } => "accuracy",
            ForestTask::Regression { .. } => "r2",
        },
        Model::Boost(m) if m.loss.is_ranking() => "ndcg@10",
        Model::Boost(m) if m.loss.is_classification() => "accuracy",
        Model::Boost(_) => "r2",
        Model::ProbReg(_) => "log_likelihood",
        _ => {
            return Err(BambooForestError::InvalidParameter(format!(
                "scores need a supervised model, not a '{}' model",
                api::kind(model)
            )));
        }
    })
}

fn weighted_mean(v: &[f64], w: Option<&[f64]>) -> f64 {
    match w {
        None => v.iter().sum::<f64>() / v.len().max(1) as f64,
        Some(w) => {
            let sw: f64 = w.iter().sum();
            v.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw.max(f64::MIN_POSITIVE)
        }
    }
}

fn check_target(target: &Target<'_>, n: usize, scoring: &Scoring) -> Result<()> {
    check_sample_weight(target.sample_weight, n, "sample_weight")?;
    ensure_data!(n > 0, "scores need at least one row");
    if let Scoring::Metric(m) = scoring {
        if m.is_ranking() {
            let g = target.group.ok_or_else(|| {
                BambooForestError::InvalidData(format!(
                    "the ranking metric '{}' needs the query group of every row",
                    m.name()
                ))
            })?;
            ensure_data!(g.len() == n, "group has {} values for {n} rows", g.len());
        }
    }
    Ok(())
}

/// Score `model` on `data` against `target` (see [`Scoring`]).
pub fn score(
    model: &Model,
    data: &Dataset<'_>,
    target: &Target<'_>,
    scoring: &Scoring,
    n_jobs: i32,
) -> Result<f64> {
    let n = data.n_rows();
    check_target(target, n, scoring)?;
    default_scoring(model)?; // supervised models only
    let (y, w) = (target.y, target.sample_weight);
    let metric = match *scoring {
        Scoring::LogLikelihood | Scoring::Crps => {
            ensure_param!(
                matches!(inner(model), Model::ProbReg(_)),
                "log_likelihood and crps score probabilistic regression only"
            );
            ensure_data!(y.len() == n, "y has {} values for {n} rows", y.len());
            let view = if *scoring == Scoring::Crps {
                "crps"
            } else {
                "nll"
            };
            let (v, _) = api::predict(model, data, view, Some(y), n_jobs)?;
            let mean = weighted_mean(&v, w);
            return Ok(if *scoring == Scoring::Crps {
                mean
            } else {
                -mean
            });
        }
        Scoring::Metric(m) => m,
    };
    let (pred, k) = api::predict(model, data, "predict", None, n_jobs)?;
    if metric.is_ranking() {
        ensure_data!(y.len() == n, "y has {} values for {n} rows", y.len());
        let groups = Groups::new(target.group.unwrap_or_default(), None, w)?;
        return Ok(metric.evaluate_ranking(y, &pred, &groups));
    }
    let for_classes = matches!(
        metric,
        Metric::LogLoss | Metric::MultiLogLoss | Metric::Accuracy | Metric::Auc
    );
    if is_classifier(model) {
        ensure_param!(
            for_classes,
            "'{}' is not a classification metric (use accuracy, log_loss or auc)",
            metric.name()
        );
        ensure_data!(y.len() == n, "y has {} values for {n} rows", y.len());
        ensure_data!(
            y.iter()
                .all(|&c| c >= 0.0 && c.fract() == 0.0 && (c as usize) < k.max(2)),
            "classification targets must be class codes 0..{}",
            k.max(2)
        );
        ensure_param!(
            metric != Metric::Auc || k <= 2,
            "auc scores binary classifiers only"
        );
        let metric = match (metric, k) {
            (Metric::LogLoss, k) if k > 1 => Metric::MultiLogLoss,
            (Metric::MultiLogLoss, 1) => Metric::LogLoss,
            (m, _) => m,
        };
        return Ok(metric.evaluate(y, &pred, k, w));
    }
    ensure_param!(
        !for_classes,
        "'{}' scores classifiers; this model is a regressor",
        metric.name()
    );
    if k == 1 {
        ensure_data!(y.len() == n, "y has {} values for {n} rows", y.len());
        return Ok(metric.evaluate(y, &pred, 1, w));
    }
    // Several outputs: the mean of the metric over the outputs.
    ensure_data!(
        y.len() == n * k,
        "y has {} values for {n} rows and {k} outputs",
        y.len()
    );
    let mut total = 0.0;
    for j in 0..k {
        let yj: Vec<f64> = (0..n).map(|i| y[i * k + j]).collect();
        let pj: Vec<f64> = (0..n).map(|i| pred[i * k + j]).collect();
        total += metric.evaluate(&yj, &pj, 1, w);
    }
    Ok(total / k as f64)
}

/// Result of [`permutation`].
#[derive(Debug, Clone, PartialEq)]
pub struct Permutation {
    /// Score on the unpermuted data.
    pub baseline: f64,
    /// Score with each group permuted: `n_groups x n_repeats`, row-major.
    pub scores: Vec<f64>,
    pub higher_is_better: bool,
}

impl Permutation {
    /// Importances: the score drop of every permutation (`n_groups x
    /// n_repeats`, row-major), positive when permuting hurts the model.
    pub fn importances(&self) -> Vec<f64> {
        let sign = if self.higher_is_better { 1.0 } else { -1.0 };
        self.scores
            .iter()
            .map(|s| sign * (self.baseline - s))
            .collect()
    }
}

enum Shuffled {
    Values(Vec<f64>),
    Text(TextBuffer),
}

/// `data` with the columns `members` (indices into the feature columns, then
/// the text columns) permuted by `perm`. The permuted columns are copies held
/// by `owned`; the others stay borrowed.
fn permuted<'o>(
    data: &Dataset<'o>,
    members: &[usize],
    perm: &[usize],
    owned: &'o mut Vec<(usize, Shuffled)>,
) -> Result<Dataset<'o>> {
    let n_features = data.n_features();
    owned.clear();
    for &j in members {
        owned.push(if j < n_features {
            let c = data.column(j);
            (
                j,
                Shuffled::Values(perm.iter().map(|&i| c.value(i)).collect()),
            )
        } else {
            let t = &data.texts()[j - n_features].1;
            let values = perm.iter().map(|&i| t.get(i));
            (j, Shuffled::Text(TextBuffer::from_values(values)))
        });
    }
    let owned: &'o [(usize, Shuffled)] = owned;
    let find = |j: usize| owned.iter().find(|(m, _)| *m == j).map(|(_, s)| s);
    let mut ds = Dataset::new();
    for (j, (name, col)) in data.names().iter().zip(data.columns()).enumerate() {
        let col = match (find(j), col) {
            (Some(Shuffled::Values(v)), ColumnData::Numerical(_)) => {
                ColumnData::Numerical(NumericView::from_f64(v))
            }
            (Some(Shuffled::Values(v)), ColumnData::Categorical(c)) => ColumnData::Categorical(
                CategoricalView::new(NumericBuffer::F64(v), 0, 1, v.len(), c.cardinality)?,
            ),
            _ => *col,
        };
        ds.push(name.clone(), col)?;
    }
    for (t, (name, view)) in data.texts().iter().enumerate() {
        let view = match find(n_features + t) {
            Some(Shuffled::Text(b)) => b.view(),
            _ => *view,
        };
        ds.push_text(name.clone(), view)?;
    }
    Ok(ds)
}

/// Permutation importance of `groups` of input columns: every group is
/// permuted `n_repeats` times (its columns by the same permutation, so they
/// keep their joint distribution) and the model rescored. Indices address the
/// feature columns of `data`, then its text columns. Permutations are drawn
/// from `seed`, the group and the repeat only, so results do not depend on
/// `n_jobs`.
#[allow(clippy::too_many_arguments)]
pub fn permutation(
    model: &Model,
    data: &Dataset<'_>,
    target: &Target<'_>,
    scoring: &Scoring,
    groups: &[Vec<usize>],
    n_repeats: usize,
    seed: u64,
    n_jobs: i32,
) -> Result<Permutation> {
    ensure_param!(n_repeats >= 1, "n_repeats must be >= 1");
    let n_columns = data.n_features() + data.texts().len();
    for g in groups {
        ensure_param!(!g.is_empty(), "every group needs at least one column");
        for (a, &j) in g.iter().enumerate() {
            ensure_param!(
                j < n_columns,
                "column index {j} out of range ({n_columns} columns)"
            );
            ensure_param!(!g[..a].contains(&j), "column {j} repeated in a group");
        }
    }
    let baseline = score(model, data, target, scoring, n_jobs)?;
    let n = data.n_rows();
    let mut scores = Vec::with_capacity(groups.len() * n_repeats);
    let mut owned = Vec::new();
    let mut perm: Vec<usize> = (0..n).collect();
    for (gi, g) in groups.iter().enumerate() {
        for r in 0..n_repeats {
            perm.iter_mut().enumerate().for_each(|(i, p)| *p = i);
            Rng::new(seed)
                .fork((gi * n_repeats + r) as u64)
                .shuffle(&mut perm);
            let ds = permuted(data, g, &perm, &mut owned)?;
            scores.push(score(model, &ds, target, scoring, n_jobs)?);
        }
    }
    Ok(Permutation {
        baseline,
        scores,
        higher_is_better: scoring.higher_is_better(),
    })
}

/// Gain importances of every tree, normalised to sum to one per tree (zero for
/// a tree without split), as `n_trees x n_features` values, row-major, over the
/// model's features. Columns derived by categorical encodings credit their
/// source features (a combination shares its gain equally), as
/// `feature_importances` does: their normalised mean is that attribute.
pub fn tree_importances(model: &Model) -> Result<(Vec<f64>, usize)> {
    let (trees, n_features, sources): (&[TreeModel], usize, Option<Vec<Vec<usize>>>) =
        match inner(model) {
            Model::Forest(m) => (&m.trees, m.specs.len(), None),
            Model::Boost(m) => (
                &m.trees,
                m.specs.len(),
                Some(m.cat_encoding.column_sources(m.specs.len())),
            ),
            Model::ProbReg(m) => (&m.trees, m.specs.len(), None),
            Model::Causal(m) => (&m.trees, m.specs.len(), None),
            Model::Survival(m) => (&m.trees, m.specs.len(), None),
            other => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "gain importances need a supervised tree model, not a '{}' model",
                    api::kind(other)
                )));
            }
        };
    let n_columns = sources.as_ref().map_or(n_features, Vec::len);
    let mut out = vec![0.0; trees.len() * n_features];
    let mut tmp = vec![0.0; n_columns];
    for (t, row) in trees.iter().zip(out.chunks_mut(n_features.max(1))) {
        tmp.iter_mut().for_each(|v| *v = 0.0);
        t.add_gain_importance(&mut tmp);
        let total: f64 = tmp.iter().sum();
        if total <= 0.0 {
            continue;
        }
        match &sources {
            None => row.iter_mut().zip(&tmp).for_each(|(o, g)| *o = g / total),
            Some(src) => {
                for (g, s) in tmp.iter().zip(src) {
                    for &f in s {
                        row[f] += g / total / s.len() as f64;
                    }
                }
            }
        }
    }
    Ok((out, n_features))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TextBuffer;

    fn regression(n: usize) -> (Vec<f64>, Vec<f64>) {
        // y depends strongly on column 0, weakly on column 1, not on column 2.
        let mut rng = Rng::new(3);
        let mut x = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let (a, b, c) = (rng.next_f64(), rng.next_f64(), rng.next_f64());
            x.extend([a, b, c]);
            y.push(4.0 * a + 0.5 * b + 0.0 * c);
        }
        (x, y)
    }

    fn fit(kind: &str, x: &[f64], y: &[f64], params: &str) -> Model {
        let ds = Dataset::from_row_major_f64(x, y.len(), x.len() / y.len()).unwrap();
        api::fit(kind, &ds, Some(y), None, None, None, None, params, None).unwrap()
    }

    #[test]
    fn permutation_ranks_columns_by_their_effect_and_is_deterministic() {
        let (x, y) = regression(400);
        let model = fit("forest", &x, &y, r#"{"n_trees":20,"task":"regression"}"#);
        let ds = Dataset::from_row_major_f64(&x, 400, 3).unwrap();
        let target = Target {
            y: &y,
            sample_weight: None,
            group: None,
        };
        let scoring = Scoring::parse(default_scoring(&model).unwrap()).unwrap();
        let groups = vec![vec![0], vec![1], vec![2]];
        let run = |n_jobs| permutation(&model, &ds, &target, &scoring, &groups, 4, 7, n_jobs);
        let p = run(1).unwrap();
        assert_eq!(p, run(4).unwrap());
        assert!(p.baseline > 0.9, "baseline R² {}", p.baseline);
        let imp = p.importances();
        let mean = |g: usize| imp[g * 4..(g + 1) * 4].iter().sum::<f64>() / 4.0;
        assert!(mean(0) > 1.0, "{}", mean(0));
        assert!(mean(0) > mean(1) && mean(1) > mean(2));
        assert!(mean(2).abs() < 0.01, "{}", mean(2));
        // Permuting a column leaves the data's other columns untouched.
        let first = permutation(&model, &ds, &target, &scoring, &groups[2..], 1, 7, 1).unwrap();
        assert_eq!(first.baseline, p.baseline);
    }

    #[test]
    fn lower_is_better_scores_give_positive_importances() {
        let (x, y) = regression(300);
        let model = fit("forest", &x, &y, r#"{"n_trees":10,"task":"regression"}"#);
        let ds = Dataset::from_row_major_f64(&x, 300, 3).unwrap();
        let target = Target {
            y: &y,
            sample_weight: None,
            group: None,
        };
        let rmse = Scoring::parse("rmse").unwrap();
        let p = permutation(&model, &ds, &target, &rmse, &[vec![0]], 3, 1, 1).unwrap();
        assert!(!p.higher_is_better);
        assert!(p.importances().iter().all(|&v| v > 0.5));
    }

    #[test]
    fn classifier_scores_and_metric_checks() {
        let (x, y) = regression(300);
        let labels: Vec<f64> = y.iter().map(|&v| f64::from(u8::from(v > 2.2))).collect();
        let model = fit(
            "forest",
            &x,
            &labels,
            r#"{"n_trees":10,"task":"classification","n_outputs":2}"#,
        );
        let ds = Dataset::from_row_major_f64(&x, 300, 3).unwrap();
        let target = Target {
            y: &labels,
            sample_weight: None,
            group: None,
        };
        for name in ["accuracy", "log_loss", "auc"] {
            let s = score(&model, &ds, &target, &Scoring::parse(name).unwrap(), 1).unwrap();
            assert!(s.is_finite(), "{name}: {s}");
        }
        assert!(score(&model, &ds, &target, &Scoring::parse("r2").unwrap(), 1).is_err());
        let bad = Target { y: &y, ..target };
        assert!(score(&model, &ds, &bad, &Scoring::parse("accuracy").unwrap(), 1).is_err());
    }

    #[test]
    fn groups_permute_text_columns_and_reject_bad_indices() {
        let (x, y) = regression(50);
        let mut ds = Dataset::from_row_major_f64(&x, 50, 3).unwrap();
        let words: Vec<String> = (0..50).map(|i| format!("w{}", i % 5)).collect();
        let text = TextBuffer::from_values(words.iter().map(|s| Some(s.as_str())));
        ds.push_text("t", text.view()).unwrap();
        let perm: Vec<usize> = (0..50).rev().collect();
        let mut owned = Vec::new();
        let p = permuted(&ds, &[0, 3], &perm, &mut owned).unwrap();
        assert_eq!(p.column(0).value(0), ds.column(0).value(49));
        assert_eq!(p.column(1).value(0), ds.column(1).value(0));
        assert_eq!(p.texts()[0].1.get(0), Some("w4"));
        let model = fit("forest", &x, &y, r#"{"n_trees":2,"task":"regression"}"#);
        let plain = Dataset::from_row_major_f64(&x, 50, 3).unwrap();
        let target = Target {
            y: &y,
            sample_weight: None,
            group: None,
        };
        let r2 = Scoring::parse("r2").unwrap();
        for groups in [vec![vec![3]], vec![vec![]], vec![vec![0, 0]]] {
            assert!(permutation(&model, &plain, &target, &r2, &groups, 1, 0, 1).is_err());
        }
        assert!(permutation(&model, &plain, &target, &r2, &[vec![0]], 0, 0, 1).is_err());
    }

    #[test]
    fn tree_importances_average_to_feature_importances() {
        let (x, y) = regression(300);
        for (kind, params) in [
            ("forest", r#"{"n_trees":8,"task":"regression"}"#),
            ("boost", r#"{"n_iter":20}"#),
        ] {
            let model = fit(kind, &x, &y, params);
            let (per_tree, k) = tree_importances(&model).unwrap();
            assert_eq!(k, 3);
            let mut mean = [0.0; 3];
            for row in per_tree.chunks(3) {
                let s: f64 = row.iter().sum();
                assert!(s == 0.0 || (s - 1.0).abs() < 1e-12);
                mean.iter_mut().zip(row).for_each(|(m, v)| *m += v);
            }
            let s: f64 = mean.iter().sum();
            let expected = match &model {
                Model::Forest(m) => m.feature_importances.clone(),
                Model::Boost(m) => m.feature_importances.clone(),
                _ => unreachable!(),
            };
            for (m, e) in mean.iter().zip(&expected) {
                assert!((m / s - e).abs() < 1e-12, "{kind}: {m} vs {e}");
            }
        }
        let iso = fit("isolation", &x, &y, "{}");
        assert!(tree_importances(&iso).is_err());
    }
}
