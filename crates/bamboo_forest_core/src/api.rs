//! A small, binding-friendly facade: fit any model from a JSON parameter object and
//! compute any prediction "view" as a flat row-major `f64` matrix.
//!
//! Python and WebAssembly bindings call only this module, so they share
//! parameter handling, validation and output shapes.

use crate::data::Dataset;
use crate::error::{BambooForestError, Result, ensure_data};
use crate::features::{self, FeaturePipeline, Pipelined};
use crate::io::Model;
use crate::json::Json;
use crate::models::arf::AdversarialForest;
use crate::models::boosting::{Booster, EvalSet};
use crate::models::causal::{CausalForest, EffectTarget};
use crate::models::density::DensityModel;
use crate::models::embedding::RandomTreesEmbedding;
use crate::models::encoder::{FrequencyEncoderModel, TargetEncoderModel};
use crate::models::forest::RandomForest;
use crate::models::isolation::IsolationForest;
use crate::models::probreg::ProbabilisticRegressor;
use crate::models::spectral::ForestSpectralEmbedding;
use crate::models::survival::SurvivalForest;
use crate::objective::rank::missing_groups;
use crate::params::{self, Params};

/// Optional held-out data.
#[derive(Debug, Clone, Copy)]
pub struct Eval<'a, 'b> {
    pub data: &'b Dataset<'a>,
    pub y: &'b [f64],
    pub sample_weight: Option<&'b [f64]>,
    /// Query group of every row (ranking only), as `group` of [`fit`].
    pub group: Option<&'b [u64]>,
    /// Censoring upper bounds (probabilistic regression only), as `y_upper` of
    /// [`fit`].
    pub y_upper: Option<&'b [f64]>,
}

/// Fit a model of `kind` (see [`params::MODEL_KINDS`]). `group` holds the
/// query group of every row (ranking only: kind `rank`). `y_upper` holds
/// censoring upper bounds (probabilistic regression only): where
/// `y_upper[i] != y[i]` the outcome lies in `(y[i], y_upper[i]]`, so `+inf` is
/// right censoring and `y[i] = -inf` left censoring.
///
/// `pipeline` derives features (see [`FeaturePipeline::from_json`] and
/// [`fit_pipeline`]; fitted on `data` here if it is not yet): the model is then
/// trained on `data` followed by the derived columns, and stores the pipeline to
/// compute them again at prediction time. Text columns of `data` need a pipeline.
#[allow(clippy::too_many_arguments)]
pub fn fit(
    kind: &str,
    data: &Dataset<'_>,
    y: Option<&[f64]>,
    group: Option<&[u64]>,
    sample_weight: Option<&[f64]>,
    y_upper: Option<&[f64]>,
    eval: Option<Eval<'_, '_>>,
    params_json: &str,
    pipeline: Option<&FeaturePipeline>,
) -> Result<Model> {
    fit_with(
        kind,
        data,
        y,
        group,
        sample_weight,
        y_upper,
        eval,
        params_json,
        pipeline,
        &Hooks::default(),
    )
}

/// Callbacks of a fit that are not parameters (set by the bindings).
#[derive(Debug, Clone, Default)]
pub struct Hooks {
    /// A user's early stopping rule (boosting and probabilistic regression),
    /// called after each iteration.
    pub stop: Option<crate::metrics::StopHook>,
}

/// [`fit`] with [`Hooks`].
#[allow(clippy::too_many_arguments)]
pub fn fit_with(
    kind: &str,
    data: &Dataset<'_>,
    y: Option<&[f64]>,
    group: Option<&[u64]>,
    sample_weight: Option<&[f64]>,
    y_upper: Option<&[f64]>,
    eval: Option<Eval<'_, '_>>,
    params_json: &str,
    pipeline: Option<&FeaturePipeline>,
    hooks: &Hooks,
) -> Result<Model> {
    let Some(pipeline) = pipeline.filter(|p| !p.is_empty()) else {
        ensure_data!(
            data.texts().is_empty(),
            "text columns need a feature pipeline with a 'text' section"
        );
        return fit_model(
            kind,
            data,
            y,
            group,
            sample_weight,
            y_upper,
            eval,
            params_json,
            hooks,
        );
    };
    let mut pipeline = pipeline.clone();
    if !pipeline.is_fitted() {
        pipeline.fit(data)?;
    }
    let n_jobs = n_jobs_of(params_json)?;
    let derived = pipeline.transform(data, n_jobs)?;
    let ds = features::extend(data, &derived)?;
    let model = match eval {
        Some(e) => {
            let ed = pipeline.transform(e.data, n_jobs)?;
            let eds = features::extend(e.data, &ed)?;
            let ev = Eval { data: &eds, ..e };
            fit_model(
                kind,
                &ds,
                y,
                group,
                sample_weight,
                y_upper,
                Some(ev),
                params_json,
                hooks,
            )?
        }
        None => fit_model(
            kind,
            &ds,
            y,
            group,
            sample_weight,
            y_upper,
            None,
            params_json,
            hooks,
        )?,
    };
    Ok(Model::Pipeline(Box::new(Pipelined::new(pipeline, model)?)))
}

/// Parse a pipeline specification (JSON, see [`FeaturePipeline::from_json`]) and
/// fit it on `data`.
pub fn fit_pipeline(spec_json: &str, data: &Dataset<'_>) -> Result<FeaturePipeline> {
    let mut p = FeaturePipeline::from_json(spec_json)?;
    p.fit(data)?;
    Ok(p)
}

/// The `n_jobs` parameter (all cores when absent).
fn n_jobs_of(params_json: &str) -> Result<i32> {
    match Json::parse(params_json)?
        .get("n_jobs")
        .and_then(Json::as_f64)
    {
        Some(v) => Ok(v as i32),
        None => Ok(-1),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_model(
    kind: &str,
    data: &Dataset<'_>,
    y: Option<&[f64]>,
    group: Option<&[u64]>,
    sample_weight: Option<&[f64]>,
    y_upper: Option<&[f64]>,
    eval: Option<Eval<'_, '_>>,
    params_json: &str,
    hooks: &Hooks,
) -> Result<Model> {
    let mut p = Params::from_json(params_json)?;
    if hooks.stop.is_some() && !["boost", "rank", "probreg"].contains(&kind) {
        return Err(BambooForestError::InvalidParameter(format!(
            "'{kind}' does not stop early (early_stopping is for boosting and \
             probabilistic regression)"
        )));
    }
    let eval_censored = eval.as_ref().and_then(|e| e.y_upper).is_some();
    if !["probreg", "survival"].contains(&kind) && (y_upper.is_some() || eval_censored) {
        return Err(BambooForestError::InvalidData(format!(
            "'{kind}' does not support censored targets"
        )));
    }
    let eval_grouped = eval.as_ref().and_then(|e| e.group).is_some();
    if kind != "rank" && (group.is_some() || eval_grouped) {
        return Err(BambooForestError::InvalidData(format!(
            "'{kind}' does not use query groups (only 'rank' does)"
        )));
    }
    let unweighted = [
        "embedding",
        "density",
        "arf",
        "target_encoder",
        "frequency_encoder",
    ];
    if unweighted.contains(&kind) && sample_weight.is_some() {
        return Err(BambooForestError::InvalidData(format!(
            "'{kind}' does not support sample weights"
        )));
    }
    if ["causal", "survival"].contains(&kind) && eval.is_some() {
        return Err(BambooForestError::InvalidData(format!(
            "'{kind}' does not use an evaluation set"
        )));
    }
    let need_y =
        || y.ok_or_else(|| BambooForestError::InvalidData(format!("'{kind}' requires a target")));
    let model = match kind {
        "forest" => {
            let task = params::forest_task(&mut p)?;
            let cfg = params::forest_config(&mut p, task)?;
            p.finish()?;
            Model::Forest(RandomForest::fit(
                data,
                need_y()?,
                sample_weight,
                task,
                &cfg,
            )?)
        }
        "boost" => {
            let mut cfg = params::boost_config(&mut p)?;
            cfg.stop_hook = hooks.stop.clone();
            p.finish()?;
            let ev = eval.map(|e| EvalSet {
                data: e.data,
                y: e.y,
                sample_weight: e.sample_weight,
                group: None,
            });
            Model::Boost(Booster::fit(data, need_y()?, sample_weight, ev, &cfg)?)
        }
        "rank" => {
            let mut cfg = params::rank_config(&mut p)?;
            cfg.stop_hook = hooks.stop.clone();
            p.finish()?;
            let ev = eval.map(|e| EvalSet {
                data: e.data,
                y: e.y,
                sample_weight: e.sample_weight,
                group: e.group,
            });
            Model::Boost(Booster::fit_grouped(
                data,
                need_y()?,
                Some(group.ok_or_else(missing_groups)?),
                sample_weight,
                ev,
                &cfg,
            )?)
        }
        "isolation" => {
            let cfg = params::isolation_config(&mut p)?;
            p.finish()?;
            Model::Isolation(IsolationForest::fit_weighted(data, sample_weight, &cfg)?)
        }
        "embedding" => {
            let cfg = params::embedding_config(&mut p)?;
            p.finish()?;
            Model::Embedding(RandomTreesEmbedding::fit(data, &cfg)?)
        }
        "density" => {
            let cfg = params::density_config(&mut p)?;
            p.finish()?;
            Model::Density(DensityModel::fit(data, &cfg)?)
        }
        "arf" => {
            let cfg = params::arf_config(&mut p)?;
            p.finish()?;
            Model::Arf(AdversarialForest::fit(data, &cfg)?)
        }
        "causal" => {
            let cfg = params::causal_config(&mut p)?;
            p.finish()?;
            Model::Causal(CausalForest::fit(data, need_y()?, sample_weight, &cfg)?)
        }
        "survival" => {
            let cfg = params::survival_config(&mut p)?;
            p.finish()?;
            Model::Survival(SurvivalForest::fit(
                data,
                need_y()?,
                y_upper,
                sample_weight,
                &cfg,
            )?)
        }
        "probreg" => {
            let mut cfg = params::probreg_config(&mut p)?;
            cfg.stop_hook = hooks.stop.clone();
            p.finish()?;
            let ev = eval.map(|e| (e.data, e.y, e.y_upper, e.sample_weight));
            Model::ProbReg(ProbabilisticRegressor::fit(
                data,
                need_y()?,
                sample_weight,
                y_upper,
                ev,
                &cfg,
            )?)
        }
        "target_encoder" => {
            let cfg = params::target_encoder_config(&mut p)?;
            p.finish()?;
            Model::TargetEncoder(TargetEncoderModel::fit(data, need_y()?, &cfg)?)
        }
        "frequency_encoder" => {
            let cfg = params::frequency_encoder_config(&mut p)?;
            p.finish()?;
            Model::FrequencyEncoder(FrequencyEncoderModel::fit(data, &cfg)?)
        }
        "spectral" => {
            return Err(BambooForestError::InvalidParameter(
                "a 'spectral' embedding is built from a fitted tree model (api::spectral), \
                 not fitted on its own"
                    .into(),
            ));
        }
        _ => {
            return Err(BambooForestError::InvalidParameter(format!(
                "unknown model kind '{kind}'"
            )));
        }
    };
    Ok(model)
}

/// Spectral embedding (diffusion map of the forest kernel, the encoder of random
/// forest autoencoders) of a fitted random forest, booster, probabilistic
/// regressor or random trees embedding, computed on `data` (normally the rows
/// `source` was trained on). A source trained behind a feature pipeline gives an
/// embedding behind the same pipeline. Parameters: see
/// [`params::spectral_config`].
pub fn spectral(source: &Model, data: &Dataset<'_>, params_json: &str) -> Result<Model> {
    let mut p = Params::from_json(params_json)?;
    let cfg = params::spectral_config(&mut p)?;
    p.finish()?;
    if let Model::Pipeline(pl) = source {
        let inner = pl.with_data(data, cfg.n_jobs, |m, d| {
            ForestSpectralEmbedding::fit(m, d, &cfg)
        })?;
        return Ok(Model::Pipeline(Box::new(Pipelined::new(
            pl.pipeline.clone(),
            Model::Spectral(inner),
        )?)));
    }
    Ok(Model::Spectral(ForestSpectralEmbedding::fit(
        source, data, &cfg,
    )?))
}

/// `n_samples` rows drawn from a generative model (an adversarial random
/// forest), row-major `n_samples x n_features` in the model's feature order:
/// category codes, NaN when missing. The draws depend on `seed`, not on `n_jobs`.
pub fn sample(model: &Model, n_samples: usize, seed: u64, n_jobs: i32) -> Result<Vec<f64>> {
    match model {
        Model::Arf(m) => Ok(m.sample(n_samples, seed, n_jobs)),
        other => Err(BambooForestError::InvalidParameter(format!(
            "'{}' models cannot be sampled (only 'arf' can)",
            kind(other)
        ))),
    }
}

/// Doubly robust average treatment effect of a causal forest over `target`
/// (`all`, `treated`, `control` or `overlap`): `(estimate, standard error)`.
pub fn average_effect(model: &Model, target: &str) -> Result<(f64, f64)> {
    match model {
        Model::Causal(m) => m.average_effect(EffectTarget::parse(target)?),
        Model::Pipeline(p) => average_effect(&p.model, target),
        other => Err(BambooForestError::InvalidParameter(format!(
            "'{}' models have no average treatment effect (only 'causal' has)",
            kind(other)
        ))),
    }
}

/// Training values a causal forest stores: `outcome`, `treatment`,
/// `outcome_hat`, `treatment_hat` (the estimates of `E[Y | X]` and
/// `E[W | X]`) and `oob_effect` (out-of-bag treatment effects).
pub fn fitted_values(model: &Model, name: &str) -> Result<Vec<f64>> {
    match model {
        Model::Causal(m) => {
            let f = &m.fitted;
            Ok(match name {
                "outcome" => f.outcome.clone(),
                "treatment" => f.treatment.clone(),
                "outcome_hat" => f.outcome_hat.clone(),
                "treatment_hat" => f.treatment_hat.clone(),
                "oob_effect" => f.oob_effect.clone(),
                _ => {
                    return Err(BambooForestError::InvalidParameter(format!(
                        "unknown fitted values '{name}'"
                    )));
                }
            })
        }
        Model::Pipeline(p) => fitted_values(&p.model, name),
        other => Err(BambooForestError::InvalidParameter(format!(
            "'{}' models store no fitted values",
            kind(other)
        ))),
    }
}

/// Name of the model kind.
pub fn kind(model: &Model) -> &'static str {
    match model {
        Model::Forest(_) => "forest",
        Model::Boost(m) if m.loss.is_ranking() => "rank",
        Model::Boost(_) => "boost",
        Model::Isolation(_) => "isolation",
        Model::Embedding(_) => "embedding",
        Model::Density(_) => "density",
        Model::Arf(_) => "arf",
        Model::Causal(_) => "causal",
        Model::Survival(_) => "survival",
        Model::TargetEncoder(_) => "target_encoder",
        Model::FrequencyEncoder(_) => "frequency_encoder",
        Model::Spectral(_) => "spectral",
        Model::ProbReg(_) => "probreg",
        Model::Pipeline(p) => kind(&p.model),
    }
}

/// Trees of the supervised ensembles.
fn supervised_trees(model: &Model) -> Option<&[crate::tree::TreeModel]> {
    match model {
        Model::Forest(m) => Some(&m.trees),
        Model::Boost(m) => Some(&m.trees),
        Model::ProbReg(m) => Some(&m.trees),
        _ => None,
    }
}

/// Leaf index per (row, tree) of a supervised ensemble, with its trees.
fn tree_leaves<'m>(
    model: &'m Model,
    data: &Dataset<'_>,
    n_jobs: i32,
) -> Result<(Vec<u32>, &'m [crate::tree::TreeModel])> {
    let leaves = match model {
        Model::Forest(m) => m.apply(data, n_jobs)?,
        Model::Boost(m) => m.apply(data, n_jobs)?,
        Model::ProbReg(m) => m.apply(data, n_jobs)?,
        _ => {
            return Err(crate::error::BambooForestError::InvalidParameter(format!(
                "leaf indices are not available for {} models",
                kind(model)
            )));
        }
    };
    Ok((leaves, supervised_trees(model).expect("tree model")))
}

/// Proximities between the rows of `a` and those of `b` (`a` itself when
/// `None`): the fraction of trees in which two rows share a leaf. Returns
/// `(values, n_cols)` with `n_cols` the number of rows of `b`.
pub fn proximity(
    model: &Model,
    a: &Dataset<'_>,
    b: Option<&Dataset<'_>>,
    n_jobs: i32,
) -> Result<(Vec<f64>, usize)> {
    proximity_with(model, a, b, false, n_jobs)
}

/// [`proximity`], optionally out of bag (`oob`, random forests trained on a
/// subsample of rows): `a` must then be the training rows, in order, and each
/// pair only counts the trees where the training rows are out of bag (both
/// rows when `b` is `None`, the row of `a` otherwise). Breiman's in-bag
/// proximities make training rows look closer than they are, since every tree
/// grew its leaves around its own rows; out-of-bag ones do not.
pub fn proximity_with(
    model: &Model,
    a: &Dataset<'_>,
    b: Option<&Dataset<'_>>,
    oob: bool,
    n_jobs: i32,
) -> Result<(Vec<f64>, usize)> {
    if let Model::Pipeline(p) = model {
        return p.with_data(a, n_jobs, |m, a| match b {
            Some(b) => p.with_data(b, n_jobs, |_, b| proximity_with(m, a, Some(b), oob, n_jobs)),
            None => proximity_with(m, a, None, oob, n_jobs),
        });
    }
    let mask = if oob {
        let bags = match model {
            Model::Forest(f) => f.bags.as_ref().ok_or_else(|| {
                BambooForestError::InvalidParameter(
                    "out-of-bag proximities need a forest whose trees saw a subsample \
                     of rows (bootstrap=True or max_samples < 1), saved with format 7+"
                        .into(),
                )
            })?,
            _ => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "out-of-bag proximities need a random forest, not a '{}' model",
                    kind(model)
                )));
            }
        };
        ensure_data!(
            a.n_rows() == bags.n_rows,
            "out-of-bag proximities need the {} training rows, got {}",
            bags.n_rows,
            a.n_rows()
        );
        Some(bags.oob_mask())
    } else {
        None
    };
    let (la, trees) = tree_leaves(model, a, n_jobs)?;
    let t = trees.len();
    let (lb, n_b) = match b {
        Some(b) => (tree_leaves(model, b, n_jobs)?.0, b.n_rows()),
        None => (la.clone(), a.n_rows()),
    };
    let mask_b = if b.is_none() { mask.as_ref() } else { None };
    Ok((
        crate::models::proximity_masked(&la, &lb, t, mask.as_ref(), mask_b, n_jobs),
        n_b,
    ))
}

/// Views computed from two datasets with the same columns: `"proximity"`
/// (rows of `a` against rows of `b`) and `"shap_interventional"` (`b` is the
/// background). Returns `(values, n_cols)`, row-major over the rows of `a`.
pub fn predict_pair(
    model: &Model,
    a: &Dataset<'_>,
    b: &Dataset<'_>,
    view: &str,
    n_jobs: i32,
) -> Result<(Vec<f64>, usize)> {
    if let Model::Pipeline(p) = model {
        return p.with_data(a, n_jobs, |m, a| {
            p.with_data(b, n_jobs, |_, b| predict_pair(m, a, b, view, n_jobs))
        });
    }
    match view {
        "proximity" => proximity(model, a, Some(b), n_jobs),
        "proximity_oob" => proximity_with(model, a, Some(b), true, n_jobs),
        "shap_interventional" => shap_interventional(model, a, b, n_jobs),
        _ => Err(crate::error::BambooForestError::InvalidParameter(format!(
            "unknown two-dataset view '{view}' (expected 'proximity', 'proximity_oob' or \
             'shap_interventional')"
        ))),
    }
}

/// Interventional SHAP values of `data` against the reference rows `background`
/// (forests, boosters, probabilistic regression): `(values, n_cols)` with
/// `n_cols = (features + 1) * outputs`, the layout of the `"shap"` view.
pub fn shap_interventional(
    model: &Model,
    data: &Dataset<'_>,
    background: &Dataset<'_>,
    n_jobs: i32,
) -> Result<(Vec<f64>, usize)> {
    crate::error::ensure_param!(background.n_rows() > 0, "background must have rows");
    if let Model::Pipeline(p) = model {
        return p.with_data(data, n_jobs, |m, d| {
            p.with_data(background, n_jobs, |_, bg| {
                shap_interventional(m, d, bg, n_jobs)
            })
        });
    }
    Ok(match model {
        Model::Forest(m) => (
            m.shap_values_interventional(data, background, n_jobs)?,
            (m.specs.len() + 1) * m.n_outputs(),
        ),
        Model::Boost(m) => (
            m.shap_values_interventional(data, background, n_jobs)?,
            (m.specs.len() + 1) * m.n_outputs(),
        ),
        Model::ProbReg(m) => (
            m.shap_values_interventional(data, background, n_jobs)?,
            (m.specs.len() + 1) * m.distribution.n_params(),
        ),
        _ => {
            return Err(crate::error::BambooForestError::InvalidParameter(format!(
                "interventional SHAP is not available for {} models",
                kind(model)
            )));
        }
    })
}

/// Compute a prediction view; returns `(values, n_columns)` (row-major).
///
/// Views by model:
///
/// * forest: `predict` (means or class probabilities), `quantile` (needs
///   `store_leaf_targets`);
/// * boost: `predict` (response scale), `raw` (raw scores);
/// * probreg: `predict` (mean, `n x d` for a `d`-dimensional distribution),
///   `params`, `raw`, `variance` (marginal, `n x d`), `covariance`
///   (`n x d x d`), `cdf`, `quantile`, `nll`, `crps`;
/// * forest, boost and probreg: `leaves` (leaf index of each row in each tree,
///   `n x n_trees`), `leaf_columns` (the same as global one-hot column
///   indices), `shap` (`n x (n_features + 1) x k` SHAP values of the raw output:
///   forest prediction, boosting raw score, probreg raw parameters; the last
///   column holds the expected value) and `shap_interactions`
///   (`n x (n_features + 1) x (n_features + 1) x k`);
/// * isolation: `score_samples`, `decision_function`;
/// * embedding: `leaves` (global one-hot column of each row in each tree);
/// * density: `density`, `log_density`;
/// * arf: `density`, `log_density`, `leaves` (leaf index of each row in each
///   tree, `n x n_trees`);
/// * causal: `predict` (treatment effects), `variance` (effects and their
///   variance, `n x 2`), `leaves`;
/// * survival: `predict` (restricted mean survival time up to the last training
///   event time), `survival` and `cumulative_hazard` (`n x len(y)` at the times
///   `y`, any number of them), `leaves`;
/// * spectral: `transform` (the embedding, `n x n_components`);
/// * every model: `features`, the values of the model's features (`n x
///   n_features`, in the order of SHAP values and importances: inputs, then
///   the features a pipeline derives; category codes, NaN when missing).
/// * target encoder: `transform`, `ordered` (leakage-free training encoding);
///   frequency encoder: `transform`.
///
/// `y` holds one value per row for the views that need it: the outcomes of the
/// probreg `cdf`, `nll` and `crps` views, the levels in `[0, 1]` of the
/// `quantile` views and the targets of the encoder's `ordered` view; the survival
/// curve views take a grid of times of any length instead.
pub fn predict(
    model: &Model,
    data: &Dataset<'_>,
    view: &str,
    y: Option<&[f64]>,
    n_jobs: i32,
) -> Result<(Vec<f64>, usize)> {
    if let Model::Pipeline(p) = model {
        return p.with_data(data, n_jobs, |m, d| predict(m, d, view, y, n_jobs));
    }
    let n = data.n_rows();
    if view == "features" {
        data.check_schema(model_specs(model))?;
        let k = data.n_features();
        let mut out = Vec::with_capacity(n * k);
        for i in 0..n {
            out.extend(data.columns().iter().map(|c| c.value(i)));
        }
        return Ok((out, k));
    }
    let as_f64 = |v: Vec<u32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    let out = match (model, view) {
        (Model::Forest(m), "predict") => (m.predict(data, n_jobs)?, m.n_outputs()),
        (Model::Forest(m), "shap") => (
            m.shap_values(data, n_jobs)?,
            (m.specs.len() + 1) * m.n_outputs(),
        ),
        (Model::Boost(m), "shap") => (
            m.shap_values(data, n_jobs)?,
            (m.specs.len() + 1) * m.n_outputs(),
        ),
        (Model::ProbReg(m), "shap") => (
            m.shap_values(data, n_jobs)?,
            (m.specs.len() + 1) * m.distribution.n_params(),
        ),
        (Model::Forest(m), "shap_interactions") => (
            m.shap_interaction_values(data, n_jobs)?,
            (m.specs.len() + 1).pow(2) * m.n_outputs(),
        ),
        (Model::Boost(m), "shap_interactions") => (
            m.shap_interaction_values(data, n_jobs)?,
            (m.specs.len() + 1).pow(2) * m.n_outputs(),
        ),
        (Model::ProbReg(m), "shap_interactions") => (
            m.shap_interaction_values(data, n_jobs)?,
            (m.specs.len() + 1).pow(2) * m.distribution.n_params(),
        ),
        (Model::Forest(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::Forest(_) | Model::Boost(_) | Model::ProbReg(_), "leaf_columns") => {
            let (mut leaves, trees) = tree_leaves(model, data, n_jobs)?;
            crate::models::leaf_columns(trees, &mut leaves);
            (as_f64(leaves), trees.len())
        }
        (Model::Forest(m), "quantile") => {
            let levels = y.ok_or_else(|| {
                BambooForestError::InvalidData(
                    "the 'quantile' view requires one level per row".into(),
                )
            })?;
            (m.quantile(data, levels, n_jobs)?, 1)
        }
        (Model::Boost(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::ProbReg(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::Boost(m), "predict") => (m.predict(data, None, n_jobs)?, m.n_outputs()),
        (Model::Boost(m), "raw") => (m.predict_raw(data, None, n_jobs)?, m.n_outputs()),
        (Model::Isolation(m), "score_samples") => (m.score_samples(data, n_jobs)?, 1),
        (Model::Isolation(m), "decision_function") => (m.decision_function(data, n_jobs)?, 1),
        (Model::Embedding(m), "leaves") => {
            (as_f64(m.transform_indices(data, n_jobs)?), m.trees.len())
        }
        (Model::Density(m), "density") => (m.density(data, n_jobs)?, 1),
        (Model::Density(m), "log_density") => (m.log_density(data, n_jobs)?, 1),
        (Model::Arf(m), "density") => (m.density(data, n_jobs)?, 1),
        (Model::Arf(m), "log_density") => (m.log_density(data, n_jobs)?, 1),
        (Model::Arf(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::Causal(m), "predict") => (m.predict(data, n_jobs)?, 1),
        (Model::Causal(m), "variance") => {
            let (tau, var) = m.predict_with_variance(data, true, n_jobs)?;
            let out = tau.into_iter().zip(var).flat_map(|(t, v)| [t, v]).collect();
            (out, 2)
        }
        (Model::Causal(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::Survival(m), "predict") => (m.restricted_mean(data, n_jobs)?, 1),
        (Model::Survival(m), "survival") => m.survival(data, y, n_jobs)?,
        (Model::Survival(m), "cumulative_hazard") => m.cumulative_hazard(data, y, n_jobs)?,
        (Model::Survival(m), "leaves") => (as_f64(m.apply(data, n_jobs)?), m.trees.len()),
        (Model::TargetEncoder(m), "transform") => (m.transform(data, n_jobs)?, m.specs.len()),
        (Model::FrequencyEncoder(m), "transform") => (m.transform(data, n_jobs)?, m.specs.len()),
        (Model::Spectral(m), "transform") => (m.transform(data, n_jobs)?, m.n_components()),
        (Model::TargetEncoder(m), "ordered") => {
            let y = y.ok_or_else(|| {
                BambooForestError::InvalidData("the 'ordered' view requires y".into())
            })?;
            (m.ordered(data, y)?, m.specs.len())
        }
        (Model::ProbReg(m), "predict") => {
            (m.predict_mean(data, n_jobs)?, m.distribution.target_dim())
        }
        (Model::ProbReg(m), "params") => {
            (m.predict_params(data, n_jobs)?, m.distribution.n_params())
        }
        (Model::ProbReg(m), "raw") => (m.predict_raw(data, n_jobs)?, m.distribution.n_params()),
        (Model::ProbReg(m), "variance") => (
            m.predict_variance(data, n_jobs)?,
            m.distribution.target_dim(),
        ),
        (Model::ProbReg(m), "covariance") => (
            m.predict_covariance(data, n_jobs)?,
            m.distribution.target_dim().pow(2),
        ),
        (Model::ProbReg(m), "cdf") => {
            let y = y.ok_or_else(|| {
                BambooForestError::InvalidData("the 'cdf' view requires y".into())
            })?;
            (m.cdf(data, y, n_jobs)?, 1)
        }
        (Model::ProbReg(m), "quantile") => {
            let q = y.ok_or_else(|| {
                BambooForestError::InvalidData("the 'quantile' view requires levels (y)".into())
            })?;
            (m.quantile(data, q, n_jobs)?, 1)
        }
        (Model::ProbReg(m), "nll") => {
            let y = y.ok_or_else(|| {
                BambooForestError::InvalidData("the 'nll' view requires y".into())
            })?;
            (m.nll(data, y, n_jobs)?, 1)
        }
        (Model::ProbReg(m), "crps") => {
            let y = y.ok_or_else(|| {
                BambooForestError::InvalidData("the 'crps' view requires y".into())
            })?;
            (m.crps(data, y, n_jobs)?, 1)
        }
        _ => {
            return Err(BambooForestError::InvalidParameter(format!(
                "view '{view}' is not available for a '{}' model",
                kind(model)
            )));
        }
    };
    ensure_data!(out.0.len() == n * out.1, "internal shape error");
    Ok(out)
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".into()
    }
}

/// Summary fields of a training log: `loss`, `loss_higher_is_better`,
/// `train_loss`, `eval_loss`, `eval_metrics`, `eval_metrics_higher_is_better`,
/// `eval_metric_values` (one list per metric).
fn push_log(fields: &mut Vec<(String, String)>, log: &crate::metrics::TrainingLog) {
    fields.push(("loss".into(), json_str(&log.loss)));
    fields.push((
        "loss_higher_is_better".into(),
        log.loss_higher_is_better.to_string(),
    ));
    fields.push(("train_loss".into(), json_list(&log.train_loss)));
    fields.push(("eval_loss".into(), json_list(&log.eval_loss)));
    let names: Vec<String> = log.metrics.iter().map(|m| json_str(&m.name)).collect();
    fields.push(("eval_metrics".into(), format!("[{}]", names.join(","))));
    let higher: Vec<String> = log
        .metrics
        .iter()
        .map(|m| m.higher_is_better.to_string())
        .collect();
    fields.push((
        "eval_metrics_higher_is_better".into(),
        format!("[{}]", higher.join(",")),
    ));
    let values: Vec<String> = log.metrics.iter().map(|m| json_list(&m.values)).collect();
    fields.push((
        "eval_metric_values".into(),
        format!("[{}]", values.join(",")),
    ));
}

fn json_list(v: &[f64]) -> String {
    let items: Vec<String> = v.iter().map(|&x| json_f64(x)).collect();
    format!("[{}]", items.join(","))
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Features of a model (not a pipeline: those of the model it wraps).
fn model_specs(model: &Model) -> &[crate::data::FeatureSpec] {
    match model {
        Model::Forest(m) => &m.specs,
        Model::Boost(m) => &m.specs,
        Model::Isolation(m) => &m.specs,
        Model::Embedding(m) => &m.specs,
        Model::Density(m) => &m.specs,
        Model::Arf(m) => &m.specs,
        Model::Causal(m) => &m.specs,
        Model::Survival(m) => &m.specs,
        Model::ProbReg(m) => &m.specs,
        Model::TargetEncoder(m) => &m.specs,
        Model::FrequencyEncoder(m) => &m.specs,
        Model::Spectral(m) => m.specs(),
        Model::Pipeline(p) => model_specs(&p.model),
    }
}

fn n_trees(model: &Model) -> usize {
    match model {
        Model::Forest(m) => m.trees.len(),
        Model::Boost(m) => m.trees.len(),
        Model::Isolation(m) => m.trees.len(),
        Model::Embedding(m) => m.trees.len(),
        Model::Density(m) => m.trees.len(),
        Model::Arf(m) => m.trees.len(),
        Model::Causal(m) => m.trees.len(),
        Model::Survival(m) => m.trees.len(),
        Model::ProbReg(m) => m.trees.len(),
        Model::TargetEncoder(_) | Model::FrequencyEncoder(_) => 0,
        Model::Spectral(m) => n_trees(&m.source),
        Model::Pipeline(p) => n_trees(&p.model),
    }
}

/// Fitted attributes as a JSON object (feature names, importances, scores, ...).
pub fn summary_json(model: &Model) -> String {
    if let Model::Pipeline(p) = model {
        // The inner model's summary, plus the number of raw input columns.
        let inner = summary_json(&p.model);
        return format!(
            "{},\"n_input_features\":{}}}",
            &inner[..inner.len() - 1],
            p.n_raw_features()
        );
    }
    let mut fields: Vec<(String, String)> = vec![("kind".into(), json_str(kind(model)))];
    let (specs, n_trees) = (model_specs(model), n_trees(model));
    let names: Vec<String> = specs.iter().map(|s| json_str(&s.name)).collect();
    fields.push(("feature_names".into(), format!("[{}]", names.join(","))));
    fields.push(("n_trees".into(), n_trees.to_string()));
    if let Model::Forest(_) | Model::Boost(_) | Model::ProbReg(_) = model {
        let trees = supervised_trees(model).expect("tree model");
        fields.push((
            "n_leaves".into(),
            crate::models::n_leaves(trees).to_string(),
        ));
    }
    let opt_usize = |v: Option<usize>| v.map_or("null".to_string(), |b| b.to_string());
    match model {
        Model::Forest(m) => {
            fields.push((
                "feature_importances".into(),
                json_list(&m.feature_importances),
            ));
            fields.push((
                "oob_score".into(),
                m.oob_score.map_or("null".into(), json_f64),
            ));
            fields.push(("n_outputs".into(), m.n_outputs().to_string()));
        }
        Model::Boost(m) => {
            fields.push((
                "feature_importances".into(),
                json_list(&m.feature_importances),
            ));
            fields.push(("best_iteration".into(), opt_usize(m.best_iteration)));
            fields.push(("eval_history".into(), json_list(&m.eval_history)));
            push_log(&mut fields, &m.log);
            fields.push(("base_score".into(), json_list(&m.base_score)));
            fields.push(("n_outputs".into(), m.n_outputs().to_string()));
        }
        Model::Isolation(m) => {
            fields.push(("offset".into(), json_f64(m.offset)));
            fields.push(("max_samples".into(), m.max_samples.to_string()));
        }
        Model::Embedding(m) => {
            fields.push(("n_output_features".into(), m.n_output_features.to_string()));
        }
        Model::Density(_) | Model::FrequencyEncoder(_) | Model::Pipeline(_) => {}
        Model::Arf(m) => {
            fields.push(("accuracies".into(), json_list(&m.accuracies)));
            fields.push((
                "n_leaves".into(),
                crate::models::n_leaves(&m.trees).to_string(),
            ));
        }
        Model::Causal(m) => {
            fields.push((
                "feature_importances".into(),
                json_list(&m.feature_importances),
            ));
            fields.push((
                "n_leaves".into(),
                crate::models::n_leaves(&m.trees).to_string(),
            ));
            fields.push(("ci_group_size".into(), m.ci_group_size.to_string()));
        }
        Model::Survival(m) => {
            fields.push((
                "feature_importances".into(),
                json_list(&m.feature_importances),
            ));
            fields.push((
                "n_leaves".into(),
                crate::models::n_leaves(&m.trees).to_string(),
            ));
            fields.push(("unique_times".into(), json_list(&m.times)));
        }
        Model::Spectral(m) => {
            fields.push(("n_components".into(), m.n_components().to_string()));
            fields.push(("eigenvalues".into(), json_list(&m.eigenvalues)));
            fields.push(("diffusion_time".into(), json_f64(m.diffusion_time)));
            fields.push(("source_kind".into(), json_str(kind(&m.source))));
        }
        Model::TargetEncoder(m) => {
            let priors: Vec<f64> = m.encoders.iter().map(|e| e.prior).collect();
            fields.push(("priors".into(), json_list(&priors)));
        }
        Model::ProbReg(m) => {
            fields.push(("n_outputs".into(), m.distribution.target_dim().to_string()));
            fields.push((
                "feature_importances".into(),
                json_list(&m.feature_importances),
            ));
            fields.push(("best_iteration".into(), opt_usize(m.best_iteration)));
            fields.push(("eval_history".into(), json_list(&m.eval_history)));
            push_log(&mut fields, &m.log);
            let pn: Vec<String> = m
                .distribution
                .param_names()
                .iter()
                .map(|s| json_str(s))
                .collect();
            fields.push(("param_names".into(), format!("[{}]", pn.join(","))));
        }
    }
    let body: Vec<String> = fields
        .into_iter()
        .map(|(k, v)| format!("{}:{}", json_str(&k), v))
        .collect();
    format!("{{{}}}", body.join(","))
}
