//! Hyper-parameter parsing shared by all bindings.
//!
//! Bindings send a **flat JSON object** (`{"n_trees": 100, "max_depth": null}`).
//! This module is the single source of truth for parameter names, defaults and
//! validation: [`param_names`] lists the keys each model accepts, and unknown keys
//! are rejected, so a binding cannot silently drift from the core.

use std::collections::{BTreeMap, BTreeSet};

use crate::binning::{BinningConfig, BinningMethod};
use crate::distribution::Distribution;
use crate::error::{BambooForestError, Result, ensure_param};
use crate::metrics::{Metric, StopRule};
use crate::models::arf::ArfConfig;
use crate::models::boosting::{AUTO_MAX_ITER, BoostConfig, BoostingType, Sampling};
use crate::models::cat_encoding::{CatCombinations, CatEncoding};
use crate::models::causal::CausalConfig;
use crate::models::density::{DensityConfig, LeafModel};
use crate::models::embedding::EmbeddingConfig;
use crate::models::encoder::{FrequencyEncoderConfig, TargetEncoderConfig};
use crate::models::forest::{FOREST_HONEST_FRACTION, ForestConfig, ForestTask};
use crate::models::isolation::{IsolationConfig, IsolationMethod};
use crate::models::probreg::ProbRegConfig;
use crate::models::spectral::SpectralConfig;
use crate::models::survival::{SurvivalConfig, SurvivalEstimator};
use crate::objective::Loss;
use crate::objective::rank::{PairMetric, RankLoss};
use crate::tree::{
    GrowthPolicy, LeafEstimation, MaxFeatures, ObliqueConfig, ObliqueSpace, Splitter, TreeConfig,
};

/// A JSON scalar.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

/// A set of named parameters that tracks which keys were read.
#[derive(Debug, Default)]
pub struct Params {
    map: BTreeMap<String, Value>,
    read: BTreeSet<&'static str>,
}

fn invalid(key: &str, expected: &str, got: &Value) -> BambooForestError {
    BambooForestError::InvalidParameter(format!("'{key}' must be {expected}, got {got:?}"))
}

impl Params {
    /// Parse a flat JSON object.
    pub fn from_json(text: &str) -> Result<Self> {
        Ok(Self {
            map: json::parse_flat_object(text)?,
            read: BTreeSet::new(),
        })
    }

    fn get(&mut self, key: &'static str) -> Option<&Value> {
        self.read.insert(key);
        match self.map.get(key) {
            None | Some(Value::Null) => None,
            v => v,
        }
    }

    pub fn f64(&mut self, key: &'static str, default: f64) -> Result<f64> {
        Ok(self.opt_f64(key)?.unwrap_or(default))
    }

    pub fn opt_f64(&mut self, key: &'static str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Float(v)) => Ok(Some(*v)),
            Some(Value::Int(v)) => Ok(Some(*v as f64)),
            Some(v) => Err(invalid(key, "a number", v)),
        }
    }

    /// A number, or `,`-separated numbers in a string.
    pub fn f64_list(&mut self, key: &'static str, default: &[f64]) -> Result<Vec<f64>> {
        match self.get(key) {
            None => Ok(default.to_vec()),
            Some(Value::Float(v)) => Ok(vec![*v]),
            Some(Value::Int(v)) => Ok(vec![*v as f64]),
            Some(Value::Str(s)) => {
                let s = s.clone();
                parse_f64_list(key, &s)
            }
            Some(v) => Err(invalid(key, "a number or a list of numbers", v)),
        }
    }

    pub fn usize(&mut self, key: &'static str, default: usize) -> Result<usize> {
        Ok(self.opt_usize(key)?.unwrap_or(default))
    }

    pub fn opt_usize(&mut self, key: &'static str) -> Result<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
            Some(v) => Err(invalid(key, "a non-negative integer", v)),
        }
    }

    pub fn i64(&mut self, key: &'static str, default: i64) -> Result<i64> {
        match self.get(key) {
            None => Ok(default),
            Some(Value::Int(v)) => Ok(*v),
            Some(v) => Err(invalid(key, "an integer", v)),
        }
    }

    pub fn bool(&mut self, key: &'static str, default: bool) -> Result<bool> {
        match self.get(key) {
            None => Ok(default),
            Some(Value::Bool(v)) => Ok(*v),
            Some(v) => Err(invalid(key, "a boolean", v)),
        }
    }

    pub fn opt_str(&mut self, key: &'static str) -> Result<Option<String>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Str(s)) => Ok(Some(s.clone())),
            Some(v) => Err(invalid(key, "a string", v)),
        }
    }

    pub fn str(&mut self, key: &'static str, default: &str) -> Result<String> {
        Ok(self.opt_str(key)?.unwrap_or_else(|| default.to_string()))
    }

    /// `null` / "all" / "sqrt" / "log2" / float fraction / int count; an explicit
    /// `null` means all features (scikit-learn's `None`), an absent key the default.
    pub fn max_features(&mut self, key: &'static str, default: MaxFeatures) -> Result<MaxFeatures> {
        if matches!(self.map.get(key), Some(Value::Null)) {
            self.read.insert(key);
            return Ok(MaxFeatures::All);
        }
        Ok(match self.get(key) {
            None => default,
            Some(Value::Str(s)) => match s.as_str() {
                "all" => MaxFeatures::All,
                "sqrt" => MaxFeatures::Sqrt,
                "log2" => MaxFeatures::Log2,
                _ => {
                    return Err(invalid(
                        key,
                        "'all', 'sqrt', 'log2', a float or an int",
                        &Value::Str(s.clone()),
                    ));
                }
            },
            Some(Value::Float(f)) => MaxFeatures::Fraction(*f),
            Some(Value::Int(n)) if *n >= 1 => MaxFeatures::Count(*n as usize),
            Some(v) => return Err(invalid(key, "'all', 'sqrt', 'log2', a float or an int", v)),
        })
    }

    /// Whether `key` holds a value other than `null` (does not mark it read).
    pub fn is_set(&self, key: &str) -> bool {
        !matches!(self.map.get(key), None | Some(Value::Null))
    }

    /// Reject keys that no builder read.
    pub fn finish(self) -> Result<()> {
        let unknown: Vec<&String> = self
            .map
            .keys()
            .filter(|k| !self.read.contains(k.as_str()))
            .collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            Err(BambooForestError::InvalidParameter(format!(
                "unknown parameter(s): {unknown:?}"
            )))
        }
    }

    /// Keys read so far.
    pub fn read_keys(&self) -> Vec<&'static str> {
        self.read.iter().copied().collect()
    }
}

/// Tree parameters (`defaults` provides model-specific defaults; an honest
/// default leaf estimation also gives the default `honest_fraction`, else 0.5).
pub fn tree_config(p: &mut Params, defaults: &TreeConfig) -> Result<TreeConfig> {
    tree_config_with(p, defaults, 0.5)
}

/// [`tree_config`] whose `honest_fraction` defaults to `honest_fraction` when
/// `defaults` grows adaptive leaves.
fn tree_config_with(
    p: &mut Params,
    defaults: &TreeConfig,
    honest_fraction: f64,
) -> Result<TreeConfig> {
    let growth = match p.opt_str("growth")? {
        Some(s) => GrowthPolicy::parse(&s)?,
        None => defaults.growth,
    };
    let splitter = match p.opt_str("splitter")? {
        Some(s) => Splitter::parse(&s)?,
        None => defaults.splitter,
    };
    let honest = p.bool(
        "honest",
        matches!(defaults.leaf_estimation, LeafEstimation::Honest(_)),
    )?;
    let honest_fraction = p.f64(
        "honest_fraction",
        match defaults.leaf_estimation {
            LeafEstimation::Honest(f) => f,
            LeafEstimation::Shared => honest_fraction,
        },
    )?;
    let max_depth = match p.get("max_depth").cloned() {
        None => {
            if growth == GrowthPolicy::Oblivious {
                defaults.max_depth.or(Some(6))
            } else {
                defaults.max_depth
            }
        }
        Some(Value::Int(d)) if d >= 1 => Some(d as usize),
        Some(v) => return Err(invalid("max_depth", "a positive integer or null", &v)),
    };
    let oblique = p.bool("oblique", defaults.oblique.is_some())?;
    let d_oblique = defaults.oblique.unwrap_or_default();
    let oblique_cfg = ObliqueConfig {
        space: match p.opt_str("oblique_space")? {
            Some(s) => ObliqueSpace::parse(&s)?,
            None => d_oblique.space,
        },
        features: p.opt_f64("oblique_features")?.or(d_oblique.features),
        projections: p
            .opt_usize("oblique_projections")?
            .or(d_oblique.projections),
    };
    let cfg = TreeConfig {
        growth,
        splitter,
        leaf_estimation: if honest {
            LeafEstimation::Honest(honest_fraction)
        } else {
            LeafEstimation::Shared
        },
        max_depth,
        max_leaves: p.opt_usize("max_leaves")?.or(defaults.max_leaves),
        min_samples_leaf: p.usize("min_samples_leaf", defaults.min_samples_leaf)?,
        min_samples_split: p.usize("min_samples_split", defaults.min_samples_split)?,
        min_hessian_leaf: p.f64("min_child_weight", defaults.min_hessian_leaf)?,
        min_gain: p.f64("min_gain", defaults.min_gain)?,
        l2: p.f64("l2_reg", defaults.l2)?,
        l1: p.f64("l1_reg", defaults.l1)?,
        max_features: p.max_features("max_features", defaults.max_features)?,
        max_cat_onehot: p.usize("max_cat_onehot", defaults.max_cat_onehot)?,
        cat_smooth: p.f64("cat_smooth", defaults.cat_smooth)?,
        monotone: match p.opt_str("monotone_constraints")? {
            None => defaults.monotone.clone(),
            Some(text) => parse_monotone(&text)?,
        },
        interactions: match p.opt_str("interaction_constraints")? {
            None => defaults.interactions.clone(),
            Some(text) => parse_interactions(&text)?,
        },
        score_noise: 0.0,
        oblique: oblique.then_some(oblique_cfg),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Monotone constraints as a comma-separated list of `-1`, `0`, `1` (one per feature).
fn parse_monotone(text: &str) -> Result<Vec<i8>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|t| match t.trim() {
            "1" | "+1" => Ok(1),
            "0" => Ok(0),
            "-1" => Ok(-1),
            other => Err(BambooForestError::InvalidParameter(format!(
                "monotone_constraints: expected -1, 0 or 1, got '{other}'"
            ))),
        })
        .collect()
}

/// A comma-separated list of non-negative integers (one per feature).
fn parse_usize_list(key: &str, text: &str) -> Result<Vec<usize>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|t| {
            t.trim().parse::<usize>().map_err(|_| {
                BambooForestError::InvalidParameter(format!(
                    "{key}: expected a non-negative integer, got '{}'",
                    t.trim()
                ))
            })
        })
        .collect()
}

/// A comma-separated list of numbers (empty: none).
/// `,`-separated eval metrics for a loss whose natural metric is `natural`.
fn parse_metrics(text: &str, natural: Metric) -> Result<Vec<Metric>> {
    let mut out: Vec<Metric> = Vec::new();
    for name in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let m = Metric::parse_for(name, natural)?;
        if out.iter().any(|o| o.label() == m.label()) {
            return Err(BambooForestError::InvalidParameter(format!(
                "eval_metric: '{}' is given twice",
                m.label()
            )));
        }
        out.push(m);
    }
    Ok(out)
}

fn parse_f64_list(key: &str, text: &str) -> Result<Vec<f64>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|t| {
            t.trim().parse::<f64>().map_err(|_| {
                BambooForestError::InvalidParameter(format!(
                    "{key}: expected a number, got '{}'",
                    t.trim()
                ))
            })
        })
        .collect()
}

/// Interaction constraints as `;`-separated groups of `,`-separated feature
/// indices, e.g. `"0,1;2,3,4"`.
fn parse_interactions(text: &str) -> Result<Vec<Vec<usize>>> {
    text.split(';')
        .filter(|g| !g.trim().is_empty())
        .map(|g| {
            g.split(',')
                .map(|t| {
                    t.trim().parse::<usize>().map_err(|_| {
                        BambooForestError::InvalidParameter(format!(
                            "interaction_constraints: expected a feature index, got '{}'",
                            t.trim()
                        ))
                    })
                })
                .collect()
        })
        .collect()
}

/// Binning parameters.
pub fn binning_config(p: &mut Params, defaults: &BinningConfig) -> Result<BinningConfig> {
    Ok(BinningConfig {
        method: match p.opt_str("binning")? {
            Some(s) => BinningMethod::parse(&s)?,
            None => defaults.method,
        },
        max_bins: p.usize("max_bins", defaults.max_bins)?,
        feature_max_bins: match p.opt_str("feature_max_bins")? {
            None => defaults.feature_max_bins.clone(),
            Some(text) => parse_usize_list("feature_max_bins", &text)?,
        },
        point_masses: p.bool("point_masses", defaults.point_masses)?,
        max_categorical_bins: p.usize("max_categorical_bins", defaults.max_categorical_bins)?,
        subsample: p.usize("binning_subsample", defaults.subsample)?,
        seed: defaults.seed,
    })
}

fn seed(p: &mut Params) -> Result<u64> {
    Ok(p.i64("seed", 0)? as u64)
}

fn n_jobs(p: &mut Params) -> Result<i32> {
    Ok(p.i64("n_jobs", -1)? as i32)
}

/// Random forest task (`task` = "classification" | "regression", `n_outputs`).
pub fn forest_task(p: &mut Params) -> Result<ForestTask> {
    let k = p.usize("n_outputs", 1)?;
    match p.str("task", "regression")?.as_str() {
        "regression" => Ok(ForestTask::Regression {
            n_targets: k.max(1),
        }),
        "classification" => Ok(ForestTask::Classification {
            n_classes: k.max(2),
        }),
        t => Err(BambooForestError::InvalidParameter(format!(
            "unknown task '{t}'"
        ))),
    }
}

/// Random forest configuration.
pub fn forest_config(p: &mut Params, task: ForestTask) -> Result<ForestConfig> {
    let d = ForestConfig::default_for(task);
    Ok(ForestConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        tree: tree_config_with(p, &d.tree, FOREST_HONEST_FRACTION)?,
        bootstrap: p.bool("bootstrap", d.bootstrap)?,
        max_samples: p.f64("max_samples", d.max_samples)?,
        oob_score: p.bool("oob_score", d.oob_score)?,
        store_leaf_targets: p.bool("store_leaf_targets", d.store_leaf_targets)?,
        binning: binning_config(p, &d.binning)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Boosting configuration (`n_classes` is used by classification losses,
/// `n_outputs` by multi-output regression).
pub fn boost_config(p: &mut Params) -> Result<BoostConfig> {
    let n_classes = p.usize("n_classes", 2)?;
    let n_outputs = p.usize("n_outputs", 1)?;
    let loss_name = p.str("loss", "squared_error")?;
    let loss_param = p.opt_f64("loss_param")?;
    let loss = Loss::parse(&loss_name, n_classes, n_outputs, loss_param)?;
    boost_config_for(p, loss, true)
}

/// Learning-to-rank configuration (model kind `rank`): boosting with a
/// ranking loss and its settings.
pub fn rank_config(p: &mut Params) -> Result<BoostConfig> {
    let name = p.str("loss", "yetirank")?;
    let mut r = RankLoss::parse(&name).ok_or_else(|| {
        BambooForestError::InvalidParameter(format!(
            "unknown ranking loss '{name}' (expected 'yetirank', 'lambdarank', 'pairwise', \
             'xendcg', 'query_rmse' or 'query_softmax')"
        ))
    })?;
    if let Some(m) = p.opt_str("rank_metric")? {
        r.metric = match m.as_str() {
            "ndcg" => PairMetric::Ndcg,
            "map" => PairMetric::Map,
            "classic" => PairMetric::Classic,
            other => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "rank_metric must be 'ndcg', 'map' or 'classic', got '{other}'"
                )));
            }
        };
    }
    r.top_k = p.opt_usize("rank_top_k")?;
    r.pairs_per_sample = p.opt_usize("rank_pairs_per_sample")?;
    r.sigma = p.f64("rank_sigma", r.sigma)?;
    r.exp_gain = p.bool("rank_exp_gain", r.exp_gain)?;
    r.normalize = p.bool("rank_normalize", r.normalize)?;
    r.score_normalize = p.bool("rank_score_normalize", r.score_normalize)?;
    r.permutations = p.usize("rank_permutations", r.permutations)?;
    r.decay = p.f64("rank_decay", r.decay)?;
    r.neighbors = p.usize("rank_neighbors", r.neighbors)?;
    r.validate_params()?;
    boost_config_for(p, Loss::Rank(r), false)
}

/// Boosting parameters shared by every loss; `pointwise` reads those that
/// only apply to per-row losses (leaf refitting, ordered boosting).
fn boost_config_for(p: &mut Params, loss: Loss, pointwise: bool) -> Result<BoostConfig> {
    let d = BoostConfig::default_for(loss);
    // An integer is the number of trees; "auto" (the default of pointwise
    // losses) chooses it from the data, growing at most AUTO_MAX_ITER.
    let n_iter = match p.get("n_iter").cloned() {
        None if pointwise => None,
        None => Some(d.n_iter),
        Some(Value::Str(s)) if s == "auto" => None,
        Some(Value::Int(v)) if v >= 1 => Some(v as usize),
        Some(v) => return Err(invalid("n_iter", "a positive integer or 'auto'", &v)),
    };
    Ok(BoostConfig {
        n_iter: n_iter.unwrap_or(AUTO_MAX_ITER),
        auto_iterations: n_iter.is_none(),
        learning_rate: p.f64("learning_rate", d.learning_rate)?,
        loss,
        tree: tree_config(p, &d.tree)?,
        subsample: p.f64("subsample", d.subsample)?,
        sampling: match p.opt_str("sampling")? {
            Some(v) => Sampling::parse(&v)?,
            None => d.sampling,
        },
        binning: binning_config(p, &d.binning)?,
        early_stopping_rounds: p.opt_usize("early_stopping_rounds")?,
        eval_metrics: match p.opt_str("eval_metric")? {
            None => Vec::new(),
            Some(text) => parse_metrics(&text, loss.default_metric())?,
        },
        tolerance: p.f64_list("tolerance", &d.tolerance)?,
        early_stopping_rule: StopRule::parse(&p.str("early_stopping_rule", "first")?)?,
        stop_hook: None,
        cat_encoding: match p.str("cat_encoding", "auto")?.as_str() {
            "auto" => CatEncoding::Auto,
            "native" => CatEncoding::Native,
            "target" => CatEncoding::Target,
            other => {
                return Err(BambooForestError::InvalidParameter(format!(
                    "cat_encoding must be 'auto', 'native' or 'target', got '{other}'"
                )));
            }
        },
        cat_prior_weight: p.f64("cat_prior_weight", d.cat_prior_weight)?,
        // "auto" (the default of pointwise losses) combines the features
        // encoded by target statistics; an integer, every categorical feature.
        cat_combinations: match p.get("cat_combinations").cloned() {
            None if pointwise => CatCombinations::Auto,
            None => d.cat_combinations,
            Some(Value::Str(s)) if s == "auto" => CatCombinations::Auto,
            Some(Value::Int(v)) if (1..=4).contains(&v) => CatCombinations::UpTo(v as usize),
            Some(v) => return Err(invalid("cat_combinations", "1 to 4 or 'auto'", &v)),
        },
        cat_priors: match p.opt_str("cat_priors")? {
            None => d.cat_priors.clone(),
            Some(text) => parse_f64_list("cat_priors", &text)?,
        },
        cat_counter: p.bool("cat_counter", d.cat_counter)?,
        random_strength: p.f64("random_strength", d.random_strength)?,
        leaf_refit: if pointwise {
            p.bool("leaf_refit", d.leaf_refit)?
        } else {
            false
        },
        boosting_type: match pointwise.then(|| p.opt_str("boosting_type")).transpose()? {
            Some(Some(v)) => BoostingType::parse(&v)?,
            _ => d.boosting_type,
        },
        n_permutations: if pointwise {
            p.usize("n_permutations", d.n_permutations)?
        } else {
            d.n_permutations
        },
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Isolation forest configuration.
pub fn isolation_config(p: &mut Params) -> Result<IsolationConfig> {
    let d = IsolationConfig::default();
    let extension_level = p.opt_usize("extension_level")?;
    let n_hyperplanes = p.opt_usize("n_hyperplanes")?;
    let method_name = p.str("method", "standard")?;
    ensure_param!(
        n_hyperplanes.is_none() || method_name == "sciforest",
        "n_hyperplanes requires method='sciforest'"
    );
    let method = match method_name.as_str() {
        "standard" => {
            ensure_param!(
                extension_level.is_none(),
                "extension_level requires method='extended', 'sciforest' or 'generalized'"
            );
            IsolationMethod::Standard
        }
        "extended" => IsolationMethod::Extended { extension_level },
        "generalized" => IsolationMethod::Generalized { extension_level },
        "sciforest" => IsolationMethod::SciForest {
            extension_level,
            n_hyperplanes: n_hyperplanes.unwrap_or(10),
        },
        other => {
            return Err(BambooForestError::InvalidParameter(format!(
                "method must be 'standard', 'extended', 'sciforest' or 'generalized', got '{other}'"
            )));
        }
    };
    Ok(IsolationConfig {
        method,
        n_trees: p.usize("n_trees", d.n_trees)?,
        max_samples: p.opt_usize("max_samples")?,
        contamination: p.opt_f64("contamination")?,
        bootstrap: p.bool("bootstrap", d.bootstrap)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Random trees embedding configuration.
pub fn embedding_config(p: &mut Params) -> Result<EmbeddingConfig> {
    let d = EmbeddingConfig::default();
    Ok(EmbeddingConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        max_depth: p.usize("max_depth", d.max_depth)?,
        min_samples_split: p.usize("min_samples_split", d.min_samples_split)?,
        min_samples_leaf: p.usize("min_samples_leaf", d.min_samples_leaf)?,
        oblique_features: {
            let oblique = p.bool("oblique", false)?;
            let k = p.opt_f64("oblique_features")?;
            oblique.then(|| k.unwrap_or(EMBEDDING_OBLIQUE_FEATURES))
        },
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Default features per direction of oblique random trees embeddings.
pub const EMBEDDING_OBLIQUE_FEATURES: f64 = 3.0;

/// Spectral embedding configuration (built from a fitted tree model, see
/// [`crate::api::spectral`]).
pub fn spectral_config(p: &mut Params) -> Result<SpectralConfig> {
    let d = SpectralConfig::default();
    Ok(SpectralConfig {
        n_components: p.usize("n_components", d.n_components)?,
        diffusion_time: p.f64("diffusion_time", d.diffusion_time)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Density estimation configuration.
pub fn density_config(p: &mut Params) -> Result<DensityConfig> {
    let d = DensityConfig::default();
    Ok(DensityConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        min_leaf_size: p.usize("min_leaf_size", d.min_leaf_size)?,
        max_leaf_size: p.usize("max_leaf_size", d.max_leaf_size)?,
        max_depth: p.opt_usize("max_depth")?,
        max_features: p.max_features("max_features", d.max_features)?,
        sample_fraction: p.f64("sample_fraction", d.sample_fraction)?,
        prune_alpha: p.f64("prune_alpha", d.prune_alpha)?,
        cv_folds: p.usize("cv_folds", d.cv_folds)?,
        splitter: match p.opt_str("splitter")? {
            Some(s) => Splitter::parse(&s)?,
            None => d.splitter,
        },
        tail_weight: p.f64("tail_weight", d.tail_weight)?,
        leaf_model: match p.opt_str("leaf_model")? {
            Some(s) => LeafModel::parse(&s)?,
            None => d.leaf_model,
        },
        rotation: p.bool("rotation", d.rotation)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Adversarial random forest configuration.
pub fn arf_config(p: &mut Params) -> Result<ArfConfig> {
    let d = ArfConfig::default();
    Ok(ArfConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        min_samples_leaf: p.usize("min_samples_leaf", d.min_samples_leaf)?,
        max_features: p.max_features("max_features", d.max_features)?,
        max_iter: p.usize("max_iter", d.max_iter)?,
        delta: p.f64("delta", d.delta)?,
        smoothing: p.f64("smoothing", d.smoothing)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Causal forest configuration.
pub fn causal_config(p: &mut Params) -> Result<CausalConfig> {
    let d = CausalConfig::default();
    Ok(CausalConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        min_samples_leaf: p.usize("min_samples_leaf", d.min_samples_leaf)?,
        max_features: p.max_features("max_features", d.max_features)?,
        sample_fraction: p.f64("sample_fraction", d.sample_fraction)?,
        honest: p.bool("honest", d.honest)?,
        honest_fraction: p.f64("honest_fraction", d.honest_fraction)?,
        alpha: p.f64("alpha", d.alpha)?,
        imbalance_penalty: p.f64("imbalance_penalty", d.imbalance_penalty)?,
        ci_group_size: p.usize("ci_group_size", d.ci_group_size)?,
        binning: binning_config(p, &d.binning)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Survival forest configuration.
pub fn survival_config(p: &mut Params) -> Result<SurvivalConfig> {
    let d = SurvivalConfig::default();
    Ok(SurvivalConfig {
        n_trees: p.usize("n_trees", d.n_trees)?,
        min_samples_leaf: p.usize("min_samples_leaf", d.min_samples_leaf)?,
        max_features: p.max_features("max_features", d.max_features)?,
        sample_fraction: p.f64("sample_fraction", d.sample_fraction)?,
        honest: p.bool("honest", d.honest)?,
        honest_fraction: p.f64("honest_fraction", d.honest_fraction)?,
        alpha: p.f64("alpha", d.alpha)?,
        prediction: SurvivalEstimator::parse(&p.str("prediction_type", d.prediction.name())?)?,
        binning: binning_config(p, &d.binning)?,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Frequency encoder configuration.
pub fn frequency_encoder_config(p: &mut Params) -> Result<FrequencyEncoderConfig> {
    let d = FrequencyEncoderConfig::default();
    Ok(FrequencyEncoderConfig {
        normalize: p.bool("normalize", d.normalize)?,
    })
}

/// Target encoder configuration.
pub fn target_encoder_config(p: &mut Params) -> Result<TargetEncoderConfig> {
    let d = TargetEncoderConfig::default();
    Ok(TargetEncoderConfig {
        prior_weight: p.f64("prior_weight", d.prior_weight)?,
        seed: seed(p)?,
    })
}

/// Probabilistic regression configuration.
pub fn probreg_config(p: &mut Params) -> Result<ProbRegConfig> {
    let name = p.str("distribution", "normal")?;
    let df = p.opt_f64("df")?;
    let power = p.opt_f64("tweedie_power")?;
    let mut dist = Distribution::parse(&name, df, power)?;
    let n_outputs = p.opt_usize("n_outputs")?;
    match &mut dist {
        Distribution::Multivariate(m) => m.dim = n_outputs.unwrap_or(2),
        _ => ensure_param!(
            n_outputs.is_none_or(|k| k == 1),
            "distribution '{name}' has one output; use 'multivariate_normal' or \
             'multivariate_student_t' for several"
        ),
    }
    let d = ProbRegConfig::default_for(dist);
    Ok(ProbRegConfig {
        distribution: dist,
        n_iter: p.usize("n_iter", d.n_iter)?,
        learning_rate: p.f64("learning_rate", d.learning_rate)?,
        tree: tree_config(p, &d.tree)?,
        natural_gradient: p.bool("natural_gradient", d.natural_gradient)?,
        subsample: p.f64("subsample", d.subsample)?,
        binning: binning_config(p, &d.binning)?,
        early_stopping_rounds: p.opt_usize("early_stopping_rounds")?,
        stop_hook: None,
        seed: seed(p)?,
        n_jobs: n_jobs(p)?,
    })
}

/// Model kinds accepted by [`param_names`].
pub const MODEL_KINDS: [&str; 13] = [
    "forest",
    "boost",
    "rank",
    "isolation",
    "embedding",
    "density",
    "probreg",
    "target_encoder",
    "frequency_encoder",
    "spectral",
    "arf",
    "causal",
    "survival",
];

/// Every parameter key accepted by a model kind, sorted.
pub fn param_names(kind: &str) -> Result<Vec<&'static str>> {
    let mut p = Params::default();
    match kind {
        "forest" => {
            let task = forest_task(&mut p)?;
            {
                forest_config(&mut p, task)?;
            }
        }
        "boost" => {
            boost_config(&mut p)?;
        }
        "rank" => {
            rank_config(&mut p)?;
        }
        "isolation" => {
            isolation_config(&mut p)?;
        }
        "embedding" => {
            embedding_config(&mut p)?;
        }
        "density" => {
            density_config(&mut p)?;
        }
        "probreg" => {
            probreg_config(&mut p)?;
        }
        "target_encoder" => {
            target_encoder_config(&mut p)?;
        }
        "frequency_encoder" => {
            frequency_encoder_config(&mut p)?;
        }
        "spectral" => {
            spectral_config(&mut p)?;
        }
        "arf" => {
            arf_config(&mut p)?;
        }
        "causal" => {
            causal_config(&mut p)?;
        }
        "survival" => {
            survival_config(&mut p)?;
        }
        _ => {
            return Err(BambooForestError::InvalidParameter(format!(
                "unknown model kind '{kind}'"
            )));
        }
    }
    Ok(p.read_keys())
}

/// Minimal parser for flat JSON objects of scalars.
mod json {
    use super::Value;
    use crate::error::{BambooForestError, Result};
    use std::collections::BTreeMap;

    struct P<'a> {
        s: &'a [u8],
        i: usize,
    }

    fn err(msg: &str) -> BambooForestError {
        BambooForestError::InvalidParameter(format!("invalid parameter JSON: {msg}"))
    }

    impl P<'_> {
        fn ws(&mut self) {
            while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
        }
        fn eat(&mut self, c: u8) -> Result<()> {
            self.ws();
            if self.s.get(self.i) == Some(&c) {
                self.i += 1;
                Ok(())
            } else {
                Err(err(&format!("expected '{}'", c as char)))
            }
        }
        fn string(&mut self) -> Result<String> {
            self.eat(b'"')?;
            let mut out = String::new();
            loop {
                let c = *self
                    .s
                    .get(self.i)
                    .ok_or_else(|| err("unterminated string"))?;
                self.i += 1;
                match c {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let e = *self.s.get(self.i).ok_or_else(|| err("bad escape"))?;
                        self.i += 1;
                        match e {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'n' => out.push('\n'),
                            b't' => out.push('\t'),
                            b'r' => out.push('\r'),
                            b'u' => {
                                let hex = self
                                    .s
                                    .get(self.i..self.i + 4)
                                    .ok_or_else(|| err("bad \\u escape"))?;
                                let code = u32::from_str_radix(
                                    std::str::from_utf8(hex).map_err(|_| err("bad hex"))?,
                                    16,
                                )
                                .map_err(|_| err("bad hex"))?;
                                out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                                self.i += 4;
                            }
                            _ => return Err(err("bad escape")),
                        }
                    }
                    _ => {
                        // Copy a run of UTF-8 bytes.
                        let start = self.i - 1;
                        while self.i < self.s.len()
                            && self.s[self.i] != b'"'
                            && self.s[self.i] != b'\\'
                        {
                            self.i += 1;
                        }
                        out.push_str(
                            std::str::from_utf8(&self.s[start..self.i])
                                .map_err(|_| err("invalid utf-8"))?,
                        );
                    }
                }
            }
        }
        fn value(&mut self) -> Result<Value> {
            self.ws();
            let rest = &self.s[self.i..];
            for (lit, v) in [
                (&b"null"[..], Value::Null),
                (b"true", Value::Bool(true)),
                (b"false", Value::Bool(false)),
            ] {
                if rest.starts_with(lit) {
                    self.i += lit.len();
                    return Ok(v);
                }
            }
            if rest.first() == Some(&b'"') {
                return Ok(Value::Str(self.string()?));
            }
            let start = self.i;
            while self.i < self.s.len()
                && matches!(
                    self.s[self.i],
                    b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                )
            {
                self.i += 1;
            }
            let t = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| err("bad number"))?;
            if t.is_empty() {
                return Err(err("expected a scalar value"));
            }
            if !t.contains(['.', 'e', 'E']) {
                if let Ok(v) = t.parse::<i64>() {
                    return Ok(Value::Int(v));
                }
            }
            t.parse::<f64>()
                .map(Value::Float)
                .map_err(|_| err("bad number"))
        }
    }

    pub fn parse_flat_object(text: &str) -> Result<BTreeMap<String, Value>> {
        let mut p = P {
            s: text.as_bytes(),
            i: 0,
        };
        let mut map = BTreeMap::new();
        p.eat(b'{')?;
        p.ws();
        if p.s.get(p.i) == Some(&b'}') {
            p.i += 1;
        } else {
            loop {
                let k = p.string()?;
                p.eat(b':')?;
                let v = p.value()?;
                if map.insert(k.clone(), v).is_some() {
                    return Err(err(&format!("duplicate key '{k}'")));
                }
                p.ws();
                match p.s.get(p.i) {
                    Some(b',') => p.i += 1,
                    Some(b'}') => {
                        p.i += 1;
                        break;
                    }
                    _ => return Err(err("expected ',' or '}'")),
                }
            }
        }
        p.ws();
        if p.i != p.s.len() {
            return Err(err("trailing characters"));
        }
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_rejects_unknown() {
        let mut p = Params::from_json(
            r#"{"n_trees": 10, "max_depth": null, "max_features": "sqrt", "x\u00e9": 1.5e0}"#,
        )
        .unwrap();
        let cfg = forest_config(&mut p, ForestTask::Classification { n_classes: 2 }).unwrap();
        assert_eq!(cfg.n_trees, 10);
        assert_eq!(cfg.tree.max_features, MaxFeatures::Sqrt);
        assert!(p.finish().is_err());
        // An explicit null is "all features", not the classifier's default sqrt.
        let mut q = Params::from_json(r#"{"max_features": null}"#).unwrap();
        assert_eq!(
            q.max_features("max_features", MaxFeatures::Sqrt).unwrap(),
            MaxFeatures::All
        );
        let mut q = Params::from_json("{}").unwrap();
        assert_eq!(
            q.max_features("max_features", MaxFeatures::Sqrt).unwrap(),
            MaxFeatures::Sqrt
        );
    }

    #[test]
    fn auto_combinations_for_pointwise_boosters_only() {
        let combos = |json: &str, rank: bool| {
            let mut p = Params::from_json(json).unwrap();
            let cfg = if rank {
                rank_config(&mut p)
            } else {
                boost_config(&mut p)
            };
            cfg.map(|c| c.cat_combinations)
        };
        assert_eq!(combos("{}", false).unwrap(), CatCombinations::Auto);
        assert_eq!(combos("{}", true).unwrap(), CatCombinations::UpTo(1));
        let auto = r#"{"cat_combinations": "auto"}"#;
        assert_eq!(combos(auto, true).unwrap(), CatCombinations::Auto);
        let three = r#"{"cat_combinations": 3}"#;
        assert_eq!(combos(three, false).unwrap(), CatCombinations::UpTo(3));
        for bad in ["0", "5", "\"all\"", "2.5"] {
            let json = format!(r#"{{"cat_combinations": {bad}}}"#);
            let err = combos(&json, false).unwrap_err().to_string();
            assert!(err.contains("1 to 4 or 'auto'"), "{err}");
        }
    }

    #[test]
    fn forest_leaves_are_honest_for_classification_only() {
        let leaves = |json: &str, task| {
            let mut p = Params::from_json(json).unwrap();
            forest_config(&mut p, task).unwrap().tree.leaf_estimation
        };
        let clf = ForestTask::Classification { n_classes: 2 };
        let reg = ForestTask::Regression { n_targets: 1 };
        let honest = LeafEstimation::Honest(FOREST_HONEST_FRACTION);
        assert_eq!(leaves("{}", clf), honest);
        assert_eq!(leaves(r#"{"honest": null}"#, clf), honest);
        assert_eq!(leaves(r#"{"honest": false}"#, clf), LeafEstimation::Shared);
        assert_eq!(leaves("{}", reg), LeafEstimation::Shared);
        assert_eq!(leaves(r#"{"honest": true}"#, reg), honest);
        assert_eq!(
            leaves(r#"{"honest_fraction": 0.4}"#, clf),
            LeafEstimation::Honest(0.4)
        );
        // Boosters keep held-out halves.
        let mut p = Params::from_json(r#"{"honest": true}"#).unwrap();
        let cfg = boost_config(&mut p).unwrap();
        assert_eq!(cfg.tree.leaf_estimation, LeafEstimation::Honest(0.5));
    }

    #[test]
    fn names_cover_all_kinds() {
        for k in MODEL_KINDS {
            let names = param_names(k).unwrap();
            // The frequency encoder is deterministic and takes no seed.
            assert_eq!(names.contains(&"seed"), k != "frequency_encoder", "{k}");
        }
        assert!(param_names("boost").unwrap().contains(&"growth"));
    }
}
