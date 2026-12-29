"""Single source of truth for hyper-parameter documentation.

Every estimator's numpydoc ``Parameters`` section is generated from
:data:`PARAMS` by :func:`document`, which fails at import time if a constructor
argument has no entry. Defaults are read from the signature, so the text never
disagrees with the code.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T", bound=type)

#: name -> (type description, explanation). Model-specific overrides go in
#: ``document(..., overrides=...)``.
PARAMS: dict[str, tuple[str, str]] = {
    # ensembles
    "n_estimators": ("int", "Number of trees (forests) or boosting iterations (boosting)."),
    "learning_rate": ("float", "Shrinkage applied to every tree's contribution."),
    "subsample": ("float", "Fraction of rows sampled (without replacement) for each tree."),
    "sampling": (
        "str",
        "Row sampling: ``'uniform'`` (each row with probability ``subsample``) or "
        "``'mvs'`` (minimal variance sampling: rows with large gradients are kept more "
        "often and reweighted).",
    ),
    "bootstrap": ("bool", "Draw rows with replacement for each tree."),
    "max_samples": (
        "float or None",
        "Fraction of rows drawn per tree; ``None`` uses all rows.",
    ),
    "oob_score": (
        "bool",
        "Estimate the generalisation score on out-of-bag rows (accuracy or R²); "
        "stored in ``oob_score_``.",
    ),
    # tree shape
    "growth": (
        "{'depthwise', 'leafwise', 'oblivious'}",
        "Tree growth policy: level by level, best-gain leaf first (use with "
        "``max_leaf_nodes``), or symmetric (oblivious) trees sharing one split per level.",
    ),
    "splitter": (
        "{'best', 'random'}",
        "``'best'`` scans every bin; ``'random'`` draws one random threshold per "
        "candidate feature (Extremely Randomized Trees), uniformly among the bin "
        "boundaries inside the node's range.",
    ),
    "max_depth": (
        "int or None",
        "Maximum tree depth; ``None`` = unlimited (not for oblivious trees).",
    ),
    "max_leaf_nodes": ("int or None", "Maximum number of leaves per tree."),
    "min_samples_split": ("int", "Minimum number of rows required to split a node."),
    "min_samples_leaf": (
        "int",
        "Minimum number of rows in a leaf. Oblivious trees may also have empty leaves "
        "(a level's split need not separate every node).",
    ),
    "min_child_weight": (
        "float",
        "Minimum sum of hessians (sample weights for forests) in a non-empty leaf; "
        "multi-output trees check the first output.",
    ),
    "min_impurity_decrease": (
        "float",
        "A split is made only if it decreases the weighted impurity by at least this "
        "value (scikit-learn semantics).",
    ),
    "min_gain": ("float", "Minimum (unnormalised) loss reduction for a split."),
    "l2_reg": ("float", "L2 regularisation of leaf values."),
    "l1_reg": ("float", "L1 regularisation of leaf values."),
    "max_features": (
        "{'sqrt', 'log2', 'all'}, int, float or None",
        "Candidate features per node: a rule, a count, or a fraction. ``None`` = all.",
    ),
    "honest": (
        "bool",
        "Honest trees (Wager & Athey 2018): leaf values are estimated on rows held out "
        "from structure learning, reducing adaptivity bias.",
    ),
    "honest_fraction": ("float", "Fraction of the rows held out for honest leaf estimation."),
    "oblique": (
        "bool",
        "Sparse oblique splits (Tomita et al. 2020): every node also tries random "
        "sparse directions ``±x_i ± x_j ...`` over the numerical features and splits "
        "on ``Σ ±v(x_i) <= t``. Categorical features keep axis-aligned splits. SHAP "
        "values and ONNX export are not available for oblique models.",
    ),
    "oblique_space": (
        "{'bin', 'raw', 'standardized'}",
        "Value of a feature in an oblique direction: its bin index scaled to a "
        "common range (a quantile rank with quantile bins: scale-free), its raw value "
        "(as in the paper), or its raw value divided by its standard deviation. The "
        "raw spaces keep a ``float32`` copy of the numerical features during training.",
    ),
    "oblique_features": (
        "float or None",
        "Average number of features per oblique direction (``λ·p`` in the paper); "
        "``None`` = 3, or 1 with fewer than 10 numerical features.",
    ),
    "oblique_projections": (
        "int or None",
        "Candidate directions per node (``d``); ``None`` = ``max_features`` applied "
        "to the numerical features. May exceed the number of features.",
    ),
    "max_cat_onehot": (
        "int",
        "Categorical features with at most this many categories in a node use "
        "one-vs-rest splits; above it, categories are ordered by gradient statistics.",
    ),
    "cat_smooth": ("float", "Smoothing of gradient statistics when ordering categories."),
    # discretisation
    "max_bins": (
        "int or mapping",
        "Maximum number of bins per numerical feature (missing values get their own "
        "bin), at most 65534. A mapping ``{feature: bins}`` (names or indices) sets it per "
        "feature; the other features keep the default.",
    ),
    "binning": (
        "{'quantile', 'greedy_logsum', 'uniform', 'kmeans', 'exact'}",
        "Bin edge algorithm: quantiles like scikit-learn's HistGradientBoosting, "
        "CatBoost's GreedyLogSum, equal widths, one-dimensional k-means, or one bin per "
        "distinct value (exact splits for small data; ignores ``max_bins``).",
    ),
    "point_masses": (
        "bool",
        "Give a value repeated in at least one bin's share of the rows (the zeros of a "
        "zero-inflated feature) a bin of its own, and spread the other bins over the "
        "remaining values only.",
    ),
    "max_categorical_bins": (
        "int",
        "Maximum number of bins per categorical feature; rare categories are merged.",
    ),
    "categorical_features": (
        "'auto', list of str/int, boolean mask or None",
        "Columns to treat as categorical. ``'auto'``: string, pandas ``category`` and "
        "polars ``Categorical``/``Enum`` columns. Integer columns listed here are used "
        "as category codes (negative = missing).",
    ),
    "normalize": ("bool", "Relative frequencies (``True``) or raw counts."),
    "prior_weight": (
        "float",
        "Weight of the prior (the target mean) in each category's smoothed average.",
    ),
    "monotone_constraints": (
        "sequence of {-1, 0, 1} or dict, default=None",
        "Force the prediction to be non-decreasing (1) or non-increasing (-1) in a "
        "feature, everything else fixed: one value per input feature, or a mapping "
        "from feature names or indices to constraints (others unconstrained). "
        "Numerical features only; single-output models only (regression, binary "
        "boosting, one-parameter distributions).",
    ),
    "store_leaf_targets": (
        "bool",
        "Keep the training targets of every leaf to predict conditional quantiles "
        "and intervals (quantile regression forest, Meinshausen 2006): "
        "``predict_quantiles`` / ``predict_interval``. The model grows by one value "
        "per in-bag sample and tree.",
    ),
    "interaction_constraints": (
        "sequence of sequences, default=None",
        "Groups of features (names or indices) allowed to interact: every "
        "root-to-leaf path only splits on features of one group. A feature in no "
        "group is only combined with itself, so ``[[0, 1]]`` on three features gives "
        "trees on (x0, x1) and trees on x2 alone, an additive model across groups.",
    ),
    "text_features": (
        "list of str/int, boolean mask or None",
        "Columns holding free text, tokenised by the core (a token is a run of "
        "letters, digits or ``_``, lower-cased). The most frequent tokens become 0/1 "
        "features named ``column:token``, after the input columns; the vocabulary is "
        "saved with the model, unseen tokens are ignored and missing texts contain no "
        "token. See ``text_processing``.",
    ),
    "text_processing": (
        "dict",
        "Tokenisation options for ``text_features``: ``max_tokens`` (vocabulary size "
        "per column, default 1000), ``min_count`` (minimum number of training rows "
        "containing a term, default 2) and ``ngrams`` (longest word n-gram kept as a "
        "term, 1 to 8, default 1: ``2`` adds pairs of consecutive tokens such as "
        '``"not good"``).',
    ),
    "geo_features": (
        "list or dict",
        "Point inputs matched against the layers of ``geo_processing``: point-geometry "
        "columns (shapely points, WKB, WKT or GeoJSON; they become the features "
        "``column:lat`` and ``column:lng``) or ``(lat, lng)`` pairs of numerical "
        "columns, given by name or index; a dict names the points. Each point gets one "
        "derived feature per layer and calcer, ``point:layer`` (``point:layer=region`` for "
        "``mode='all'``; ``point:layer:calcer`` for the calcers after the first); a "
        "pair is named ``lat_lng``. See :ref:`geographic-features`.",
    ),
    "geo_processing": (
        "dict",
        "Layers of reference geometries for ``geo_features``: ``{'crs': 'wgs84' | "
        "'planar', 'layers': [{'name', 'calcer', 'geometries', 'ids', 'mode', "
        "'max_distance'}, ...]}``. ``calcer='region'`` gives the region (``ids``, else "
        "the geometry position) of the polygon containing the point (``mode='first'``: "
        "one categorical feature, the first polygon in layer order; ``mode='all'``: one "
        "0/1 feature per region); ``calcer='nearest'`` gives, as a categorical feature, "
        "the region of the nearest geometry of any type (the first one on ties), "
        "missing beyond ``max_distance`` (default: no limit); ``calcer='distance'`` "
        "gives the distance to the nearest geometry. ``calcer`` may be a list of "
        "distinct calcers sharing the layer's geometries (stored once), e.g. "
        "``['nearest', 'distance']``. Distances are metres on the "
        "sphere for ``'wgs84'`` (coordinate units for ``'planar'``), zero inside "
        "polygons. Geometries may "
        "be shapely objects, WKB, WKT / GeoJSON strings, GeoJSON mappings, a "
        "GeoDataFrame or a FeatureCollection (then ``ids`` may name a column / "
        "property). They are stored in the saved model.",
    ),
    # density
    "tail_weight": (
        "float",
        "Density models: weight of a broad Gaussian mixed into the estimate so that "
        "points outside the training bounding box keep a positive density. 0 disables it.",
    ),
    # isolation
    "method": (
        "{'standard', 'extended', 'sciforest', 'generalized'}",
        "Isolation method: axis-parallel cuts, random hyperplanes (Extended "
        "Isolation Forest), SD-gain hyperplanes with range checks (SCiForest), or random "
        "hyperplanes cut within the projected range of the node's rows (Generalized "
        "Isolation Forest, no empty branch). "
        "The oblique methods need numerical features.",
    ),
    "extension_level": (
        "int or None",
        "Oblique methods only: number of features in each hyperplane minus one. "
        "0 = axis-parallel cuts; ``None`` = all features (extended, generalized) or 1, "
        "i.e. two features (sciforest).",
    ),
    "n_hyperplanes": (
        "int or None",
        "SCiForest only: candidate hyperplanes per node (``None`` = 10).",
    ),
    # boosting
    "cat_encoding": (
        "{'auto', 'native', 'target'}",
        "Categorical features: ``'native'`` set splits, ``'target'`` ordered target "
        "statistics (CatBoost), ``'auto'`` target statistics above 16 categories.",
    ),
    "cat_prior_weight": ("float", "Prior weight smoothing the target statistics."),
    "cat_priors": (
        "sequence of float or None",
        "Priors of the target statistics as fractions of the target's range: one "
        "statistic per prior, ``(sum + cat_prior_weight * prior) / (count + "
        "cat_prior_weight)``. CatBoost uses ``(0, 0.5, 1)``: statistics with different "
        "priors differ by an amount that tells a tree how many rows they rest on. "
        "``None``: one statistic whose prior is the target mean.",
    ),
    "cat_counter": (
        "bool",
        "Add the frequency of each category (and of each combination), "
        "``count / largest count`` over the training rows (CatBoost's ``Counter``).",
    ),
    "cat_combinations": (
        "{1, 2, 3, 4} or 'auto'",
        "Categorical features combined into one categorical feature (the combinations "
        "seen in training), encoded by target statistics (CatBoost's feature "
        "combinations, all formed before training). An integer ``m``: every subset of "
        "2 to ``m`` categorical features (``1``: none; ``2`` adds ``p (p - 1) / 2`` "
        "statistics for ``p`` categorical features). ``'auto'`` (the default of "
        "``BoostClassifier`` and ``BoostRegressor``): the features encoded by target "
        "statistics only (above 16 categories with ``cat_encoding='auto'``), in "
        "subsets of 2 up to the largest size (at most 4) that adds at most 256 "
        "combinations; trees split on native features directly and find their "
        "interactions. Ignored with ``cat_encoding='native'``. See "
        ":doc:`/algorithms/defaults`.",
    ),
    "random_strength": (
        "float",
        "Noise on the scores of oblivious split candidates (CatBoost's "
        "``random_strength``), in units of the gain of a pure-noise split and fading "
        "as the model grows. 0 = exact best splits.",
    ),
    "loss": ("str", "Training loss."),
    "early_stopping_rounds": (
        "int or None",
        "Stop when the validation metrics have not improved for this many iterations "
        "(which metrics: ``early_stopping_rule``; needs ``eval_set`` in ``fit``, "
        "``validation_fraction`` or ``n_estimators='auto'``, whose patience is 100 "
        "when this is ``None``). The model keeps the trees up to the first eval "
        "metric's best iteration.",
    ),
    "early_stopping_rule": (
        "{'first', 'any', 'all'}",
        "With several eval metrics, which ones stop training: ``'first'`` the first "
        "metric (the others are only recorded), ``'any'`` as soon as one metric has "
        "not improved for ``early_stopping_rounds`` iterations, ``'all'`` once none "
        "has. The best iteration is always the first metric's.",
    ),
    "early_stopping": (
        "callable or None",
        "A rule of your own, called after each iteration with a "
        ":class:`~bamboo_forest.StopInfo` (losses, eval metrics, best iteration "
        "so far, history); it returns ``None`` to go on, or the iteration whose "
        "trees to keep (at most the current one) to stop. It runs with "
        "``early_stopping_rounds`` (whichever stops first) or alone, with or "
        "without validation data. Its exceptions end ``fit``. Distributed fits "
        "send it to the workers (it must be picklable) and call it on the "
        "first worker only, in that worker's process: what it records stays "
        "there. ``save`` does not store it (a loaded model has "
        "``early_stopping=None``); pickling keeps it.",
    ),
    "validation_fraction": (
        "float or None",
        "If set and no ``eval_set`` is given, hold out this fraction of the training "
        "rows for early stopping.",
    ),
    "eval_metric": (
        "str, list of str or None",
        "Validation metrics, recorded after each iteration; the first one chooses "
        "the best iteration (see ``early_stopping_rule``). ``'rmse'``, ``'mae'``, "
        "``'r2'``, ``'pinball:0.9'``, ``'huber:1.0'``, ``'poisson_deviance'``, "
        "``'gamma_deviance'``, ``'tweedie_deviance:1.5'``, ``'log_loss'``, "
        "``'multi_log_loss'``, ``'accuracy'`` or ``'auc'`` (``'pinball'``, "
        "``'huber'`` and ``'tweedie_deviance'`` without a parameter take the "
        "loss's). ``None`` = the loss's natural metric.",
    ),
    "tolerance": (
        "float or list of float",
        "Minimum improvement counted by early stopping: one for every metric, or "
        "one per ``eval_metric``.",
    ),
    "alpha": (
        "float",
        "Quantile level (``loss='quantile'``) or Huber threshold (``loss='huber'``).",
    ),
    "tweedie_power": ("float", "Power of the Tweedie loss or distribution, in (1, 2)."),
    # probabilistic regression
    "distribution": (
        "str",
        "Conditional distribution: 'normal', 'lognormal', 'laplace', 'student_t', "
        "'logistic', 'poisson', 'negative_binomial', 'zero_inflated_poisson', "
        "'zero_inflated_negative_binomial' ('zinb'), 'tweedie', 'hurdle_gamma', "
        "'hurdle_lognormal', "
        "'exponential', 'gamma', 'weibull', 'loglogistic', 'inverse_gaussian', "
        "'lomax', 'gumbel' or 'beta'; for a 2-D ``y`` (several correlated outputs) "
        "'multivariate_normal' or 'multivariate_student_t'.",
    ),
    "df": ("float", "Degrees of freedom of the (multivariate) Student-t distribution."),
    "boosting_type": (
        "{'plain', 'ordered'}",
        "``'ordered'``: CatBoost's ordered boosting. The gradients that choose each "
        "tree's splits come from supporting models fitted on the rows before each row "
        "in a random permutation, so they are not biased by the row itself (prediction "
        "shift); leaf values still use every row. Costs about ``4 n_permutations`` "
        "extra scores per row; mostly useful on small data.",
    ),
    "n_permutations": (
        "int",
        "Ordered boosting: number of random permutations, used in turn by the iterations.",
    ),
    "leaf_refit": (
        "bool",
        "``'absolute_error'`` and ``'quantile'`` losses: set each leaf to the quantile of "
        "its rows' residuals instead of the Newton step, whose size is bounded by the "
        "learning rate whatever the scale of ``y`` (ignored with monotone constraints).",
    ),
    # learning to rank
    "rank_metric": (
        "{'ndcg', 'map', 'classic'} or None",
        "Metric whose change weights the pairs: ``'ndcg'`` or ``'map'`` (relevant: "
        "label > 0) for ``loss='lambdarank'`` (default ``'ndcg'``) and "
        "``loss='yetirank'`` (YetiLoss); ``'classic'`` (default of ``'yetirank'``) "
        "weights neighbours by their label difference times ``rank_decay`` to the "
        "power of their position.",
    ),
    "rank_top_k": (
        "int or None",
        "``'lambdarank'`` and ``'pairwise'``: only pairs with a row among the first "
        "``rank_top_k`` of the current ranking (the NDCG of ``'lambdarank'`` is cut "
        "there too); ``'yetirank'`` with ``rank_metric``: NDCG cut-off. ``None`` = all.",
    ),
    "rank_pairs_per_sample": (
        "int or None",
        "``'lambdarank'`` and ``'pairwise'``: instead of every pair, draw this many "
        "partners with a different label for each row (exclusive with ``rank_top_k``).",
    ),
    "rank_sigma": (
        "float",
        "Scale of the score difference in the pair sigmoid ``1 / (1 + exp(-sigma "
        "(s_i - s_j)))``; softmax temperature of ``'query_softmax'``.",
    ),
    "rank_exp_gain": (
        "bool",
        "NDCG gains ``2^label - 1`` (labels <= 31); ``False`` uses the label itself.",
    ),
    "rank_normalize": (
        "bool",
        "``'lambdarank'``: scale each group's gradients by ``log2(1 + L) / L``, ``L`` "
        "the sum of its pair gradients, so that groups with many pairs do not dominate.",
    ),
    "rank_score_normalize": (
        "bool",
        "``'lambdarank'``: divide each pair's weight by ``0.01 + |s_i - s_j|``.",
    ),
    "rank_permutations": (
        "int",
        "``'yetirank'``: randomly perturbed rankings per group and iteration.",
    ),
    "rank_decay": (
        "float",
        "``'yetirank'`` (``rank_metric='classic'``): weight decay per position down "
        "the ranking, in (0, 1].",
    ),
    "rank_neighbors": (
        "int",
        "``'yetirank'`` with ``rank_metric='ndcg'`` or ``'map'``: pairs of rows at most "
        "this many positions apart in the perturbed ranking.",
    ),
    "natural_gradient": (
        "bool",
        "Use natural gradients (NGBoost); ``False`` = ordinary gradients.",
    ),
    # isolation forest
    "contamination": (
        "'auto' or float",
        "Expected proportion of outliers; sets the ``decision_function`` threshold. "
        "``'auto'`` uses the original paper's offset of -0.5.",
    ),
    # embedding
    "sparse_output": (
        "bool",
        "Return a ``scipy.sparse.csr_matrix`` from ``transform`` (requires scipy); "
        "otherwise a dense float32 array.",
    ),
    # density
    "min_leaf_size": ("int", "Minimum number of points in a leaf."),
    "leaf_model": (
        "{'constant', 'linear'}",
        "Density inside a leaf: uniform on its box (DET), or a product of one linear "
        "density per dimension with shrunk slopes (distribution element trees, Meyer "
        "2018), which follows gradients inside large leaves.",
    ),
    "rotation": (
        "bool",
        "Grow every tree on the standardized features turned by a random rotation of "
        "its own (random rotation ensembles, Blaser & Fryzlewicz 2016): the cells are "
        "boxes in rotated coordinates, oblique in the original ones, and their volumes "
        "stay exact. Helps correlated features.",
    ),
    "max_leaf_size": ("int", "Nodes with at most this many points are not split."),
    "sample_fraction": ("float", "Fraction of rows drawn without replacement for each tree."),
    "prune_alpha": (
        "float",
        "Cost-complexity pruning strength relative to the root risk (0 = no pruning).",
    ),
    "cv_folds": (
        "int",
        "When >= 2, choose ``prune_alpha`` by this many folds of cross-validated "
        "log-likelihood, then refit on all rows (0 = use ``prune_alpha`` as given).",
    ),
    # runtime
    "n_jobs": ("int", "Number of threads; ``-1`` uses all cores."),
    "random_state": (
        "int, numpy Generator or None",
        "Seed for every random choice. Results are identical for the same seed, data "
        "and parameters, regardless of ``n_jobs``. ``None`` draws a fresh seed.",
    ),
}


def document(
    summary: str, *, overrides: dict[str, tuple[str, str]] | None = None, extra: str = ""
) -> Callable[[T], T]:
    """Class decorator writing a numpydoc docstring from :data:`PARAMS`."""

    def wrap(cls: T) -> T:
        sig = inspect.signature(cls.__init__)
        lines = [summary.strip(), "", "Parameters", "----------"]
        table = {**PARAMS, **(overrides or {})}
        for p in sig.parameters.values():
            if p.name == "self":
                continue
            if p.name not in table:
                raise RuntimeError(f"{cls.__name__}: parameter {p.name!r} is undocumented")
            typ, text = table[p.name]
            lines.append(f"{p.name} : {typ}, default={p.default!r}")
            lines.append(f"    {text}")
        if extra:
            lines += ["", inspect.cleandoc(extra)]
        cls.__doc__ = "\n".join(lines)
        return cls

    return wrap
