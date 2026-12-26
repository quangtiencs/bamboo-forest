"""Shared estimator machinery: parameters, data handling, persistence."""

from __future__ import annotations

import inspect
import json
import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from bamboo_forest import _core
from bamboo_forest._data import (
    CoreColumn,
    FeatureInfo,
    Schema,
    check_input,
    column_as_array,
    infer_schema,
    input_kind,
    n_rows,
    raw_columns,
    take_rows,
    to_core_columns,
)
from bamboo_forest._geo import GeoPoint, geo_section, parse_layers, parse_points, stored_processing
from bamboo_forest._history import _StopAdapter

_REGISTRY: dict[str, type[BambooForestEstimator]] = {}

# Estimators removed from the API whose saved files still load: old name ->
# (current class name, parameters that reproduce the old estimator).
_RENAMED: dict[str, tuple[str, dict[str, Any]]] = {
    # A density tree was a one-tree forest on all rows (same core model).
    "DensityTree": (
        "DensityForest",
        {"n_estimators": 1, "max_features": None, "sample_fraction": 1.0},
    ),
}


class NotFittedError(ValueError, AttributeError):
    """Raised when a method needs a fitted estimator."""


def _seed(random_state: Any) -> int:
    """Turn ``random_state`` into a 63-bit seed (``None`` = fresh entropy)."""
    if random_state is None:
        return int(np.random.default_rng().integers(0, 2**63 - 1))
    if isinstance(random_state, (int, np.integer)):
        return int(random_state) % (2**63)
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**63 - 1))
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    raise TypeError(f"invalid random_state: {random_state!r}")


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


_SKLEARN_NOT_FITTED: list[type[Exception]] = []


def _not_fitted(message: str) -> Exception:
    """Build a :class:`NotFittedError`, also scikit-learn's when that is loaded."""
    sk = sys.modules.get("sklearn.exceptions")
    if sk is None:
        return NotFittedError(message)
    if not _SKLEARN_NOT_FITTED:
        _SKLEARN_NOT_FITTED.append(type("NotFittedError", (NotFittedError, sk.NotFittedError), {}))
    return _SKLEARN_NOT_FITTED[0](message)


def _check_target(y: Any, n: int, owner: str) -> np.ndarray:
    """Validate a supervised target the way scikit-learn does."""
    if y is None:
        raise ValueError(f"{owner} requires y to be passed, but the target y is None.")
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        warnings.warn(
            "A column-vector y was passed when a 1d array was expected. Please change "
            "the shape of y to (n_samples,), for example using ravel().",
            _data_conversion_warning(),
            stacklevel=4,
        )
        y = y.ravel()
    if y.shape[0] != n:
        raise ValueError(
            f"Found input variables with inconsistent numbers of samples: [{n}, {y.shape[0]}]"
        )
    return y


def _data_conversion_warning() -> type[Warning]:
    sk = sys.modules.get("sklearn.exceptions")
    return sk.DataConversionWarning if sk is not None else UserWarning


def check_classification_target(y: np.ndarray) -> None:
    """Reject continuous targets given to a classifier."""
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D for classification, got shape {y.shape}")
    if y.dtype.kind == "f" and not np.all(np.isfinite(y) & (y == np.round(y))):
        raise ValueError(
            "Unknown label type: continuous. Maybe you are trying to fit a classifier, "
            "which expects discrete classes on a regression target with continuous values."
        )


def check_sample_weight(sample_weight: Any, n: int) -> np.ndarray | None:
    """Validate sample weights: ``None``, a scalar, or ``n`` non-negative numbers."""
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.ndim == 0:
        w = np.full(n, float(w))
    if w.shape != (n,):
        raise ValueError(f"sample_weight.shape == {w.shape}, expected {(n,)}!")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Negative or non-finite values in data passed to sample_weight")
    if not np.any(w > 0):
        raise ValueError("Sample weights must contain at least one non-zero number.")
    return w


class BambooForestEstimator:
    """Base class of all Bamboo Forest estimators.

    Follows scikit-learn conventions without depending on it: hyper-parameters are
    stored verbatim by ``__init__``, ``get_params`` / ``set_params`` work with
    ``sklearn.base.clone``, learned attributes end with ``_``.
    """

    #: Core model kind (see ``bamboo_forest._core.param_names``).
    _kind: ClassVar[str]
    #: Python parameter name -> core parameter name, when they differ.
    _rename: ClassVar[dict[str, str]] = {}
    #: Python-only parameters (handled here, not forwarded to the core).
    _python_only: ClassVar[frozenset[str]] = frozenset(
        {
            "categorical_features",
            "text_features",
            "text_processing",
            "geo_features",
            "geo_processing",
            "random_state",
        }
    )

    #: scikit-learn estimator type ("classifier", "regressor", "outlier_detector",
    #: "transformer", "density_estimator"); drives ``__sklearn_tags__``.
    _estimator_type: ClassVar[str | None] = None
    #: Whether ``fit`` needs ``y``.
    _requires_y: ClassVar[bool] = False
    #: Whether the core model takes a ``seed`` (deterministic models do not).
    _seeded: ClassVar[bool] = True
    #: ``score`` is not R² / accuracy (scikit-learn's ``poor_score`` tag).
    _poor_score: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _REGISTRY[cls.__name__] = cls

    def __sklearn_tags__(self) -> Any:
        """Describe the estimator to scikit-learn (only called by scikit-learn)."""
        from sklearn.utils import (  # imported lazily: scikit-learn is optional
            ClassifierTags,
            InputTags,
            RegressorTags,
            Tags,
            TargetTags,
            TransformerTags,
        )

        kind = self._estimator_type
        return Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=self._requires_y),
            classifier_tags=ClassifierTags() if kind == "classifier" else None,
            regressor_tags=RegressorTags(poor_score=self._poor_score)
            if kind == "regressor"
            else None,
            # Transformers output their own dtype (e.g. float32 one-hot embeddings).
            transformer_tags=TransformerTags(preserves_dtype=[]) if kind == "transformer" else None,
            input_tags=InputTags(allow_nan=True, categorical=True, string=True, dict=True),
        )

    # -- parameters -----------------------------------------------------------------

    @classmethod
    def _get_param_names(cls) -> list[str]:
        sig = inspect.signature(cls.__init__)
        return sorted(p.name for p in sig.parameters.values() if p.name != "self")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Hyper-parameters of the estimator.

        Parameters
        ----------
        deep : bool, default=True
            Ignored (no nested estimators); kept for scikit-learn compatibility.

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> BambooForestEstimator:
        """Set hyper-parameters.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self
        """
        valid = set(self._get_param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"invalid parameter {key!r} for {type(self).__name__}")
            setattr(self, key, value)
        return self

    def __repr__(self) -> str:
        defaults = {
            p.name: p.default
            for p in inspect.signature(type(self).__init__).parameters.values()
            if p.name != "self"
        }
        changed = [
            f"{k}={v!r}"
            for k, v in self.get_params(deep=False).items()
            if not (isinstance(v, type(defaults.get(k))) and v == defaults.get(k))
        ]
        return f"{type(self).__name__}({', '.join(changed)})"

    def _core_params(self) -> dict[str, Any]:
        """Parameters forwarded to the core, with core names."""
        out: dict[str, Any] = {}
        for k, v in self.get_params(deep=False).items():
            if k in self._python_only:
                continue
            if k == "monotone_constraints":
                v = self._monotone_param(v)
            elif k == "interaction_constraints":
                v = self._interaction_param(v)
            elif k == "cat_priors":
                v = None if v is None else ",".join(repr(float(p)) for p in v)
            elif k == "eval_metric" and v is not None and not isinstance(v, str):
                v = ",".join(str(m) for m in v)
            elif (
                k == "tolerance"
                and isinstance(v, (Sequence, np.ndarray))
                and not isinstance(v, str)
            ):
                v = ",".join(repr(float(t)) for t in v)
            elif k == "max_bins" and isinstance(v, Mapping):
                v, out["feature_max_bins"] = self._max_bins_param(v)
            out[self._rename.get(k, k)] = _jsonable(v)
        if self._seeded:
            out["seed"] = _seed(getattr(self, "random_state", 0))
        return out

    def _stop_adapter(self) -> _StopAdapter | None:
        """Wrap ``early_stopping`` for the core (``None`` without one)."""
        function = getattr(self, "early_stopping", None)
        return None if function is None else _StopAdapter(function)

    def _interaction_param(self, value: Any) -> str | None:
        """Map groups of input features to `;`-separated groups of core features.

        Input features in no group form a group of their own (the components of a
        vector column may interact with each other).
        """
        if value is None:
            return None
        schema = self._schema
        sources = schema.sources
        derived = {f.name for f in schema.features if f.derived}
        if isinstance(value, (str, bytes)) or not all(
            isinstance(g, (list, tuple, set, frozenset, np.ndarray)) for g in value
        ):
            raise TypeError("interaction_constraints must be a sequence of feature groups")
        groups: list[set[str]] = []
        for group in value:
            names: set[str] = set()
            for key in group:
                if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                    if not 0 <= int(key) < len(sources):
                        raise ValueError(f"interaction_constraints: no feature at index {key}")
                    names.add(sources[int(key)])
                elif str(key) in sources or str(key) in derived:
                    names.add(str(key))
                else:
                    raise ValueError(f"interaction_constraints: unknown feature {key!r}")
            groups.append(names)
        listed = set().union(*groups) if groups else set()
        groups += [{s} for s in sources if s not in listed]
        # Derived features (geographic) are named by feature name; unlisted ones
        # form groups of their own in the core.
        core = [
            [i for i, f in enumerate(schema.features) if (f.name if f.derived else f.source) in g]
            for g in groups
            if g
        ]
        return ";".join(",".join(map(str, g)) for g in core)

    def _max_bins_param(self, value: Mapping[Any, int]) -> tuple[int, str]:
        """Per-feature ``max_bins`` -> (default, one value per core feature, 0 = default)."""
        default = inspect.signature(type(self).__init__).parameters["max_bins"].default
        schema = self._schema
        sources = schema.sources
        derived = {f.name for f in schema.features if f.derived}
        by_source: dict[str, int] = {}
        for key, bins in value.items():
            if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                if not 0 <= int(key) < len(sources):
                    raise ValueError(f"max_bins: no feature at index {key}")
                name = sources[int(key)]
            elif str(key) in sources or str(key) in derived:
                name = str(key)
            else:
                raise ValueError(f"max_bins: unknown feature {key!r}")
            if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
                raise ValueError(f"max_bins for {key!r} must be an integer >= 2, got {bins!r}")
            by_source[name] = int(bins)
        per_feature = [by_source.get(f.name if f.derived else f.source, 0) for f in schema.features]
        return int(default), ",".join(map(str, per_feature))

    def _monotone_param(self, value: Any) -> str | None:
        """Monotone constraints per input feature -> one value per core feature."""
        if value is None:
            return None
        schema = self._schema
        sources = schema.sources
        derived = {f.name for f in schema.features if f.derived}
        if isinstance(value, Mapping):
            by_source: dict[str, int] = {}
            for key, c in value.items():
                if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                    if not 0 <= int(key) < len(sources):
                        raise ValueError(f"monotone_constraints: no feature at index {key}")
                    by_source[sources[int(key)]] = c
                elif str(key) in sources or str(key) in derived:
                    by_source[str(key)] = c
                else:
                    raise ValueError(f"monotone_constraints: unknown feature {key!r}")
        else:
            values = list(value)
            if len(values) != len(sources):
                raise ValueError(
                    f"monotone_constraints has {len(values)} values, "
                    f"expected one per feature ({len(sources)})"
                )
            by_source = dict(zip(sources, values, strict=True))
        out = []
        for f in schema.features:
            c = by_source.get(f.name if f.derived else f.source, 0)
            if c not in (-1, 0, 1):
                raise ValueError(f"monotone_constraints must be -1, 0 or 1, got {c!r}")
            if c != 0 and f.kind == "categorical":
                raise ValueError(f"monotone constraint on categorical feature {f.source!r}")
            out.append(str(int(c)))
        return ",".join(out)

    # -- data -----------------------------------------------------------------------

    def _prepare_fit(
        self, x: Any, y: Any, exclude: tuple[str, ...] = ()
    ) -> tuple[list[CoreColumn], Any]:
        """Learn the schema, resolve a label column name, return core columns + y.

        ``exclude`` names other columns of ``x`` that are not features (e.g. the
        query group of a ranker).
        """
        check_input(x)
        if isinstance(y, str):
            exclude = (*exclude, y)
            y = column_as_array(x, y)
        if self._requires_y:
            y = _check_target(y, n_rows(x), type(self).__name__)
        points = parse_points(
            getattr(self, "geo_features", None), [n for n, _ in raw_columns(x) if n not in exclude]
        )
        self._schema = infer_schema(
            x,
            categorical_features=getattr(self, "categorical_features", "auto"),
            text_features=getattr(self, "text_features", None),
            geo_columns=[p.column for p in points if p.column is not None],
            exclude=exclude,
        )
        sources = self._schema.sources
        self.n_features_in_ = len(sources)
        if input_kind(x) != "numpy":
            self.feature_names_in_ = np.array(sources, dtype=object)
        columns = to_core_columns(x, self._schema)
        spec = {
            k: v
            for k, v in (("text", self._text_section()), ("geo", self._geo_section(points)))
            if v
        }
        self._pipeline = None
        if spec:
            self._pipeline = _core.FeaturePipeline.fit(json.dumps(spec), columns)
            for name, kind, card in self._pipeline.output_specs():
                self._schema.features.append(
                    FeatureInfo(name, kind, name.split(":")[0], cardinality=card, derived=True)
                )
        return columns, y

    def _text_section(self) -> dict[str, Any] | None:
        """Build the ``text`` section of the core pipeline specification."""
        processing = getattr(self, "text_processing", None)
        if not self._schema.texts:
            if processing is not None:
                raise ValueError("text_processing needs text_features (the text columns)")
            return None
        if processing is not None and not isinstance(processing, Mapping):
            raise TypeError("text_processing must be a mapping")
        options = dict(processing or {})
        if "columns" in options:
            raise ValueError("text_processing: the columns are given by text_features")
        columns = [{"name": n, "column": i} for i, n in enumerate(self._schema.texts)]
        return {"columns": columns, **options}

    def _geo_section(self, points: list[GeoPoint]) -> dict[str, Any] | None:
        """Build the ``geo`` section of the core pipeline specification."""
        processing = getattr(self, "geo_processing", None)
        if not points:
            if processing is not None:
                raise ValueError("geo_processing needs geo_features (the point columns)")
            return None
        if processing is None:
            raise ValueError(
                "geo_features needs geo_processing (the layers to match points against)"
            )
        crs, layers = parse_layers(processing)
        features = self._schema.features

        def position(source: str, coord: str | None) -> int:
            for i, f in enumerate(features):
                if f.source == source and f.coord == coord and f.vector_index is None:
                    if f.kind != "numerical" or f.token is not None:
                        raise ValueError(f"geo_features: column {source!r} must be numerical")
                    return i
            raise ValueError(f"geo_features: column {source!r} is not a feature")

        located = []
        for p in points:
            if p.column is not None:
                located.append((p.name, position(p.column, "y"), position(p.column, "x")))
            elif p.lat is not None and p.lng is not None:
                located.append((p.name, position(p.lat, None), position(p.lng, None)))
        return geo_section(crs, located, layers)

    def _columns(self, x: Any) -> list[CoreColumn]:
        self._check_fitted()
        check_input(x)
        return to_core_columns(x, self._schema, type(self).__name__)

    def _check_fitted(self) -> None:
        if getattr(self, "_model", None) is None:
            raise _not_fitted(f"this {type(self).__name__} instance is not fitted yet")

    def _fit_core(
        self,
        columns: list[CoreColumn],
        y: np.ndarray | None,
        sample_weight: Any,
        extra: dict[str, Any] | None = None,
        eval_data: tuple[list[CoreColumn], np.ndarray, np.ndarray | None] | None = None,
        y_upper: np.ndarray | None = None,
        eval_y_upper: np.ndarray | None = None,
        group: np.ndarray | None = None,
        eval_group: np.ndarray | None = None,
    ) -> None:
        params = self._core_params()
        params.update(extra or {})
        w = None if sample_weight is None else np.ascontiguousarray(sample_weight, dtype=np.float64)
        if w is not None and w.shape != (len(columns[0][2]),):
            raise ValueError("sample_weight must be 1-D with one value per row")
        self._model = _core.CoreModel.fit(
            self._kind,
            columns,
            json.dumps(params),
            y=None if y is None else np.ascontiguousarray(y, dtype=np.float64).ravel(),
            sample_weight=w,
            eval_columns=None if eval_data is None else eval_data[0],
            eval_y=None
            if eval_data is None
            else np.ascontiguousarray(eval_data[1], dtype=np.float64).ravel(),
            eval_sample_weight=None if eval_data is None else eval_data[2],
            y_upper=y_upper,
            eval_y_upper=eval_y_upper,
            pipeline=getattr(self, "_pipeline", None),
            group=group,
            eval_group=eval_group,
            early_stopping=self._stop_adapter(),
        )
        self._summary = json.loads(self._model.summary_json())
        if self._summary["feature_names"] != self._schema.feature_names:
            raise RuntimeError(
                "internal error: core features "
                f"{self._summary['feature_names']} != {self._schema.feature_names}"
            )

    def _predict_view(self, x: Any, view: str, y: np.ndarray | None = None) -> np.ndarray:
        columns = self._columns(x)
        n_jobs = int(getattr(self, "n_jobs", -1) or -1)
        return self._model.predict(columns, view, n_jobs, y)

    @staticmethod
    def _split_validation(
        x: Any, y: np.ndarray, fraction: float, seed: int
    ) -> tuple[Any, np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]:
        n = n_rows(x)
        if not 0.0 < fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")
        perm = np.random.default_rng(seed).permutation(n)
        n_val = max(1, round(n * fraction))
        val, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
        return take_rows(x, tr), y[tr], take_rows(x, val), y[val], tr, val

    # -- persistence ----------------------------------------------------------------

    def _extra_state(self) -> dict[str, Any]:
        """Fitted Python-side attributes to persist (override in subclasses)."""
        return {}

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        """Inverse of :meth:`_extra_state`."""

    def _persisted_params(self) -> dict[str, Any]:
        """Hyper-parameters as JSON values, as stored in the native format."""
        # A function is not data: a loaded model has early_stopping=None
        # (pickling keeps it, with the parameters).
        return {
            k: None
            if k == "early_stopping"
            else _jsonable(stored_processing(v) if k == "geo_processing" else v)
            for k, v in self.get_params(deep=False).items()
        }

    def _metadata(self) -> str:
        return json.dumps(
            {
                "format": "bamboo_forest_python/1",
                "estimator": type(self).__name__,
                "params": self._persisted_params(),
                "schema": self._schema.to_dict(),
                "extra": self._extra_state(),
            }
        )

    def to_bytes(self) -> bytes:
        """Serialise the fitted estimator (native Bamboo Forest binary format).

        Returns
        -------
        bytes
            The model, loadable with :func:`bamboo_forest.load` or ``from_bytes``.
        """
        self._check_fitted()
        return self._model.to_bytes(self._metadata())

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save the fitted estimator to ``path``.

        Parameters
        ----------
        path : str or path-like
            Destination file.
        """
        with open(path, "wb") as fh:
            fh.write(self.to_bytes())

    def to_onnx(self) -> bytes:
        """Export the fitted model as ONNX (``ai.onnx.ml.TreeEnsemble``, opset 5).

        The graph input ``X`` is a ``double`` matrix with one column per entry of the
        model's features (missing values as NaN, categorical features as integer
        codes); the output ``prediction`` holds probabilities (classifiers) or
        predictions, computed exactly as :meth:`predict` does. Boosters also output
        ``raw`` scores.

        Returns
        -------
        bytes
            The serialised ``onnx.ModelProto``.

        Raises
        ------
        NotImplementedError
            For models ONNX cannot represent exactly: extended, generalized and
            SCiForest isolation forests, density models, embeddings, probabilistic
            regression, causal and survival forests, encoders, boosters with
            categorical combinations, models with geographic or text features,
            and models whose features need Python-side encoding (string
            categories). Boosters with categorical target statistics are
            supported (lookup tables).
        """
        self._check_fitted()
        for f in self._schema.features:
            if f.categories is not None or f.token is not None:
                raise NotImplementedError(
                    f"feature {f.name!r} is encoded in Python (string categories or text); "
                    "ONNX export needs numerical or integer-coded categorical features"
                )
        return self._model.to_onnx()

    def save_onnx(self, path: str | os.PathLike[str]) -> None:
        """Write :meth:`to_onnx` to ``path``.

        Parameters
        ----------
        path : str or path-like
            Destination file (conventionally ``*.onnx``).
        """
        data = self.to_onnx()
        with open(path, "wb") as fh:
            fh.write(data)

    @staticmethod
    def from_bytes(data: bytes) -> BambooForestEstimator:
        """Rebuild an estimator from :meth:`to_bytes` output.

        Parameters
        ----------
        data : bytes
            Serialised model.

        Returns
        -------
        BambooForestEstimator
            The fitted estimator.
        """
        model, meta_text = _core.CoreModel.from_bytes(bytes(data))
        meta = json.loads(meta_text)
        name, params = meta["estimator"], meta["params"]
        if name in _RENAMED:
            name, implied = _RENAMED[name]
            params = {**implied, **params}
        cls = _REGISTRY[name]
        est = cls.__new__(cls)
        for k, v in params.items():
            setattr(est, k, v)
        est._model = model
        est._summary = json.loads(model.summary_json())
        est._schema = Schema.from_dict(meta["schema"])
        est.n_features_in_ = len(est._schema.sources)
        if est._schema.input_kind != "numpy":
            est.feature_names_in_ = np.array(est._schema.sources, dtype=object)
        est._restore_extra_state(meta["extra"])
        return est

    def __getstate__(self) -> dict[str, Any]:
        state = {"params": self.get_params(deep=False)}
        if getattr(self, "_model", None) is not None:
            state["model"] = self.to_bytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "model" in state:
            other = BambooForestEstimator.from_bytes(state["model"])
            self.__dict__.update(other.__dict__)
        for k, v in state["params"].items():
            setattr(self, k, v)

    # -- common fitted attributes ---------------------------------------------------

    @property
    def feature_names_(self) -> np.ndarray:
        """Names of the model's features, in the core's order.

        One per entry of ``feature_importances_`` and per column of
        ``shap_values``: the input columns (``f0``, ``f1``, ... for arrays),
        a vector column's dimensions (``emb[0]``), then the derived features
        (``column:token`` for text, ``point:layer`` for geographic layers).
        ``feature_names_in_`` lists the input columns instead.
        """
        self._check_fitted()
        return np.array(self._schema.feature_names, dtype=object)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalised total split gain per core feature."""
        self._check_fitted()
        if "feature_importances" not in self._summary:
            raise AttributeError(f"{type(self).__name__} has no feature importances")
        return np.asarray(self._summary["feature_importances"], dtype=np.float64)

    @property
    def n_trees_(self) -> int:
        """Number of fitted trees."""
        self._check_fitted()
        return int(self._summary["n_trees"])


class ShapMixin:
    """Exact SHAP values (TreeSHAP) for tree ensembles with additive raw outputs."""

    def shap_values(self, X: Any, background: Any = None) -> np.ndarray:
        """Exact SHAP feature contributions (TreeSHAP).

        Each row's contributions plus the expected value add up exactly to the
        model's raw output: the prediction for random forests, the raw score
        (before the link function) for boosting, the raw distribution parameters
        for probabilistic regression.

        Without ``background`` the values are path-dependent: absent features are
        integrated out with the training covers of the trees (fast, no data
        needed). With ``background`` they are interventional: absent features
        take the values of each background row, and the results are averaged
        over the background rows (``shap``'s ``feature_perturbation=
        "interventional"``). Interventional values follow the model rather than
        the training-data correlations. They cost ``O(len(X) x len(background))``
        tree walks, so 100 to 1000 background rows are typical.

        Parameters
        ----------
        X : array-like or dataframe of shape (n_samples, n_features)
            Input samples.
        background : array-like or dataframe of shape (n_background, n_features), optional
            Reference rows for interventional SHAP values. The expected value
            is then the mean raw output over them.

        Returns
        -------
        ndarray of shape (n_samples, n_features + 1) or (n_samples, n_features + 1, n_outputs)
            One column per model feature, in the order of ``feature_importances_``
            (text features contribute one column per vocabulary token), then the
            expected value. The last axis is present when the raw output has
            several values (classes, distribution parameters).
        """
        est: Any = self
        if background is None:
            values = est._predict_view(X, "shap")
        else:
            n_jobs = int(getattr(self, "n_jobs", -1) or -1)
            values = est._model.shap_interventional(
                est._columns(X), est._columns(background), n_jobs
            )
        n_columns = len(est._schema.features) + 1
        k = values.shape[1] // n_columns
        values = values.reshape(values.shape[0], n_columns, k)
        return values[:, :, 0] if k == 1 else values

    def shap_interaction_values(self, X: Any) -> np.ndarray:
        """Exact SHAP interaction values (path-dependent TreeSHAP, Lundberg 2018).

        Entry ``[i, j]`` (``i != j``) is half the Shapley interaction index of
        features ``i`` and ``j`` (the matrix is symmetric), the diagonal holds
        main effects, and the last row / column the expected value (at
        ``[-1, -1]``). Row ``i`` sums to ``shap_values(X)[:, i]`` and the whole
        matrix to the raw output. Costs about ``2 x (features per tree)`` times
        ``shap_values``.

        Parameters
        ----------
        X : array-like or dataframe of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_features + 1, n_features + 1[, n_outputs])
            Interaction values; the last axis is present when the raw output has
            several values.
        """
        est: Any = self
        values = est._predict_view(X, "shap_interactions")
        m = len(est._schema.features) + 1
        k = values.shape[1] // (m * m)
        values = values.reshape(values.shape[0], m, m, k)
        return values[..., 0] if k == 1 else values


class QuantileMixin:
    """Conditional quantiles and prediction intervals (``quantile`` core view)."""

    def predict_quantiles(self, X: Any, q: Any) -> np.ndarray:
        """Conditional quantiles of the target.

        Probabilistic regression inverts the predicted distribution (for count
        distributions: the smallest integer ``k`` with ``P(Y <= k) >= q``);
        quantile regression forests take weighted quantiles of the training
        targets sharing a leaf with the sample.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        q : float or array-like of float in [0, 1]
            Quantile level(s).

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, len(q))
            One column per level (a 1-D array for a scalar ``q``).
        """
        est: Any = self
        levels = np.asarray(q, dtype=np.float64)
        if np.any((levels < 0) | (levels > 1)) or np.any(np.isnan(levels)):
            raise ValueError("quantile levels must be in [0, 1]")
        n = len(est._columns(X)[0][2])
        cols = [
            est._predict_view(X, "quantile", np.full(n, level))[:, 0] for level in levels.ravel()
        ]
        return cols[0] if levels.ndim == 0 else np.column_stack(cols)

    def predict_interval(self, X: Any, coverage: float = 0.9) -> np.ndarray:
        """Central prediction interval.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        coverage : float, default=0.9
            Probability mass inside the interval, in (0, 1).

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Lower and upper bounds (quantiles ``(1 - coverage) / 2`` and
            ``(1 + coverage) / 2``).
        """
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be in (0, 1)")
        return self.predict_quantiles(X, [(1 - coverage) / 2, (1 + coverage) / 2])


class LeavesMixin:
    """Leaf indices of tree ensembles (``apply``)."""

    def apply(self, X: Any) -> np.ndarray:
        """Leaf index of every sample in every tree.

        Leaf indices identify the region of the input space a sample falls in;
        one-hot encoded, they form a supervised embedding (e.g. as features of a
        linear model).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_trees)
            Leaf index (within its tree) of each sample in each fitted tree.
        """
        est: Any = self
        return est._predict_view(X, "leaves").astype(np.int64)

    def leaf_embedding(self, X: Any, sparse_output: bool = False) -> Any:
        """One-hot encoding of the leaves reached in every tree.

        A supervised embedding: each tree contributes one block of columns, one
        per leaf, with a single one per row. Feeding it to a linear model is the
        classic "trees + logistic regression" stack (He et al. 2014).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.
        sparse_output : bool, default=False
            Return a ``scipy.sparse.csr_matrix`` (requires scipy) instead of a
            dense float32 array.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix of shape (n_samples, n_leaves)
            ``n_leaves`` is the total number of leaves of the ensemble.
        """
        est: Any = self
        idx = est._predict_view(X, "leaf_columns").astype(np.int64)
        n, t = idx.shape
        width = int(est._summary["n_leaves"])
        if sparse_output:
            from scipy import sparse  # optional dependency

            data = np.ones(n * t, dtype=np.float64)
            indptr = np.arange(0, n * t + 1, t)
            return sparse.csr_matrix((data, idx.ravel(), indptr), shape=(n, width))
        out = np.zeros((n, width), dtype=np.float32)
        out[np.arange(n)[:, None], idx] = 1.0
        return out

    def proximity(self, X: Any, Y: Any = None, *, oob: bool = False) -> np.ndarray:
        """Proximities: the fraction of trees in which two samples share a leaf.

        Breiman's random forest proximities (2001), for any tree ensemble. They
        measure similarity as seen by the model: use them for clustering or
        multidimensional scaling, to find outliers (low average proximity to
        their class) or to impute missing values from similar rows.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Input samples.
        Y : array-like or DataFrame of shape (n_samples_Y, n_features), optional
            Second set of samples; ``X`` itself when omitted.
        oob : bool, default=False
            Random forests with ``bootstrap=True`` (or ``max_samples < 1``) only:
            ``X`` must be the training data, rows in the training order, and each
            pair counts only the trees where its training rows were out of bag
            (both rows for ``proximity(X, oob=True)``, the row of ``X`` when ``Y``
            is given). In-bag proximities overstate how close training rows are,
            because every tree grew its leaves around its own rows. A pair never
            out of bag together gets NaN.

        Returns
        -------
        ndarray of shape (n_samples, n_samples_Y)
            Values in ``[0, 1]``; the diagonal of ``proximity(X)`` is 1.
        """
        est: Any = self
        n_jobs = int(getattr(self, "n_jobs", -1) or -1)
        other = None if Y is None else est._columns(Y)
        return est._model.proximity(est._columns(X), other, n_jobs, oob)


def load(path: str | os.PathLike[str]) -> BambooForestEstimator:
    """Load an estimator saved with :meth:`BambooForestEstimator.save`.

    Parameters
    ----------
    path : str or path-like
        File written by ``save``.

    Returns
    -------
    BambooForestEstimator
        The fitted estimator, of the class it was saved from.
    """
    with open(path, "rb") as fh:
        return BambooForestEstimator.from_bytes(fh.read())
