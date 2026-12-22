"""Shared estimator machinery: parameters, data handling, persistence."""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, ClassVar

import numpy as np

from bamboo import _core
from bamboo._data import (
    CoreColumn,
    Schema,
    column_as_array,
    infer_schema,
    input_kind,
    n_rows,
    take_rows,
    to_core_columns,
)

_REGISTRY: dict[str, type[BambooEstimator]] = {}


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


class BambooEstimator:
    """Base class of all Bamboo estimators.

    Follows scikit-learn conventions without depending on it: hyper-parameters are
    stored verbatim by ``__init__``, ``get_params`` / ``set_params`` work with
    ``sklearn.base.clone``, learned attributes end with ``_``.
    """

    #: Core model kind (see ``bamboo._core.param_names``).
    _kind: ClassVar[str]
    #: Python parameter name -> core parameter name, when they differ.
    _rename: ClassVar[dict[str, str]] = {}
    #: Python-only parameters (handled here, not forwarded to the core).
    _python_only: ClassVar[frozenset[str]] = frozenset(
        {"categorical_features", "text_features", "random_state"}
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _REGISTRY[cls.__name__] = cls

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

    def set_params(self, **params: Any) -> BambooEstimator:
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
            for k, v in self.get_params().items()
            if not (isinstance(v, type(defaults.get(k))) and v == defaults.get(k))
        ]
        return f"{type(self).__name__}({', '.join(changed)})"

    def _core_params(self) -> dict[str, Any]:
        """Parameters forwarded to the core, with core names."""
        out: dict[str, Any] = {}
        for k, v in self.get_params().items():
            if k in self._python_only:
                continue
            out[self._rename.get(k, k)] = _jsonable(v)
        out["seed"] = _seed(getattr(self, "random_state", 0))
        return out

    # -- data -----------------------------------------------------------------------

    def _prepare_fit(self, x: Any, y: Any) -> tuple[list[CoreColumn], Any]:
        """Learn the schema, resolve a label column name, return core columns + y."""
        exclude: tuple[str, ...] = ()
        if isinstance(y, str):
            exclude = (y,)
            y = column_as_array(x, y)
        self._schema = infer_schema(
            x,
            categorical_features=getattr(self, "categorical_features", "auto"),
            text_features=getattr(self, "text_features", None),
            exclude=exclude,
        )
        self.n_features_in_ = len({f.source for f in self._schema.features})
        if input_kind(x) != "numpy":
            self.feature_names_in_ = np.array(
                list(dict.fromkeys(f.source for f in self._schema.features)), dtype=object
            )
        return to_core_columns(x, self._schema), y

    def _columns(self, x: Any) -> list[CoreColumn]:
        self._check_fitted()
        return to_core_columns(x, self._schema)

    def _check_fitted(self) -> None:
        if getattr(self, "_model", None) is None:
            raise NotFittedError(f"this {type(self).__name__} instance is not fitted yet")

    def _fit_core(
        self,
        columns: list[CoreColumn],
        y: np.ndarray | None,
        sample_weight: Any,
        extra: dict[str, Any] | None = None,
        eval_data: tuple[list[CoreColumn], np.ndarray, np.ndarray | None] | None = None,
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
            eval_y=None if eval_data is None else eval_data[1],
            eval_sample_weight=None if eval_data is None else eval_data[2],
        )
        self._summary = json.loads(self._model.summary_json())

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

    def _metadata(self) -> str:
        return json.dumps(
            {
                "format": "bamboo-python/1",
                "estimator": type(self).__name__,
                "params": {k: _jsonable(v) for k, v in self.get_params().items()},
                "schema": self._schema.to_dict(),
                "extra": self._extra_state(),
            }
        )

    def to_bytes(self) -> bytes:
        """Serialise the fitted estimator (native Bamboo binary format).

        Returns
        -------
        bytes
            The model, loadable with :func:`bamboo.load` or ``from_bytes``.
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

    @staticmethod
    def from_bytes(data: bytes) -> BambooEstimator:
        """Rebuild an estimator from :meth:`to_bytes` output.

        Parameters
        ----------
        data : bytes
            Serialised model.

        Returns
        -------
        BambooEstimator
            The fitted estimator.
        """
        model, meta_text = _core.CoreModel.from_bytes(bytes(data))
        meta = json.loads(meta_text)
        cls = _REGISTRY[meta["estimator"]]
        est = cls.__new__(cls)
        for k, v in meta["params"].items():
            setattr(est, k, v)
        est._model = model
        est._summary = json.loads(model.summary_json())
        est._schema = Schema.from_dict(meta["schema"])
        est.n_features_in_ = len({f.source for f in est._schema.features})
        if est._schema.input_kind != "numpy":
            sources = dict.fromkeys(f.source for f in est._schema.features)
            est.feature_names_in_ = np.array(list(sources), dtype=object)
        est._restore_extra_state(meta["extra"])
        return est

    def __getstate__(self) -> dict[str, Any]:
        state = {"params": self.get_params()}
        if getattr(self, "_model", None) is not None:
            state["model"] = self.to_bytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "model" in state:
            other = BambooEstimator.from_bytes(state["model"])
            self.__dict__.update(other.__dict__)
        for k, v in state["params"].items():
            setattr(self, k, v)

    # -- common fitted attributes ---------------------------------------------------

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


def load(path: str | os.PathLike[str]) -> BambooEstimator:
    """Load an estimator saved with :meth:`BambooEstimator.save`.

    Parameters
    ----------
    path : str or path-like
        File written by ``save``.

    Returns
    -------
    BambooEstimator
        The fitted estimator, of the class it was saved from.
    """
    with open(path, "rb") as fh:
        return BambooEstimator.from_bytes(fh.read())
