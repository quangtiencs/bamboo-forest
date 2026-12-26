"""Random tree embeddings and spectral embeddings of tree kernels."""

from __future__ import annotations

import json
import warnings
from typing import Any, ClassVar

import numpy as np

from bamboo_forest._base import _REGISTRY, BambooForestEstimator
from bamboo_forest._docs import document

#: Core model kinds whose leaves define a forest kernel.
_KERNEL_KINDS = frozenset({"forest", "boost", "rank", "probreg", "arf", "embedding"})


@document(
    "Totally random trees embedding (scikit-learn ``RandomTreesEmbedding``).",
    overrides={
        "max_depth": ("int", "Depth of every tree."),
        "oblique": (
            "bool",
            "Sparse oblique splits: a drawn numerical feature is combined with others "
            "(varying in the node) into a direction ``Σ ±x_j / s_j`` (``s_j``: the "
            "feature's standard deviation over the training rows), cut at a threshold "
            "uniform between the node's smallest and largest projection.",
        ),
        "oblique_features": (
            "float or None",
            "Average number of features per oblique direction, at least 2 (a fractional "
            "part is the probability of one more feature); ``None`` = 3.",
        ),
    },
    extra="""
    Notes
    -----
    Each sample is encoded by the leaf it reaches in every tree; ``transform`` returns
    the one-hot encoding of those leaves (``n_output_features_`` columns).
    """,
)
class RandomTreesEmbedding(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "transformer"
    _kind: ClassVar[str] = "embedding"
    _rename: ClassVar[dict[str, str]] = {"n_estimators": "n_trees"}
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {"sparse_output"}

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        oblique: bool = False,
        oblique_features: float | None = None,
        sparse_output: bool = False,
        categorical_features: Any = "auto",
        text_features: Any = None,
        text_processing: Any = None,
        geo_features: Any = None,
        geo_processing: Any = None,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.oblique = oblique
        self.oblique_features = oblique_features
        self.sparse_output = sparse_output
        self.categorical_features = categorical_features
        self.text_features = text_features
        self.text_processing = text_processing
        self.geo_features = geo_features
        self.geo_processing = geo_processing
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> RandomTreesEmbedding:
        """Fit the random trees.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.

        Returns
        -------
        self
        """
        columns, _ = self._prepare_fit(X, None)
        self._fit_core(columns, None, None)
        return self

    @property
    def n_output_features_(self) -> int:
        """Number of columns produced by ``transform``."""
        self._check_fitted()
        return int(self._summary["n_output_features"])

    def apply(self, X: Any) -> np.ndarray:
        """Global one-hot column index of the leaf reached in every tree.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_estimators)
            Column indices in ``[0, n_output_features_)``.
        """
        return self._predict_view(X, "leaves").astype(np.int64)

    def transform(self, X: Any) -> Any:
        """One-hot leaf encoding.

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix of shape (n_samples, n_output_features)
            Binary encoding with ``n_estimators`` ones per row.
        """
        idx = self.apply(X)
        n, t = idx.shape
        if self.sparse_output:
            from scipy import sparse  # optional dependency

            data = np.ones(n * t, dtype=np.float64)
            indptr = np.arange(0, n * t + 1, t)
            return sparse.csr_matrix(
                (data, idx.ravel(), indptr), shape=(n, self.n_output_features_)
            )
        out = np.zeros((n, self.n_output_features_), dtype=np.float32)
        out[np.arange(n)[:, None], idx] = 1.0
        return out

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Fit, then transform ``X``.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : None
            Ignored.

        Returns
        -------
        ndarray or scipy.sparse.csr_matrix
            The embedding of ``X``.
        """
        return self.fit(X, y).transform(X)


@document(
    "Spectral embedding of a tree model's kernel: the encoder of random forest "
    "autoencoders (Vu, Kapar, Wright & Watson, NeurIPS 2025).",
    overrides={
        "estimator": (
            "estimator or None",
            "Tree model whose leaves define the kernel, fitted on the data given to "
            "``fit`` (a copy is fitted; the object passed is left unchanged): a "
            "random forest, booster, probabilistic regressor, "
            ":class:`AdversarialRandomForest` or :class:`RandomTreesEmbedding`. "
            "Supervised models need ``y``. ``None`` uses ``RandomTreesEmbedding()`` "
            "(100 totally random trees of depth 5), with this estimator's ``n_jobs`` "
            "and ``random_state``.",
        ),
        "n_components": ("int", "Dimension of the embedding."),
        "diffusion_time": (
            "float",
            "Diffusion time ``t`` (at least 0): the embedding is ``√n V Λ^t``. "
            "Larger values shrink the components with smaller eigenvalues; 0 keeps "
            "the plain eigenvectors.",
        ),
    },
    extra="""
    Notes
    -----
    Two samples are similar when they share leaves:
    ``k(x, x') = (1/B) Σ_b 1[same leaf of tree b] / n_b(x)``, with ``n_b(x)`` the
    number of training samples in the leaf of ``x``. On the training samples the
    kernel matrix ``K`` is symmetric, positive semi-definite and doubly stochastic;
    the embedding is the diffusion map ``Z = √n V Λ^t`` of its leading eigenpairs
    after the constant one. New samples are embedded by the Nyström extension,
    which for this kernel is an average over trees of one vector per leaf: the
    transform costs one prediction and returns ``Z`` on the training samples.
    Components beyond the kernel's rank (few distinct samples, few or shallow
    trees) are zero, with eigenvalue 0, and ``fit`` warns. Only the encoder is
    implemented (no ``inverse_transform``).
    """,
)
class ForestSpectralEmbedding(BambooForestEstimator):
    _estimator_type: ClassVar[str | None] = "transformer"
    _kind: ClassVar[str] = "spectral"
    _python_only: ClassVar[frozenset[str]] = BambooForestEstimator._python_only | {"estimator"}

    estimator: Any
    #: The fitted copy of ``estimator`` (any tree model).
    estimator_: Any

    def __init__(
        self,
        estimator: Any = None,
        *,
        n_components: int = 2,
        diffusion_time: float = 1.0,
        n_jobs: int = -1,
        random_state: Any = 0,
    ) -> None:
        self.estimator = estimator
        self.n_components = n_components
        self.diffusion_time = diffusion_time
        self.n_jobs = n_jobs
        self.random_state = random_state

    # -- nested parameters (``estimator__max_depth``) ----------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Hyper-parameters of the estimator.

        Parameters
        ----------
        deep : bool, default=True
            Also return the parameters of ``estimator`` as ``estimator__<name>``.

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        out = super().get_params(deep=False)
        if deep and isinstance(self.estimator, BambooForestEstimator):
            for k, v in self.estimator.get_params(deep=True).items():
                out[f"estimator__{k}"] = v
        return out

    def set_params(self, **params: Any) -> ForestSpectralEmbedding:
        """Set hyper-parameters, ``estimator__<name>`` for those of ``estimator``.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self
        """
        own = {k: v for k, v in params.items() if "__" not in k}
        super().set_params(**own)
        nested = {k.split("__", 1)[1]: v for k, v in params.items() if "__" in k}
        if nested:
            if not isinstance(self.estimator, BambooForestEstimator):
                raise ValueError("nested parameters need an estimator")
            self.estimator.set_params(**nested)
        return self

    def _source(self) -> Any:
        """Return a fresh, unfitted copy of the tree model."""
        if self.estimator is None:
            return RandomTreesEmbedding(n_jobs=self.n_jobs, random_state=self.random_state)
        est = self.estimator
        if not isinstance(est, BambooForestEstimator) or est._kind not in _KERNEL_KINDS:
            raise TypeError(
                "estimator must be a Bamboo Forest random forest, booster, probabilistic "
                "regressor, AdversarialRandomForest or RandomTreesEmbedding, got "
                f"{type(est).__name__}"
            )
        return type(est)(**est.get_params(deep=False))

    # -- fit / transform ---------------------------------------------------------

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> ForestSpectralEmbedding:
        """Fit the tree model, then embed its training samples.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : array-like or None
            Target of a supervised ``estimator`` (ignored by unsupervised ones).
        **fit_params : dict
            Passed to the tree model's ``fit`` (e.g. ``group`` of a ranker,
            ``sample_weight``).

        Returns
        -------
        self
        """
        source = self._source()
        source.fit(X, y, **fit_params)
        columns = source._columns(X)
        params = self._core_params()
        self._model = source._model.spectral(columns, json.dumps(params))
        self._schema = source._schema
        self._pipeline = getattr(source, "_pipeline", None)
        self.n_features_in_ = source.n_features_in_
        if hasattr(source, "feature_names_in_"):
            self.feature_names_in_ = source.feature_names_in_
        self._summary = json.loads(self._model.summary_json())
        self.estimator_ = source
        rank = int(np.count_nonzero(self.eigenvalues_))
        if rank < self.n_components:
            warnings.warn(
                f"the forest kernel has {rank} non-constant directions: the last "
                f"{self.n_components - rank} of the {self.n_components} components are zero "
                "(use fewer components, or more or deeper trees)",
                UserWarning,
                stacklevel=2,
            )
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Embed samples (Nyström extension of the training embedding).

        Parameters
        ----------
        X : array-like or DataFrame
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_components)
            The embedding; NaN for a sample whose leaves no training sample reached.
        """
        return self._predict_view(X, "transform")

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> np.ndarray:
        """Fit, then embed the training samples.

        Parameters
        ----------
        X : array-like or DataFrame
            Training data.
        y : array-like or None
            Target of a supervised ``estimator``.
        **fit_params : dict
            Passed to the tree model's ``fit``.

        Returns
        -------
        ndarray of shape (n_samples, n_components)
            The embedding of ``X``.
        """
        return self.fit(X, y, **fit_params).transform(X)

    @property
    def eigenvalues_(self) -> np.ndarray:
        """Leading eigenvalues of the kernel after the constant one, decreasing."""
        self._check_fitted()
        return np.asarray(self._summary["eigenvalues"], dtype=np.float64)

    # -- persistence -------------------------------------------------------------

    def _persisted_params(self) -> dict[str, Any]:
        out = super()._persisted_params()
        est = self.estimator
        if isinstance(est, BambooForestEstimator):
            out["estimator"] = {
                "estimator": type(est).__name__,
                "params": est._persisted_params(),
            }
        return out

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        spec = self.estimator
        if isinstance(spec, dict):
            est = _REGISTRY[spec["estimator"]].__new__(_REGISTRY[spec["estimator"]])
            for k, v in spec["params"].items():
                setattr(est, k, v)
            self.estimator = est
