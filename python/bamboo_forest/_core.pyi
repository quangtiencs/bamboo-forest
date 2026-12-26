"""Type stubs of the native extension module."""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

class CoreModel:
    @staticmethod
    def fit(
        kind: str,
        columns: list[tuple[str, str, Any, int]],
        params_json: str,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        eval_columns: list[tuple[str, str, Any, int]] | None = None,
        eval_y: np.ndarray | None = None,
        eval_sample_weight: np.ndarray | None = None,
        y_upper: np.ndarray | None = None,
        eval_y_upper: np.ndarray | None = None,
        pipeline: FeaturePipeline | None = None,
        group: np.ndarray | None = None,
        eval_group: np.ndarray | None = None,
        early_stopping: Callable[..., int | None] | None = None,
    ) -> CoreModel: ...
    def predict(
        self,
        columns: list[tuple[str, str, Any, int]],
        view: str,
        n_jobs: int = -1,
        y: np.ndarray | None = None,
    ) -> np.ndarray: ...
    def shap_interventional(
        self,
        columns: list[tuple[str, str, Any, int]],
        background: list[tuple[str, str, Any, int]],
        n_jobs: int = -1,
    ) -> np.ndarray: ...
    def spectral(self, columns: list[tuple[str, str, Any, int]], params_json: str) -> CoreModel: ...
    def sample(self, n_samples: int, seed: int, n_jobs: int = -1) -> np.ndarray: ...
    def average_effect(self, target: str) -> tuple[float, float]: ...
    def fitted(self, name: str) -> np.ndarray: ...
    def proximity(
        self,
        columns: list[tuple[str, str, Any, int]],
        other: list[tuple[str, str, Any, int]] | None,
        n_jobs: int = -1,
        oob: bool = False,
    ) -> np.ndarray: ...
    def score(
        self,
        columns: list[tuple[str, str, Any, int]],
        y: np.ndarray,
        scoring: str | None,
        n_jobs: int,
        sample_weight: np.ndarray | None = None,
        group: np.ndarray | None = None,
    ) -> float: ...
    def default_scoring(self) -> str: ...
    def permutation_importance(
        self,
        columns: list[tuple[str, str, Any, int]],
        y: np.ndarray,
        scoring: str | None,
        groups: list[list[int]],
        n_repeats: int,
        seed: int,
        n_jobs: int,
        sample_weight: np.ndarray | None = None,
        group: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, bool]: ...
    def feature_effects(
        self,
        columns: list[tuple[str, str, Any, int]],
        positions: list[int],
        view: str,
        target: np.ndarray | None,
        grid_size: int,
        lower: float,
        upper: float,
        n_samples: int,
        n_ice: int,
        seed: int,
        n_jobs: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[float], list[dict[str, Any]]]: ...
    def tree_importances(self) -> np.ndarray: ...
    def summary_json(self) -> str: ...
    @property
    def kind(self) -> str: ...
    def to_bytes(self, metadata: str = "") -> bytes: ...
    def to_onnx(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> tuple[CoreModel, str]: ...

class FeaturePipeline:
    @staticmethod
    def fit(spec_json: str, columns: list[tuple[str, str, Any, int]]) -> FeaturePipeline: ...
    def output_specs(self) -> list[tuple[str, Literal["numerical", "categorical"], int]]: ...

class ArrowOwner: ...

class DistributedPlan:
    @staticmethod
    def fit(
        kind: str, columns: list[tuple[str, str, Any, int]], params_json: str
    ) -> DistributedPlan: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> DistributedPlan: ...

class DistributedShard:
    def __init__(self, plan: DistributedPlan) -> None: ...
    def push(
        self,
        plan: DistributedPlan,
        columns: list[tuple[str, str, Any, int]],
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        row_start: int | None = None,
        row_ids: np.ndarray | None = None,
        group: np.ndarray | None = None,
    ) -> None: ...
    @property
    def n_rows(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...

class Listener:
    def __init__(self, bind: str, advertise_host: str) -> None: ...
    @property
    def address(self) -> str: ...

def distributed_fit(
    plan: DistributedPlan,
    shard: DistributedShard,
    listener: Listener,
    rank: int,
    peers: list[str],
    lanes: int,
    timeout: float,
    session: int,
    memory_limit: int | None = None,
    eval_columns: list[tuple[str, str, Any, int]] | None = None,
    eval_y: np.ndarray | None = None,
    eval_sample_weight: np.ndarray | None = None,
    eval_group: np.ndarray | None = None,
    early_stopping: Callable[..., int | None] | None = None,
) -> CoreModel: ...
def ranking_metric(
    metric: str,
    y: np.ndarray,
    pred: np.ndarray,
    group: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float: ...
def concordance_index(duration: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float: ...
def arrow_columns(obj: Any) -> list[tuple[str, np.ndarray | list[str | None]]]: ...
def param_names(kind: str) -> list[str]: ...
def core_version() -> str: ...
def point_coordinates(items: list[Any]) -> np.ndarray: ...

__all__: Any
