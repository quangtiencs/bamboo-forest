"""Type stubs of the native extension module."""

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
    def proximity(
        self,
        columns: list[tuple[str, str, Any, int]],
        other: list[tuple[str, str, Any, int]] | None,
        n_jobs: int = -1,
        oob: bool = False,
    ) -> np.ndarray: ...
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

def arrow_columns(obj: Any) -> list[tuple[str, np.ndarray | list[str | None]]]: ...
def param_names(kind: str) -> list[str]: ...
def core_version() -> str: ...
def point_coordinates(items: list[Any]) -> np.ndarray: ...

__all__: Any
