"""Type stubs of the native extension module."""

from typing import Any

import numpy as np

class CoreModel:
    @staticmethod
    def fit(
        kind: str,
        columns: list[tuple[str, str, np.ndarray, int]],
        params_json: str,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        eval_columns: list[tuple[str, str, np.ndarray, int]] | None = None,
        eval_y: np.ndarray | None = None,
        eval_sample_weight: np.ndarray | None = None,
        y_upper: np.ndarray | None = None,
        eval_y_upper: np.ndarray | None = None,
        pipeline_json: str | None = None,
    ) -> CoreModel: ...
    def predict(
        self,
        columns: list[tuple[str, str, np.ndarray, int]],
        view: str,
        n_jobs: int = -1,
        y: np.ndarray | None = None,
    ) -> np.ndarray: ...
    def shap_interventional(
        self,
        columns: list[tuple[str, str, np.ndarray, int]],
        background: list[tuple[str, str, np.ndarray, int]],
        n_jobs: int = -1,
    ) -> np.ndarray: ...
    def proximity(
        self,
        columns: list[tuple[str, str, np.ndarray, int]],
        other: list[tuple[str, str, np.ndarray, int]] | None,
        n_jobs: int = -1,
    ) -> np.ndarray: ...
    def summary_json(self) -> str: ...
    @property
    def kind(self) -> str: ...
    def to_bytes(self, metadata: str = "") -> bytes: ...
    def to_onnx(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> tuple[CoreModel, str]: ...

def param_names(kind: str) -> list[str]: ...
def core_version() -> str: ...
def point_coordinates(items: list[Any]) -> np.ndarray: ...

__all__: Any
