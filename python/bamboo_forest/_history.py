"""What a boosting model recorded at each iteration of its training."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["StopInfo", "TrainingHistory"]


def _values(raw: Any) -> np.ndarray:
    """Convert a summary list to floats (``null``, a non-finite value, becomes NaN)."""
    return np.array([np.nan if v is None else v for v in raw or []], dtype=np.float64)


@dataclass(frozen=True, repr=False)
class TrainingHistory:
    """Loss and eval metrics of a boosting model after each iteration.

    Read it from ``training_history_`` of a fitted :class:`BoostRegressor`,
    :class:`BoostClassifier`, :class:`BoostRanker` or
    :class:`ProbabilisticRegressor`, and draw it with
    :func:`bamboo_forest.plotting.plot_training_history`. The values are those
    of the model after each iteration, early-stopping rounds included (the
    model itself keeps the trees up to ``best_iteration``).

    Attributes
    ----------
    loss : str or None
        The loss measured as a metric: ``"rmse"`` (squared error),
        ``"mae"``, ``"huber:1.0"``, ``"pinball:0.9"`` (quantile, with its
        level), the deviances, ``"log_loss"``, ``"multi_log_loss"``,
        ``"ndcg"`` or ``"map"`` (rankers), ``"nll"`` (mean negative
        log-likelihood of probabilistic regression). ``None`` for a model
        saved by Bamboo Forest 0.4 or earlier, which recorded no losses.
    loss_higher_is_better : bool
        Whether a larger ``loss`` is better (ranking metrics).
    train_loss : ndarray of shape (n_iterations,)
        The loss on every training row (row subsampling included).
    validation_loss : ndarray of shape (n_iterations,) or None
        The loss on the validation data (``eval_set``), ``None`` without.
    metrics : tuple of str
        The eval metrics (``eval_metric``, by default the loss's metric), with
        their cut-off or parameter (``"ndcg@10"``, ``"pinball:0.9"``); the
        first one chooses the best iteration. Empty without validation data;
        ``("eval_metric",)`` for a model saved by Bamboo Forest 0.4 or earlier
        (its name and direction were not stored).
    metrics_higher_is_better : tuple of bool
        Whether a larger value is better, for each of ``metrics``.
    validation_metrics : dict of str to ndarray of shape (n_iterations,)
        The eval metrics on the validation data, by name, in the order of
        ``metrics``.
    best_iteration : int or None
        Iteration (0-based) whose trees the model keeps: with
        ``early_stopping_rounds`` (whether or not it stopped training), or
        when an ``early_stopping`` function stopped it; ``None`` otherwise.
    metadata : dict
        ``title`` and ``subtitle`` (the estimator) of plots.
    """

    loss: str | None
    loss_higher_is_better: bool
    train_loss: np.ndarray
    validation_loss: np.ndarray | None
    metrics: tuple[str, ...]
    metrics_higher_is_better: tuple[bool, ...]
    validation_metrics: dict[str, np.ndarray]
    best_iteration: int | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def _from_summary(cls, summary: dict[str, Any], estimator: str) -> TrainingHistory:
        validation_loss = _values(summary.get("eval_loss"))
        names = tuple(summary.get("eval_metrics") or ())
        higher = tuple(bool(h) for h in summary.get("eval_metrics_higher_is_better") or ())
        values = [_values(v) for v in summary.get("eval_metric_values") or ()]
        if not names and summary.get("eval_history"):
            # Saved by Bamboo Forest 0.4 or earlier: the first metric only, unnamed.
            names, higher, values = ("eval_metric",), (False,), [_values(summary["eval_history"])]
        if not any(len(v) for v in values):
            names, higher, values = (), (), []
        return cls(
            loss=summary.get("loss") or None,
            loss_higher_is_better=bool(summary.get("loss_higher_is_better", False)),
            train_loss=_values(summary.get("train_loss")),
            validation_loss=validation_loss if len(validation_loss) else None,
            metrics=names,
            metrics_higher_is_better=higher,
            validation_metrics=dict(zip(names, values, strict=True)),
            best_iteration=summary.get("best_iteration"),
            metadata={"title": "Training history", "subtitle": estimator},
        )

    @property
    def metric(self) -> str | None:
        """The first eval metric, which chooses the best iteration (``None`` without)."""
        return self.metrics[0] if self.metrics else None

    @property
    def metric_higher_is_better(self) -> bool:
        """Whether a larger value of ``metric`` is better."""
        return bool(self.metrics_higher_is_better and self.metrics_higher_is_better[0])

    @property
    def validation_metric(self) -> np.ndarray | None:
        """The first eval metric on the validation data (``None`` without)."""
        return self.validation_metrics[self.metrics[0]] if self.metrics else None

    @property
    def n_iterations(self) -> int:
        """Iterations recorded (trees grown, early-stopping rounds included)."""
        lengths = [len(self.train_loss)] + [len(v) for v in self.validation_metrics.values()]
        if self.validation_loss is not None:
            lengths.append(len(self.validation_loss))
        return max(lengths)

    def __len__(self) -> int:
        return self.n_iterations

    def to_dict(self) -> dict[str, dict[str, np.ndarray]]:
        """Return the curves by data set, then by metric name (``evals_result_``).

        ``{"train": {loss: values}, "validation": {loss: values, metric:
        values, ...}}``: the validation set only with validation data, the
        loss once when it is also an eval metric. A model saved by Bamboo
        Forest 0.4 or earlier has only ``{"validation": {"eval_metric":
        values}}``.
        """
        out: dict[str, dict[str, np.ndarray]] = {}
        if self.loss is not None and len(self.train_loss):
            out["train"] = {self.loss: self.train_loss}
        validation: dict[str, np.ndarray] = {}
        if self.loss is not None and self.validation_loss is not None:
            validation[self.loss] = self.validation_loss
        for name, values in self.validation_metrics.items():
            validation.setdefault(name, values)
        if validation:
            out["validation"] = validation
        return out

    def __repr__(self) -> str:
        parts = [f"{self.n_iterations} iterations", f"loss={self.loss!r}"]
        if self.metrics:
            parts.append(f"metrics={list(self.metrics)!r}")
        if self.best_iteration is not None:
            parts.append(f"best_iteration={self.best_iteration}")
        return f"TrainingHistory({', '.join(parts)})"


@dataclass(frozen=True)
class StopInfo:
    """What an ``early_stopping`` function sees after each iteration.

    Attributes
    ----------
    iteration : int
        The iteration just finished (0-based: the index of its tree).
    train : dict of str to float
        The loss on the training rows, by name (``{"log_loss": 0.41}``).
    validation : dict of str to float
        The loss and the eval metrics on the validation data, by name (the
        loss once when it is also an eval metric); empty without validation
        data.
    best_iteration : int or None
        The best iteration of the first eval metric so far (``None`` without
        validation data).
    history : dict
        The values so far, as in ``evals_result_``, as lists:
        ``history["validation"]["auc"][-1]`` is the latest AUC. Read only.
    """

    iteration: int
    train: dict[str, float]
    validation: dict[str, float]
    best_iteration: int | None
    history: dict[str, dict[str, list[float]]]


class _StopAdapter:
    """Call a user's ``early_stopping(info)`` from the core's arguments.

    Keeps the history as lists, so that each call costs the same whatever the
    iteration.
    """

    def __init__(self, function: Callable[[StopInfo], int | None]) -> None:
        if not callable(function):
            raise TypeError(f"early_stopping must be callable or None, got {function!r}")
        self.function = function
        self.history: dict[str, dict[str, list[float]]] = {}

    def __call__(
        self,
        iteration: int,
        loss: str,
        train_loss: float,
        validation_loss: float | None,
        names: list[str],
        metrics: list[float],
        best_iteration: int | None,
    ) -> int | None:
        train = {loss: train_loss}
        validation: dict[str, float] = {}
        if validation_loss is not None:
            validation[loss] = validation_loss
            for name, value in zip(names, metrics, strict=True):
                validation.setdefault(name, value)
        for part, values in (("train", train), ("validation", validation)):
            if values:
                curves = self.history.setdefault(part, {})
                for name, value in values.items():
                    curves.setdefault(name, []).append(value)
        info = StopInfo(iteration, train, validation, best_iteration, self.history)
        out = self.function(info)
        if out is None:
            return None
        if isinstance(out, (bool, np.bool_)) or not isinstance(out, (int, np.integer)):
            raise TypeError(
                "early_stopping must return None (continue) or the iteration whose trees "
                f"to keep (an int), got {out!r}"
            )
        if not 0 <= out <= iteration:
            raise ValueError(
                f"early_stopping returned {out} after iteration {iteration}: the iteration "
                f"to keep must be in [0, {iteration}]"
            )
        return int(out)
