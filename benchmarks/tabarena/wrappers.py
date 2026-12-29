"""AutoGluon wrappers of Bamboo Forest's default models, as TabArena runs them.

Each wrapper fits the library defaults with a plain ``fit(X, y)``: no eval set,
no tuning. TabArena bags every model over 8 folds and gives the wrappers the
validation fold only for its own ensembling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models import AbstractModel


class _BambooForest(AbstractModel):
    """Shared input handling: numeric and categorical columns, as they come."""

    label: str  # name on the leaderboard

    def _get_default_auxiliary_params(self) -> dict:
        params = super()._get_default_auxiliary_params()
        params.update({"valid_raw_types": ["int", "float", "category"]})
        return params

    @classmethod
    def supported_problem_types(cls) -> list[str]:
        return [BINARY, MULTICLASS, REGRESSION]

    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        params = super()._get_default_ag_args_ensemble(**kwargs)
        params["use_child_oof"] = False
        return params

    def _set_default_params(self) -> None:
        pass

    def _estimator(self, regressor: type, classifier: type, num_cpus: Any) -> Any:
        cls = regressor if self.problem_type == REGRESSION else classifier
        n_jobs = -1 if num_cpus in (None, "auto") else int(num_cpus)
        return cls(n_jobs=n_jobs, random_state=0, **self._get_model_params())

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs)
        if self.problem_type == REGRESSION:
            return self.model.predict(X)
        p = self.model.predict_proba(X)
        classes = np.asarray(self.model.classes_, dtype=int)
        if len(classes) != self.num_classes:
            # A bag fold without some class: zero probability for it.
            full = np.zeros((p.shape[0], self.num_classes))
            full[:, classes] = p
            p = full
        return self._convert_proba_to_unified_form(p)


class BambooForestBoostModel(_BambooForest):
    """``BoostClassifier`` / ``BoostRegressor`` with their defaults."""

    ag_key = "BAMBOO_FOREST_BOOST"
    ag_name = "BambooForestBoost"
    label = "Bamboo Forest Boost"

    def _fit(self, X, y, num_cpus="auto", sample_weight=None, **kwargs) -> None:
        from bamboo_forest import BoostClassifier, BoostRegressor

        X = self.preprocess(X, is_train=True)
        self.model = self._estimator(BoostRegressor, BoostClassifier, num_cpus)
        self.model.fit(X, np.asarray(y), sample_weight=sample_weight)
        self.params_trained["n_estimators"] = int(self.model.n_trees_)


class BambooForestRFModel(_BambooForest):
    """``RandomForestClassifier`` / ``RandomForestRegressor`` with their defaults."""

    ag_key = "BAMBOO_FOREST_RF"
    ag_name = "BambooForestRF"
    label = "Bamboo Forest RF"

    def _fit(self, X, y, num_cpus="auto", sample_weight=None, **kwargs) -> None:
        from bamboo_forest import RandomForestClassifier, RandomForestRegressor

        X = self.preprocess(X, is_train=True)
        self.model = self._estimator(RandomForestRegressor, RandomForestClassifier, num_cpus)
        self.model.fit(X, np.asarray(y), sample_weight=sample_weight)


MODELS = [BambooForestBoostModel, BambooForestRFModel]
