"""Bamboo Forest: fast, accurate tree ensembles with a Rust core.

>>> import numpy as np
>>> from bamboo_forest import RandomForestClassifier
>>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
>>> clf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, [0, 0, 1, 1])
>>> clf.predict(np.array([[0.2], [2.8]])).tolist()
[0, 1]
"""

from bamboo_forest._base import BambooForestEstimator, NotFittedError, load
from bamboo_forest._boost import BoostClassifier, BoostRanker, BoostRegressor, ranking_score
from bamboo_forest._causal import CausalForest
from bamboo_forest._core import core_version, param_names
from bamboo_forest._density import AdversarialRandomForest, DensityForest
from bamboo_forest._embedding import ForestSpectralEmbedding, RandomTreesEmbedding
from bamboo_forest._encoding import FrequencyEncoder, OrderedTargetEncoder
from bamboo_forest._forest import RandomForestClassifier, RandomForestRegressor
from bamboo_forest._history import StopInfo, TrainingHistory
from bamboo_forest._isolation import IsolationForest
from bamboo_forest._probreg import ProbabilisticRegressor
from bamboo_forest._survival import SurvivalForest, concordance_index

__version__ = core_version()

__all__ = [
    "AdversarialRandomForest",
    "BambooForestEstimator",
    "BoostClassifier",
    "BoostRanker",
    "BoostRegressor",
    "CausalForest",
    "DensityForest",
    "ForestSpectralEmbedding",
    "FrequencyEncoder",
    "IsolationForest",
    "NotFittedError",
    "OrderedTargetEncoder",
    "ProbabilisticRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RandomTreesEmbedding",
    "StopInfo",
    "SurvivalForest",
    "TrainingHistory",
    "__version__",
    "concordance_index",
    "load",
    "param_names",
    "ranking_score",
]
