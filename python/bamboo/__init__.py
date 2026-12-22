"""Bamboo: fast, accurate tree ensembles with a Rust core.

>>> import numpy as np
>>> from bamboo import RandomForestClassifier
>>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
>>> clf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, [0, 0, 1, 1])
>>> clf.predict(np.array([[0.2], [2.8]])).tolist()
[0, 1]
"""

from bamboo._base import BambooEstimator, NotFittedError, load
from bamboo._boost import BoostClassifier, BoostRegressor
from bamboo._core import core_version, param_names
from bamboo._density import DensityForest, DensityTree
from bamboo._embedding import RandomTreesEmbedding
from bamboo._encoding import FrequencyEncoder, OrderedTargetEncoder
from bamboo._forest import RandomForestClassifier, RandomForestRegressor
from bamboo._isolation import IsolationForest
from bamboo._probreg import ProbabilisticRegressor

__version__ = core_version()

__all__ = [
    "BambooEstimator",
    "BoostClassifier",
    "BoostRegressor",
    "DensityForest",
    "DensityTree",
    "FrequencyEncoder",
    "IsolationForest",
    "NotFittedError",
    "OrderedTargetEncoder",
    "ProbabilisticRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RandomTreesEmbedding",
    "__version__",
    "load",
    "param_names",
]
