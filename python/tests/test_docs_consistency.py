"""Keep Python estimators, docs and the Rust core in sync."""

import inspect

import pytest

import bamboo
from bamboo import _docs

ESTIMATORS = [
    getattr(bamboo, name)
    for name in bamboo.__all__
    if inspect.isclass(getattr(bamboo, name))
    and issubclass(getattr(bamboo, name), bamboo.BambooEstimator)
    and getattr(bamboo, name) is not bamboo.BambooEstimator
]


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_every_parameter_reaches_the_core_or_is_python_only(cls):
    core = set(bamboo.param_names(cls._kind))
    for name in cls._get_param_names():
        if name in cls._python_only:
            continue
        assert cls._rename.get(name, name) in core, f"{cls.__name__}.{name} is unknown to the core"


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_every_parameter_is_documented(cls):
    doc = cls.__doc__ or ""
    for name in cls._get_param_names():
        assert f"\n{name} : " in doc, f"{cls.__name__}.{name} missing from docstring"
        assert name in _docs.PARAMS or name in doc


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_public_methods_have_docstrings(cls):
    for name, member in inspect.getmembers(cls):
        if name.startswith("_") or not callable(member):
            continue
        assert inspect.getdoc(member), f"{cls.__name__}.{name} has no docstring"


def test_all_estimators_exported():
    assert {c.__name__ for c in ESTIMATORS} == {
        "BoostClassifier",
        "BoostRegressor",
        "DensityForest",
        "DensityTree",
        "FrequencyEncoder",
        "IsolationForest",
        "OrderedTargetEncoder",
        "ProbabilisticRegressor",
        "RandomForestClassifier",
        "RandomForestRegressor",
        "RandomTreesEmbedding",
    }
