"""Keep Python estimators, docs and the Rust core in sync."""

import importlib.util
import inspect
import re
from pathlib import Path

import pytest

import bamboo_forest
from bamboo_forest import _docs

ESTIMATORS = [
    getattr(bamboo_forest, name)
    for name in bamboo_forest.__all__
    if inspect.isclass(getattr(bamboo_forest, name))
    and issubclass(getattr(bamboo_forest, name), bamboo_forest.BambooForestEstimator)
    and getattr(bamboo_forest, name) is not bamboo_forest.BambooForestEstimator
]


@pytest.mark.parametrize("cls", ESTIMATORS, ids=lambda c: c.__name__)
def test_every_parameter_reaches_the_core_or_is_python_only(cls):
    core = set(bamboo_forest.param_names(cls._kind))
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
        "AdversarialRandomForest",
        "BoostClassifier",
        "BoostRanker",
        "BoostRegressor",
        "CausalForest",
        "DensityForest",
        "ForestSpectralEmbedding",
        "FrequencyEncoder",
        "IsolationForest",
        "OrderedTargetEncoder",
        "ProbabilisticRegressor",
        "RandomForestClassifier",
        "RandomForestRegressor",
        "RandomTreesEmbedding",
        "SurvivalForest",
    }


def test_packaged_license_copies_match_the_repository_license() -> None:
    # The wheel / sdist (python/) and the npm package (js/) ship their own copy.
    root = Path(__file__).resolve().parents[2]
    license_text = (root / "LICENSE").read_text()
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    for copy in ("python/LICENSE", "js/LICENSE"):
        assert (root / copy).read_text() == license_text, copy


def test_packages_publish_the_repository_readme() -> None:
    # PyPI shows README.md itself (python/pyproject.toml: readme = "../README.md");
    # npm only reads the package's own folder, so js/ ships a copy.
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text()
    pyproject = (root / "python" / "pyproject.toml").read_text()
    assert 'readme = "../README.md"' in pyproject
    assert (root / "js" / "README.md").read_text() == readme, "run: cp README.md js/README.md"
    # Registries render the file away from the repository: links and images
    # must be absolute (or anchors within the page).
    targets = re.findall(r'(?:src|href)="([^"]+)"|\]\(([^)\s]+)\)', readme)
    relative = [t for pair in targets for t in pair if t and not t.startswith(("https://", "#"))]
    assert not relative, f"relative links in README.md: {relative}"


def test_readme_captions_the_stored_tabarena_run() -> None:
    # The line under the TabArena chart: date, version and time of the run in
    # benchmarks/results/tabarena.json (make tabarena rewrites it).
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "caption", root / "benchmarks" / "tabarena" / "caption.py"
    )
    assert spec is not None
    assert spec.loader is not None
    caption = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caption)
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert caption.LINE.findall(readme) == [caption.expected()], (
        "run: python benchmarks/tabarena/caption.py"
    )
