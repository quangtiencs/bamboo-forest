"""Sphinx configuration for Bamboo Forest."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

import bamboo_forest  # noqa: E402  (needs the built extension: `make dev`)

project = "Bamboo Forest"
author = "Bamboo Forest developers"
release = bamboo_forest.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "bamboo_forest_params",
]

autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": False,
}
autodoc_member_order = "groupwise"
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
nitpicky = False
exclude_patterns = ["_build"]
html_theme = "alabaster"
html_static_path = ["_static"]
html_logo = "_static/logo.png"
html_theme_options = {"logo_name": False}
doctest_global_setup = "import numpy as np\nimport bamboo_forest"
