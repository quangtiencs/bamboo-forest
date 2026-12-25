"""Sphinx configuration for Bamboo Forest."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

import bamboo_forest  # noqa: E402  (needs the built extension: `make dev`)
from sphinx_gallery.sorting import ExplicitOrder  # noqa: E402

EXAMPLES = Path(__file__).parents[1] / "examples"
# The feature scripts import their shared helpers (`_gallery.py`).
sys.path.insert(0, str(EXAMPLES / "features"))

project = "Bamboo Forest"
author = "Bamboo Forest developers"
copyright = "2026, Bamboo Forest developers"
release = bamboo_forest.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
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
html_theme = "pydata_sphinx_theme"
html_title = "Bamboo Forest"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "_static/logo.png"
html_show_sourcelink = False
html_context = {
    "github_user": "quangtiencs",
    "github_repo": "bamboo-forest",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "light",
}
html_theme_options = {
    "logo": {"text": "Bamboo Forest"},
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": True,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/quangtiencs/bamboo-forest",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/bamboo_forest/",
            "icon": "fa-brands fa-python",
        },
    ],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_sidebars = {"index": [], "getting_started": []}

# Example gallery: every examples/**/plot_*.py runs at build time, and each
# page offers the script and a notebook. `make docs` skips examples whose
# script has not changed since the last build.
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "ignore_pattern": r"_gallery\.py",
    "subsection_order": ExplicitOrder(["../examples/applications", "../examples/features"]),
    "within_subsection_order": "FileNameSortKey",
    "doc_module": ("bamboo_forest",),
    "backreferences_dir": "gen_modules/backreferences",
    "reference_url": {"bamboo_forest": None},
    "download_all_examples": False,
    "remove_config_comments": True,
    "write_computation_times": False,
    "show_memory": False,
    "thumbnail_size": (400, 280),
    "matplotlib_animations": False,
}
doctest_global_setup = "import numpy as np\nimport bamboo_forest"
