"""Sphinx configuration for the brainfig docs.

    pip install -e ".[docs,brain,mat]"
    sphinx-build -b html docs docs/_build/html

The gallery runs every ``examples/gallery/plot_*.py`` on synthetic data; brain views fetch
the AAL volume through nilearn on first use.
"""
import os
import sys
from datetime import date

import matplotlib

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import brainfig  # noqa: E402

project = "brainfig"
author = "AmashiNiw"  # as in LICENSE
copyright = f"{date.today().year}, {author}"
release = brainfig.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "auto_examples/*.ipynb", "auto_examples/*.py",
                    "auto_examples/*.zip", "auto_examples/*.json", "auto_examples/*.md5"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the signatures already show defaults; types add noise
autodoc_default_options = {"members": True, "undoc-members": False, "exclude-members": "__init__"}
add_module_names = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "nilearn": ("https://nilearn.github.io/stable/", None),
}

sphinx_gallery_conf = {
    "examples_dirs": os.path.join(HERE, "..", "examples", "gallery"),
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "download_all_examples": False,
    "remove_config_comments": True,
    "within_subsection_order": "FileNameSortKey",
    "image_scrapers": ("matplotlib",),
    "matplotlib_animations": False,
    "reset_modules": ("matplotlib",),
    "show_signature": False,
}

html_theme = "furo"
html_title = f"brainfig {release}"
html_static_path = []
templates_path = ["_templates"]
html_theme_options = {
    "source_repository": "https://github.com/AmashiNiw/brainfig",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [{
        "name": "GitHub", "url": "https://github.com/AmashiNiw/brainfig", "html": "GitHub", "class": "",
    }],
}
pygments_style = "friendly"
pygments_dark_style = "monokai"
