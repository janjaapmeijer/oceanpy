# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import importlib.util
import os
import sys

# -- Make the repository importable as `oceanpy` ------------------------------
# The repository root *is* the package (oceanpy/__init__.py, oceanpy/obs, ...),
# but on Read the Docs it is cloned into a folder named after the version
# (e.g. `latest`), so adding its parent to sys.path is not enough. Register the
# root under the name `oceanpy` explicitly.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Heavy or compiled dependencies that are not needed to read the docstrings.
autodoc_mock_imports = [
    'gsw', 'xgcm', 'pygamma_n', 'skimage', 'netCDF4', 'pyproj',
    'distributed', 'joblib', 'matplotlib',
]


def _import_oceanpy():
    from sphinx.ext.autodoc.mock import mock
    with mock(autodoc_mock_imports):
        spec = importlib.util.spec_from_file_location(
            'oceanpy', os.path.join(ROOT, '__init__.py'),
            submodule_search_locations=[ROOT])
        module = importlib.util.module_from_spec(spec)
        sys.modules['oceanpy'] = module
        spec.loader.exec_module(module)


_import_oceanpy()

# -- Project information -------------------------------------------------------
project = 'OceanPy'
copyright = '2019-2026, Jan Jaap Meijer'
author = 'Jan Jaap Meijer'
version = '0.1'
release = '0.1'

# -- General configuration -----------------------------------------------------
root_doc = 'index'
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'nbsphinx',
]
exclude_patterns = ['**.ipynb_checkpoints', '_build']
templates_path = []

autodoc_default_options = {
    'members': True,
    'undoc-members': False,
    'show-inheritance': True,
}
autodoc_member_order = 'bysource'
napoleon_numpy_docstring = True
napoleon_google_docstring = False

# Notebooks are rendered with their stored outputs; never executed on RTD.
nbsphinx_execute = 'never'

# -- HTML output ---------------------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_static_path = []
