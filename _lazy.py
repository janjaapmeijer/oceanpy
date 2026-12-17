"""
Lazy loading of oceanpy's subpackages and modules (PEP 562).

`import oceanpy` used to import every module (models, obs, plot, tools, and their dependencies such as
pygamma_n): about 20 s, paid again by every joblib worker that imports any part of oceanpy. With lazy
loading, a module is imported when one of its names is first used:

    import oceanpy as op
    op.dynamic_height(...)                                  # imports oceanpy.obs.hydrography only
    from oceanpy.obs.hydrography import dynamic_height      # same
    from oceanpy import *                                   # still imports everything (via __all__)

Each package's __init__ lists its modules in the order of the former `from .module import *` lines; a name
defined in several modules resolves to the last one, as before. The names of each module are read from
its source (its __all__, else its top-level functions, classes and assignments) without importing it; any
other name (e.g. one a module imported itself) falls back to importing the modules in order.
"""
import ast
import importlib
import os


def _module_names(path):
    """Public names of a module file: its __all__ if it is a literal list, else top-level defs/assignments."""
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    names = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in node.targets):
            try:
                return [str(n) for n in ast.literal_eval(node.value)]
            except ValueError:
                break
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return [n for n in names if not n.startswith('_')]


def attach(package, init_file, modules):
    """(__getattr__, __dir__, __all__) for a package whose `modules` (module files or subpackages, in
    star-import order) are loaded on first use."""
    here = os.path.dirname(init_file)
    index = {}
    for m in modules:
        if os.path.isdir(os.path.join(here, m)):
            names = importlib.import_module(f'{package}.{m}').__all__      # lazy subpackage: cheap
        else:
            names = _module_names(os.path.join(here, f'{m}.py'))
        for n in names:
            index[n] = m                                                    # later modules win
    names_all = sorted(index)

    def __getattr__(name):
        if name in modules:
            return importlib.import_module(f'{package}.{name}')
        if name in index:
            return getattr(importlib.import_module(f'{package}.{index[name]}'), name)
        if not name.startswith('__'):
            found = None
            for m in modules:                                               # former star-import semantics
                mod = importlib.import_module(f'{package}.{m}')
                if hasattr(mod, name):
                    found = getattr(mod, name)
            if found is not None:
                return found
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__():
        return sorted(set(names_all) | set(modules))

    return __getattr__, __dir__, names_all
