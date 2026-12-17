"""oceanpy.models"""
# Modules are imported on first use (oceanpy/_lazy.py); the order is that of the former
# `from .<module> import *` lines (a name in several modules resolves to the last).
from .._lazy import attach as _attach

_MODULES = ['meteorology', 'gcm', 'qgvb', 'velocity']
__getattr__, __dir__, __all__ = _attach(__name__, __file__, _MODULES)
