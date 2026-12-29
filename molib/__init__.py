"""
molib
=====

molib is a Python package of general exact and approximation methods for multiobjective
optimization problems.
"""
from . import algorithms, core, problems, scalarizations
from .core import *
from .core import __all__ as _core_names
from .scalarizations import *
from .scalarizations import __all__ as _scalarization_names

__all__ = ["algorithms", "core", "problems", "scalarizations", *_core_names, *_scalarization_names]
