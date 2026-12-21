"""
Syntropy: A package for multivariate information theory on discrete and continuous random variables.

This package provides tools for computing information-theoretic quantities
including entropy, mutual information, and various multivariate decompositions
for discrete, Gaussian, and general continuous distributions.
"""

from importlib.metadata import version as _version

__version__ = _version("syntropyx")
__author__ = "Thomas F. Varley"
__email__ = "tfvarley@uvm.edu"

from . import discrete
from . import gaussian
from . import knn
from . import mixed
from . import lattices
# from . import ordinal # Not ready yet 


# `neural` depends on torch + nflows (heavy, optional). Import it lazily so the
# core library works without them; `syntropy.neural` triggers the import only
# when actually accessed.
def __getattr__(name: str) -> object:
    """
    Lazily imports optional submodules on first attribute access.

    Parameters
    ----------
    name : str
        The attribute being accessed on the syntropy package.

    Returns
    -------
    object
        The imported submodule, if name is a recognized lazy submodule.

    """
    if name == "neural":
        import importlib

        return importlib.import_module(".neural", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# `neural` is left out, because `from syntropy import *` would then try to import
# it, and fail if the optional dependencies are not installed.
__all__ = [
    "discrete",
    "gaussian",
    "knn",
    "mixed",
    "lattices",
    # "ordinal",
    "__version__",
    "__author__",
    "__email__",
]
