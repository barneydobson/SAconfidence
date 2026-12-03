"""saconfidence: how many model runs do Sobol sensitivity indices need?"""

from .core import Result, estimate, fix, run, sample
from .plot import plot

__all__ = ["Result", "estimate", "fix", "plot", "run", "sample"]
__version__ = "0.1.0"
