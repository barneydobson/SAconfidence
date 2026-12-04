"""Estimate how many model runs Sobol sensitivity indices need."""

from importlib.metadata import version

from .core import Result, estimate, sample

__all__ = ["Result", "estimate", "sample"]
__version__ = version("saconfidence")
