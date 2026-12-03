"""Estimate, from a small pilot sample, how many model runs Sobol indices need."""

from .core import Result, estimate, fix, run, sample

__all__ = ["Result", "estimate", "fix", "run", "sample"]
__version__ = "0.1.0"
