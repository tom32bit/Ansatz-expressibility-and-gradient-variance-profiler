"""Ansatz expressibility and gradient-variance profiler.

A diagnostic toolkit for variational quantum algorithm design: it measures how
far a parameterised circuit's state ensemble is from Haar random, how the
variance of its cost gradients scales with circuit width and depth, and how much
of that depth survives a noisy device. The fitted exponents are then converted
into trainable widths and shot budgets.
"""

from . import ansatze, circuits, config, measures, studies

__version__ = "1.1.0"
# ``figures`` is imported on demand so the analysis layer stays matplotlib-free.
__all__ = ["ansatze", "circuits", "config", "figures", "measures", "studies"]
