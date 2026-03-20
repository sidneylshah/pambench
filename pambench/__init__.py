"""PAMBench — passive acoustic mapping beamforming library.

Quickstart
----------
>>> import pambench
>>> from pambench.io.loader import LoadOptions
>>> elem_pos = pambench.probe_element_positions("L7-4")
>>> data = pambench.load("experiment.mat", LoadOptions(fs=4e6, c=1500, element_positions=elem_pos))
>>> grid = pambench.Grid(x_min=0.0, x_max=0.038, nx=128,
...                      y_min=0.0, y_max=0.05,  ny=140)
>>> tea = pambench.TEA()
>>> pam = tea(data, grid)
>>> pambench.plot_pam(pam, grid, title="TEA")
"""

from .io.loader import load, LoadOptions
from .io.probes import probe_element_positions, list_probes, PROBES
from .data.recording import PamData
from .data.grid import Grid
from .algorithms.base import Algorithm, DelayAndSumAlgorithm
from .algorithms.tea import TEA
from .algorithms.rcb import RCB
from .algorithms.atp import ATP
from .metrics.metrics import evaluate
from .visualization.plotting import plot_pam, plot_comparison, plot_profile

__all__ = [
    "load",
    "PamData",
    "Grid",
    "LoadOptions",
    "Algorithm",
    "DelayAndSumAlgorithm",
    "TEA",
    "RCB",
    "ATP",
    "evaluate",
    "plot_pam",
    "plot_comparison",
    "plot_profile",
    "probe_element_positions",
    "list_probes",
    "PROBES",
]
