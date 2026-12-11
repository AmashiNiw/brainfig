"""brainfig: atlas-aware figures for brain connectivity and cross-modal coupling."""
from .atlas import Atlas
from .connectivity import Connectivity, is_directed, load_matrix
from .chord import plot_chord, plot_circle_chord, top_edges
from .group import fdr, permutation_test, plot_group_difference
from .layout import Plot, label_panels, panels
from .matrix import (network_matrix, network_strength, plot_matrix, plot_network_matrix,
                     plot_network_strength, reorder)
from .style import (GMSSFUSE_COLORS, YEO7_COLORS, figsize, lighten, paper, savefig,
                    shared_limits)

from . import brain  # noqa: F401  (needs nilearn only when called)

__version__ = "0.1.0"

__all__ = [
    "Atlas", "Connectivity", "load_matrix", "is_directed",
    "Plot", "panels", "label_panels", "reorder", "network_matrix", "network_strength", "plot_matrix",
    "plot_network_matrix", "plot_network_strength", "plot_chord", "plot_circle_chord", "top_edges",
    "plot_group_difference", "permutation_test", "fdr", "paper", "figsize", "savefig",
    "shared_limits", "lighten", "YEO7_COLORS", "GMSSFUSE_COLORS",
]
