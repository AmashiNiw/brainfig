"""brainfig: atlas-aware figures for brain connectivity and cross-modal coupling."""
from .atlas import Atlas
from .connectivity import Connectivity, is_directed, load_matrix
from .chord import plot_chord, plot_circle_chord, top_edges
from .coupling import plot_sc_fc_scatter, sc_fc_coupling
from .graph import (degree, network_metric, participation, plot_degree, plot_hubs, threshold,
                    within_module_z)
from .group import (NBSResult, bh_adjust, fdr, nbs, permutation_test, plot_group_difference,
                    plot_group_distributions)
from .layout import Plot, label_panels, panels
from .matrix import (network_matrix, network_strength, plot_matrix, plot_network_matrix,
                     plot_network_strength, reorder)
from .style import (GMSSFUSE_COLORS, YEO7_COLORS, figsize, lighten, paper, savefig,
                    shared_limits)

from . import brain, datasets  # noqa: F401  (brain needs nilearn only when called)

__version__ = "0.1.0"

__all__ = [
    "Atlas", "Connectivity", "load_matrix", "is_directed",
    "Plot", "panels", "label_panels", "reorder", "network_matrix", "network_strength", "plot_matrix",
    "plot_network_matrix", "plot_network_strength", "plot_chord", "plot_circle_chord", "top_edges",
    "plot_group_difference", "plot_group_distributions", "permutation_test", "fdr", "bh_adjust", "nbs",
    "NBSResult", "threshold", "degree", "participation", "within_module_z", "network_metric", "plot_degree",
    "plot_hubs", "sc_fc_coupling", "plot_sc_fc_scatter", "paper", "figsize", "savefig",
    "shared_limits", "lighten", "YEO7_COLORS", "GMSSFUSE_COLORS",
]
