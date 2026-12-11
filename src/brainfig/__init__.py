"""brainfig: atlas-aware figures for brain connectivity and cross-modal coupling."""
from .atlas import Atlas
from .chord import plot_chord, top_edges
from .matrix import (network_matrix, network_strength, plot_matrix, plot_network_matrix,
                     plot_network_strength, reorder)
from .style import (GMSSFUSE_COLORS, YEO7_COLORS, figsize, lighten, paper, savefig,
                    shared_limits)

__version__ = "0.1.0"
