"""
Chord diagrams
==============

:func:`~brainfig.plot_circle_chord` shows the strongest connections of one connectome;
:func:`~brainfig.plot_chord` splits the circle for directed or bipartite coupling (SC → FC).
"""
import numpy as np

import brainfig as bf

data = bf.datasets.synthetic("aal116")
atlas = data.atlas

p = bf.plot_circle_chord(data.fc - np.eye(atlas.n_rois), atlas, top_pct=1.5, node_values=data.importance,
                         legend=True)
print(p, "-", p["n_edges"], "connections drawn")

# %%
# Directed coupling: rows (SC) on the right, columns (FC) on the left.
p = bf.plot_chord(data.coupling, atlas, top_pct=1.5, title="SC → FC")

# %%
# Merge dorsal and ventral attention and reorder the networks, as in Xia et al. (2025).
xia = (atlas.merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
            .reorder_networks(["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"]))
p = bf.plot_circle_chord(data.fc - np.eye(atlas.n_rois), xia, top_pct=1.5, legend=True)
