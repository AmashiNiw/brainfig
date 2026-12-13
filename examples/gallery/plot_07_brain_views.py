"""
ROI values and edges on the brain
=================================

Surface views, a glass brain (which shows subcortex and cerebellum) and the strongest
edges between ROI centroids. Needs nilearn; the AAL volume is fetched on first use.
"""
import matplotlib.pyplot as plt
import numpy as np

import brainfig as bf

data = bf.datasets.synthetic("aal116")
atlas = data.atlas

p = bf.brain.plot_brain(data.importance, atlas, threshold=0.4, vmin=0.4, vmax=1, cbar_label="Node importance")

# %%
fig = plt.figure(figsize=(9, 3))
p = bf.brain.plot_brain_glass(data.importance, atlas, fig=fig, threshold=0.4, vmin=0.4, vmax=1)

# %%
# The strongest 1% of connections, nodes sized by importance.
fig = plt.figure(figsize=(9, 3))
p = bf.brain.plot_brain_edges(data.fc - np.eye(atlas.n_rois), atlas, fig=fig, top_pct=1,
                              node_values=data.importance)

# %%
# Directed coupling is drawn with arrows.
fig = plt.figure(figsize=(6, 3))
p = bf.brain.plot_brain_edges(data.coupling, atlas, fig=fig, top_pct=0.3, display_mode="xz")
