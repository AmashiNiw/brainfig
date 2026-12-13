"""
Matrices grouped by network
===========================

:func:`~brainfig.plot_matrix` orders ROIs by network and draws the network borders;
:func:`~brainfig.plot_network_matrix` averages each block.
"""
import matplotlib.pyplot as plt

import brainfig as bf

data = bf.datasets.synthetic("aal116")
atlas, fc = data.atlas, data.fc

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
bf.plot_matrix(fc, atlas, ax=axes[0], cmap="RdBu_r", center=0, cbar_label="FC")
bf.plot_network_matrix(fc, atlas, ax=axes[1], cbar_label="mean FC")

# %%
# Network strength, and the same matrix on another atlas. Every bundled atlas uses the same
# network names and colours.
schaefer = bf.datasets.synthetic("schaefer200")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
bf.plot_network_strength(fc, atlas, ax=axes[0], title="AAL-116")
bf.plot_network_strength(schaefer.fc, schaefer.atlas, ax=axes[1], title="Schaefer-200")
