"""
Degree and hubs
===============

Degree per ROI, and hub roles from participation and within-network degree
(Guimerà and Amaral 2005), with the atlas networks as modules.
"""
import matplotlib.pyplot as plt

import brainfig as bf

data = bf.datasets.synthetic("schaefer100")
atlas, fc = data.atlas, data.fc

fig = plt.figure(figsize=(11, 3.4), constrained_layout=True)
left, right = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[2.3, 1]))
deg = bf.plot_degree(fc, atlas, ax=left, density=0.1)
hubs = bf.plot_hubs(fc, atlas, ax=right, density=0.1, z_hub=1.5, label=6)
print("hubs:", [atlas.labels[i] for i in deg["hubs"][:5]])
