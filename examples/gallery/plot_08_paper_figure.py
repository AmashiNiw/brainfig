"""
A multi-panel paper figure
==========================

:func:`~brainfig.panels` sizes the figure for a venue's column and labels the panels.
Plots that draw several panels fill the area of the axes they are given.
"""
import numpy as np

import brainfig as bf

data = bf.datasets.synthetic("aal116")
atlas, fc = data.atlas, data.fc

with bf.paper("ieee"):
    fig, ax = bf.panels("AB;CC", venue="ieee", height=5.5)
    bf.plot_matrix(fc, atlas, ax=ax["A"], cmap="RdBu_r", center=0, title="FC")
    bf.plot_circle_chord(fc - np.eye(atlas.n_rois), atlas, ax=ax["B"], top_pct=1, title="Top 1%")
    bf.plot_group_difference(data.controls.mean(0), data.patients.mean(0), atlas, ax=ax["C"], fontsize=5,
                             labels=("Controls", "Patients"))
# bf.savefig(fig, "figures/fig3") writes figures/fig3.pdf and .png
