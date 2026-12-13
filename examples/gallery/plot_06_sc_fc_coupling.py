"""
Structure-function coupling
===========================

A ROI's SC-FC coupling is the rank correlation between its structural and functional
connectivity profiles (Baum et al. 2020).
"""
import brainfig as bf

data = bf.datasets.synthetic("aal116")
atlas, sc, fc = data.atlas, data.sc, data.fc

coupling = bf.sc_fc_coupling(sc, fc)
print(f"median coupling {sorted(coupling)[len(coupling) // 2]:.2f}")

fig, ax = bf.panels("AB", figsize=(11, 4), labels=False)
ax["A"].set_box_aspect(1)
bf.plot_sc_fc_scatter(sc, fc, atlas, ax=ax["A"], title="All edges")
p = bf.plot_sc_fc_scatter(sc, fc, atlas, rois=["Precuneus_L", "Calcarine_L", "Thalamus_L", "Frontal_Sup_L"],
                          ncols=2, ax=ax["B"])

# %%
# Coupling of every cortical ROI on the brain.
p = bf.brain.plot_brain(coupling, atlas, cmap="viridis", cbar_label="SC-FC coupling (ρ)")
