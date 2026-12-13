"""
Group differences and the Network-Based Statistic
=================================================

The synthetic patients have weaker connections inside the default mode network.
"""
import numpy as np

import brainfig as bf

data = bf.datasets.synthetic("aal116", n_subjects=20)
atlas, ctrl, pat = data.atlas, data.controls, data.patients

# %%
# Edgewise permutation test with FDR correction. The smallest possible p is 1 / (n_perm + 1),
# and the Benjamini-Hochberg cut-off over thousands of edges is far below 0.05, so use enough
# permutations: with 500 nothing here could pass.
diff, p = bf.permutation_test(ctrl, pat, n_perm=2000)
print(bf.fdr(p, symmetric=True).sum() // 2, "edges pass FDR at q = 0.05")
plot = bf.plot_group_difference(ctrl.mean(0), pat.mean(0), atlas, mask=bf.fdr(p, symmetric=True),
                                labels=("Controls", "Patients"))

# %%
# The Network-Based Statistic finds the connected component of affected edges.
res = bf.nbs(ctrl, pat, threshold=3.0, n_perm=500)
print(res)
dmn = atlas.members(list(atlas.network_names).index("DMN"))
inside = res.mask[np.ix_(dmn, dmn)].sum() / res.mask.sum()
print(f"{inside:.0%} of the significant edges are inside the DMN")
plot = bf.plot_matrix(res.t * res.mask, atlas, cmap="RdBu_r", center=0, cbar_label="t (significant edges)")
