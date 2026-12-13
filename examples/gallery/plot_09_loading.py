"""
Loading matrices
================

:func:`~brainfig.load_matrix` reads files and arrays, checks the size against the atlas and
says whether the matrix is directed. Here it reads files it has just written.
"""
import os
import tempfile

import numpy as np

import brainfig as bf

data = bf.datasets.synthetic("aal116", n_subjects=3)
atlas = data.atlas
folder = tempfile.mkdtemp()

# one .npy file per subject, in BIDS-style folders
for i, sub in enumerate(["sub-01", "sub-02", "sub-03"]):
    os.makedirs(os.path.join(folder, sub))
    np.save(os.path.join(folder, sub, f"{sub}_AAL116_fc.npy"), data.controls[i])

stack = bf.load_matrix(os.path.join(folder, "sub-*", "sub-*_AAL116_fc.npy"), atlas)
print(stack)
print(stack.subjects)

# %%
# A labelled CSV, written in another ROI order, comes back in atlas order.
order = np.random.default_rng(0).permutation(atlas.n_rois)
path = os.path.join(folder, "fc.csv")
with open(path, "w") as f:
    f.write("," + ",".join(atlas.labels[i] for i in order) + "\n")
    for i in order:
        f.write(atlas.labels[i] + "," + ",".join(f"{v:.6f}" for v in data.fc[i, order]) + "\n")
fc = bf.load_matrix(path, atlas)
print(fc)
print("same as the original:", np.allclose(fc.data, data.fc, atol=1e-6))

# %%
# A directed matrix is recognised, and plots use it.
coupling = bf.load_matrix(data.coupling, atlas)
print(coupling)
p = bf.plot_circle_chord(coupling, atlas, top_pct=0.5)
