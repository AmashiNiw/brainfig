# brainfig

Atlas-aware figures for brain connectivity and cross-modal coupling (SC↔FC, group differences), so the network ordering, boundaries, labels and colours come from the atlas instead of being re-coded in every notebook.

<p align="center">
  <img src="docs/images/circle_chord.png" width="44%" alt="Full-circle chord with network thumbnails">
  <img src="docs/images/brain_surface.png" width="50%" alt="ROI values on the cortical surface">
</p>

All pictures in this README come from seeded synthetic connectomes (`scripts/make_readme_figures.py`), not from patient data.

```python
import brainfig as bf

atlas = bf.Atlas.load("aal116")            # AAL-116 with Yeo-7 networks + Sub (subcortex/cerebellum)

bf.plot_matrix(W, atlas, cbar_label="|w_ij|")          # ROI x ROI, grouped by network
bf.plot_network_matrix(W, atlas)                       # network x network, annotated
bf.plot_chord(W, atlas, top_pct=2)                     # rows (e.g. SC) right, columns (e.g. FC) left
fig, axes, diff = bf.plot_group_difference(W_ctrl, W_pd, atlas)

diff, p = bf.permutation_test(ctrl_stack, pd_stack, n_perm=5000)
fig, axes, _ = bf.plot_group_difference(W_ctrl, W_pd, atlas, mask=bf.fdr(p, symmetric=True))

with bf.paper("lncs"):                                 # MICCAI-sized fonts, Type 42 PDF fonts
    fig, ax = plt.subplots(figsize=bf.figsize("lncs", aspect=0.5))
    ...
    bf.savefig(fig, "figures/fig2_coupling")           # writes .pdf and .png
```

![plot_matrix and plot_network_matrix](docs/images/matrix.png)

<p align="center"><img src="docs/images/chord_split.png" width="45%" alt="Split chord, rows on the right and columns on the left"></p>

`plot_group_difference` puts both groups on one colour scale and the difference on a symmetric one; `mask=` keeps only significant entries (here an injected DMN effect):

![Group difference with permutation-test mask](docs/images/group_difference.png)

Your own parcellation or network assignment:

```python
atlas = bf.Atlas.from_assignment("yeo8_aal116.npy", ["Sub", "VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN"],
                                 bf.GMSSFUSE_COLORS)
```

A matrix whose size does not match the atlas raises an error; there is no silent fallback partition.

Merge or reorder networks, e.g. the seven subnetworks of Xia et al. (2025, *Medical Image Analysis*), where dorsal and ventral attention form one network:

```python
xia = (bf.Atlas.load("aal116")
         .merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
         .reorder_networks(["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"]))
bf.plot_circle_chord(edge_importance, xia, top_pct=2, legend=True)   # full-circle chord, one connectome
bf.plot_circle_chord(edge_importance, xia, node_values=node_importance, thumbnails=True)  # + brain per network
```

ROI boxes on the inner ring are filled for ROIs with a drawn connection, or shaded by `node_values`. With `thumbnails=True` (needs the brain extra below) each network gets a small brain beside its arc: cortical networks on the surface, in the lateral or medial view that shows more of the network; subcortex and cerebellum as voxel surfaces inside a faint brain outline. `thumbnail_views={"DMN": "medial_left"}` overrides the view.

## ROI values on the brain

Needs `pip install "brainfig[brain]"` (nilearn). The cortical surface is nilearn's bundled fsaverage5; the AAL volume is fetched by nilearn on first use (or pass `atlas_img=` / `data_dir=`).

```python
fig, axes = bf.brain.plot_brain(node_importance, atlas, threshold=0.5, cmap="winter_r",
                                cbar_label="Node importance")            # lateral + medial, both hemispheres
bf.brain.plot_brain_glass(node_importance, atlas)                        # glass brain: includes subcortex and cerebellum
bf.brain.plot_brain_nodes(node_importance, atlas, threshold=0.5)         # markers at ROI centroids, no volume needed
img = bf.brain.paint(node_importance, atlas)                             # NIfTI with each ROI set to its value
```

![Glass brain: includes subcortex and cerebellum](docs/images/brain_glass.png)

Each surface vertex takes the most frequent ROI sampled between the white and pial surfaces, so region borders stay sharp. Subcortical and cerebellar ROIs do not reach the cortical surface; use the glass-brain or node view for them. `plot_brain` accepts a matplotlib `SubFigure` as `fig=`, so brain views and chords can share one figure (see `scripts/demo_xia_style.py`).

## Interactive figures in Jupyter

`pip install "brainfig[interactive]"` adds controls next to each figure. Change networks (reorder, or merge with `Att=dAtt+vAtt`), palette, top-%, colour limits, thresholds, views and size; **Save** writes the figure, and **Show code** prints brainfig code that rebuilds exactly the figure on screen (the tests check this pixel for pixel).

```python
from brainfig import interactive as bfi

bfi.chord(W, atlas, node_values=importance)        # circle or split, thumbnails, labels
bfi.matrix(W, atlas)                               # ROI or network level
bfi.brain(values, atlas, data_dir="~/nilearn_data") # views, threshold, surface
bfi.group(W_ctrl, W_pd, atlas, p=pvalues)          # mask by p or FDR
```

`examples/interactive.ipynb` runs all four on synthetic data.

## The AAL-116 network table

`src/brainfig/data/aal116.csv` is built by `scripts/build_aal116_yeo7.py` from voxel overlap between the AAL-116 SPM12 volume (as fetched by `nilearn.datasets.fetch_atlas_aal`) and the Yeo et al. (2011) 7-network MNI152 volume (liberal mask, shipped with FreeSurfer):

- each region gets the Yeo network holding most of its 1 mm voxels; left/right pairs are pooled so both hemispheres agree;
- regions with less than 30% of their voxels in the Yeo cortical mask are `Sub`. Every subcortical, cerebellar, hippocampal and amygdala region has coverage ≤ 0.17 and every cortical region ≥ 0.43, so the cut-off is not sensitive;
- `purity`, `runner_up` and the `frac_*` columns record how clear each assignment is. Twelve cortical regions have purity below 0.5 (e.g. precuneus 0.37 DMN vs 0.31 dAtt), which is a limit of mapping a coarse anatomical atlas onto functional networks.

Rows follow AAL label-code order, which is the ROI order of `NiftiLabelsMasker` time series.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
```

`scripts/reproduce_brain_fc_sc.py` rebuilds the GM-SSFuse interaction figures from saved coupling matrices and checks the network-level values against the original notebook code. `scripts/demo_xia_style.py` lays out Figs 4 and 9 of Xia et al. (2025) from PPMI connectomes. `scripts/make_readme_figures.py --out docs/images` regenerates the pictures above.

## License

MIT
