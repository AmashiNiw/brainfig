# brainfig

Atlas-aware figures for brain connectivity and cross-modal coupling (SC↔FC, group differences), so the network ordering, boundaries, labels and colours come from the atlas instead of being re-coded in every notebook.

**Documentation:** <https://amashiniw.github.io/brainfig/>. It has a guide, an API reference and a gallery of examples that run on synthetic data (`bf.datasets.synthetic()`).

<p align="center">
  <img src="docs/images/circle_chord.png" width="44%" alt="Full-circle chord with network thumbnails">
  <img src="docs/images/brain_surface.png" width="50%" alt="ROI values on the cortical surface">
</p>

All pictures in this README come from seeded synthetic connectomes (`scripts/make_readme_figures.py`), not from patient data.

```python
import brainfig as bf

atlas = bf.Atlas.load("aal116")            # AAL-116 with Yeo-7 networks + Sub (subcortex/cerebellum)
                                           # or "schaefer100/200/400", "harvardoxford110", "power264"

bf.plot_matrix(W, atlas, cbar_label="|w_ij|")          # ROI x ROI, grouped by network
bf.plot_network_matrix(W, atlas)                       # network x network, annotated
bf.plot_chord(W, atlas, top_pct=2)                     # rows (e.g. SC) right, columns (e.g. FC) left
bf.plot_group_difference(W_ctrl, W_pd, atlas)          # controls, patients, difference

diff, p = bf.permutation_test(ctrl_stack, pd_stack, n_perm=5000)
bf.plot_group_difference(W_ctrl, W_pd, atlas, mask=bf.fdr(p, symmetric=True))

with bf.paper("lncs"):                                 # MICCAI-sized fonts, Type 42 PDF fonts
    fig, ax = plt.subplots(figsize=bf.figsize("lncs", aspect=0.5))
    ...
    bf.savefig(fig, "figures/fig2_coupling")           # writes .pdf and .png
```

![plot_matrix and plot_network_matrix](docs/images/matrix.png)

### Every plot works the same way

Every plot takes `ax=` (or makes its own figure) and returns a `bf.Plot`:

```python
p = bf.plot_circle_chord(W, atlas, top_pct=2)
p.fig, p.ax, p.axes          # where it drew
p.colorbar, p.colorbars      # colorbars it added
p.artist                     # main artist: image, ribbon collection, bars, or nilearn display
p["edges"]                   # what it computed: rows, cols, weights of the drawn ribbons
p.save("figures/chord")      # .pdf and .png of the whole figure
```

`p.values` lists what each plot computed: `"matrix"` for matrices, `"edges"` and `"n_edges"` for chords, `"diff"` for group differences, `"values"` for brain views.

### Paper figures

`bf.panels` lays out a figure at a venue's column width with (a), (b), ... labels. Plots that draw several panels (group differences, brain views, glass brains) fill the area of the `ax` they are given, so any plot fits any panel:

```python
fig, ax = bf.panels("AB;CC;DE", venue="ieee", height=9)    # IEEE double column
bf.plot_matrix(fc, atlas, ax=ax["A"], cmap="RdBu_r", center=0, title="FC")
bf.plot_circle_chord(fc, atlas, ax=ax["B"], top_pct=1, title="Top 1%")
bf.plot_group_difference(ctrl, pat, atlas, ax=ax["C"], fontsize=5)
bf.brain.plot_brain(importance, atlas, ax=ax["D"], views=("lateral_left", "medial_left"))
bf.brain.plot_brain_glass(importance, atlas, ax=ax["E"], display_mode="lr")
bf.savefig(fig, "figures/fig3")
```

<p align="center"><img src="docs/images/panels.png" width="80%" alt="Five-panel figure made with bf.panels"></p>

`bf.label_panels(axes)` adds the same labels to axes you made yourself.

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

## Loading matrices

`bf.load_matrix` replaces the loading code at the top of each notebook. It checks the size against the atlas and says whether the matrix is directed:

```python
fc = bf.load_matrix("sub-01_AAL116_correlation_matrix.mat", atlas)
# <Connectivity 116 x 116, undirected (symmetric), AAL-116 / Yeo-7; from sub-01_AAL116_correlation_matrix.mat:data>

pd = bf.load_matrix("patients/sub-*/sub-*_AAL116_correlation_matrix.mat", atlas)   # one file per subject
pd.subjects                  # ("sub-01", "sub-02", ...) from the BIDS sub- entity, else the file names
pd.subject("sub-02")         # one subject
ctrl = bf.load_matrix("dataset_FC/Control/X.npy", atlas)                       # (subjects, N, N) stack

A = bf.load_matrix("A_fc_to_sc_mean.npy", atlas)
A.directed                   # True: plot_circle_chord then draws both directions

diff, p = bf.permutation_test(ctrl, pd)
bf.plot_group_difference(ctrl.mean(0), pd.mean(0), atlas, mask=bf.fdr(p, symmetric=True))
```

| Source | Notes |
|---|---|
| `.mat` | needs scipy (`pip install "brainfig[mat]"`); MATLAB v7.3 files also need h5py. A file with several variables needs `key=`, unless only one has the atlas size. Cell arrays of matrices become stacks. |
| `.npy`, `.npz` | `.npz` with several arrays: as `.mat` |
| `.csv`, `.tsv`, `.txt` | comma, tab or space separated; ROI labels as a header row and/or first column are allowed. When the labels are the atlas labels in another order, rows and columns are put in atlas order. |
| list of files or glob pattern | loaded as a stack of subjects |
| array | `(N, N)`, `(subjects, N, N)`, or `(N, N, subjects)` as MATLAB stores stacks |
| nilearn `ConnectivityMeasure` | its output, square or `vectorize=True` (unpacked using `measure=cm` or the atlas size), or the fitted measure itself for its `mean_` |

The result works wherever an array does (`np.asarray(fc)`, `fc.mean(0)`, `ctrl - pd`). `directed=False` requires a symmetric matrix and raises otherwise; `directed=True` treats a symmetric one as directed. `fc.notes` lists what the loader changed or found: moved axes, reordered labels, NaNs. A wrong size raises with the bundled atlas it would fit, and a time series (time × ROIs) raises with a pointer to `ConnectivityMeasure`.

## ROI values on the brain

Needs `pip install "brainfig[brain]"` (nilearn). The cortical surface is nilearn's bundled fsaverage5; the AAL volume is fetched by nilearn on first use (or pass `atlas_img=` / `data_dir=`).

```python
bf.brain.plot_brain(node_importance, atlas, threshold=0.5, cmap="winter_r",
                    cbar_label="Node importance")                        # lateral + medial, both hemispheres
bf.brain.plot_brain_glass(node_importance, atlas)                        # glass brain: includes subcortex and cerebellum
bf.brain.plot_brain_nodes(node_importance, atlas, threshold=0.5)         # markers at ROI centroids, no volume needed
bf.brain.plot_brain_edges(fc, atlas, top_pct=1, node_values=node_importance)  # strongest edges between centroids
img = bf.brain.paint(node_importance, atlas)                             # NIfTI with each ROI set to its value
```

![Glass brain: includes subcortex and cerebellum](docs/images/brain_glass.png)

`plot_brain_edges` draws the top `top_pct` percent of edges (or those `>= threshold`; `absolute=True` ranks by `|W|`, for differences or t values) with nodes coloured by network. A directed matrix gets arrows. Only ROIs with a drawn edge are shown unless `all_nodes=True`.

![Strongest edges on a glass brain](docs/images/brain_edges.png)

Each surface vertex takes the most frequent ROI sampled between the white and pial surfaces, so region borders stay sharp. Subcortical and cerebellar ROIs do not reach the cortical surface; use the glass-brain or node view for them. Brain views take `ax=` like every other plot, or a matplotlib `SubFigure` as `fig=` (see `scripts/demo_xia_style.py`).

## Hubs, SC–FC coupling and group statistics

```python
bf.plot_degree(fc, atlas, density=0.1)                 # degree per ROI by network; hubs > mean + 1 SD named
bf.plot_hubs(fc, atlas, density=0.1, z_hub=1.5)        # participation vs within-network degree z
bf.degree(fc, density=0.1); bf.participation(fc, atlas); bf.within_module_z(fc, atlas)
```

![Degree and hub roles](docs/images/degree_hubs.png)

Graph measures use the strongest `density` share of edges, or the edges `>= value`, or else all positive edges, on undirected matrices. The atlas networks are the modules for participation and within-network degree, following Guimerà and Amaral (2005), whose hub cut-off is z ≥ 2.5. `plot_degree` also takes one value per ROI, e.g. a group's mean degree.

```python
coupling = bf.sc_fc_coupling(sc, fc)                   # per ROI; (subjects, N) for stacks
bf.plot_sc_fc_scatter(sc, fc, atlas)                   # every edge; within-network edges coloured
bf.plot_sc_fc_scatter(sc, fc, atlas, rois=["Precuneus_L", "Thalamus_L"])   # one panel per ROI
bf.brain.plot_brain(coupling, atlas)                   # coupling on the cortex
```

![SC–FC scatter, all edges and per ROI](docs/images/sc_fc_scatter.png)

A ROI's coupling is the Spearman correlation between its SC and FC profiles, using only the ROIs it is structurally connected to (Baum et al. 2020, *PNAS*). `method="pearson"` and `exclude_zero=False` change that.

```python
res = bf.nbs(ctrl, pd, threshold=3.0, n_perm=5000)     # Network-Based Statistic
res                                                    # <NBSResult t > 3 (both), 7 components; significant at 0.05: 167 edges (p = 0.002)>
bf.plot_group_difference(ctrl.mean(0), pd.mean(0), atlas, mask=res.mask)
bf.brain.plot_brain_edges(res.t * res.mask, atlas, absolute=True, threshold=1e-9)

groups = {"Controls": bf.network_metric(ctrl, atlas, "within"),    # (subjects, networks)
          "Patients": bf.network_metric(pd, atlas, "within")}
bf.plot_group_distributions(groups, atlas, ylabel="Mean within-network FC")
```

![Group distributions per network](docs/images/group_distributions.png)

`nbs` follows Zalesky et al. (2010). Each edge gets a two-sample t statistic. Edges above `threshold` form connected components, and each component's p value is how often a random relabelling of the groups gives a component at least that large. That controls the family-wise error over components. `tail="greater"` or `"less"` tests one direction.

`network_metric` gives one value per network for each subject:
- `"within"` and `"between"`: mean edge weight inside the network, or between it and the other networks.
- `"strength"`, `"degree"`, `"participation"`: the mean over the network's ROIs.

`plot_group_distributions` takes any `{group: (subjects, K)}` values. With two groups, each column gets a permutation test, with Benjamini–Hochberg correction across columns (`bf.bh_adjust` gives the q values).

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

## Atlases

| `Atlas.load(...)` | ROIs | Networks | Source |
|---|---|---|---|
| `"aal116"` | 116 | Sub + Yeo-7 (8) | AAL-116 SPM12, mapped onto Yeo-7 by voxel overlap (below) |
| `"schaefer100"` | 100 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"schaefer200"` | 200 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"schaefer400"` | 400 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"harvardoxford110"` | 110 | Sub + Yeo-7 (8) | Harvard-Oxford cortex (96, lateralized) + 14 deep grey structures, 25% maps, by voxel overlap |
| `"power264"` | 264 | Sub + Yeo-7 (8) | Power et al. (2011) ROIs as 5 mm spheres, by voxel overlap |

All use the same network names (`VS`, `SM`, `dAtt`, `vAtt`, `LM`, `FP`, `DMN`) and colours, so merges, orders and palettes carry over between atlases. Schaefer parcels name their own network (`LH_Vis_1`), so their tables need no mapping; `scripts/build_schaefer.py` writes them from the parcellation's label list and volume, with each parcel's centre of mass (moved inside the parcel when it falls outside) as its coordinate. Rows follow the label codes, which is the ROI order of `NiftiLabelsMasker` time series. Brain views fetch the labels volume through nilearn on first use.

Harvard-Oxford and Power get their networks the same way as AAL (below), with `scripts/build_yeo7_overlap.py`. Harvard-Oxford codes 1–96 are FSL's lateralized cortical labels and 100 + value the subcortical ones (thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens; they win where they overlap cortex), so `bf.brain.atlas_image(atlas)` is the volume to give `NiftiLabelsMasker`. Power ROIs have no volume of their own: brain views draw 5 mm spheres around the published coordinates, and small spheres that lie mostly outside the Yeo mask are placed by the AAL region they fall in (cerebellum, thalamus, striatum → `Sub`; e.g. a lingual-gyrus sphere → `VS`). The `assigned_by` column says which rule placed each sphere.

Any other parcellation works through `Atlas.from_assignment` (above).

### Atlases you build yourself: Brainnetome, HCP-MMP

Some atlases come with terms that keep them out of an MIT package, so brainfig ships the method instead of the table. Download the atlas yourself, under its own terms, and build the same kind of table from its labels volume and a list of `code name` lines (a FreeSurfer-style LUT, CSV or TSV):

```bash
python scripts/build_yeo7_overlap.py volume --volume BN_Atlas_246_1mm.nii.gz --labels BN_Atlas_246_LUT.txt \
    --name Brainnetome-246 --yeo $FREESURFER_HOME/average/Yeo_JNeurophysiol11_MNI152 --out brainnetome246.csv
```

```python
atlas = bf.Atlas.from_table("brainnetome246.csv", volume="BN_Atlas_246_1mm.nii.gz")
```

- **Brainnetome 246** (Fan et al., 2016): `BN_Atlas_246_1mm.nii.gz` and `BN_Atlas_246_LUT.txt` from [atlas.brainnetome.org](https://atlas.brainnetome.org/download.html), after registering; non-commercial use, attribution and share-alike.
- **HCP-MMP 360** (Glasser et al., 2016) is a surface parcellation. Its MNI volume ([Horn, figshare](https://figshare.com/articles/dataset/HCP-MMP1_0_projected_on_MNI2009a_GM_volumetric_in_NIfTI_format/3501911)) is an approximation its author asks to be used with care. If a volume gives both hemispheres the same code, add `--split-hemispheres --out-volume hcpmmp_split.nii.gz`, which splits every label at x = 0 into `L_`/`R_` regions, and pass that volume to `from_table`.

Left/right pairs are found from the names (`L_x`/`R_x`, `x_L`/`x_R`, `Left x`/`Right x`, `lh.x`/`rh.x`) and share a network. The build reproduces the bundled AAL and Harvard-Oxford tables exactly from their volumes. Splitting the unsplit Harvard-Oxford map at x = 0 gives FSL's lateralized networks for all 96 regions. Neither Brainnetome nor HCP-MMP was built here, so check the coverage summary the script prints.

### The AAL-116 network table

`src/brainfig/data/aal116.csv` is built by `scripts/build_aal116_yeo7.py` from voxel overlap between the AAL-116 SPM12 volume (as fetched by `nilearn.datasets.fetch_atlas_aal`) and the Yeo et al. (2011) 7-network MNI152 volume (liberal mask, shipped with FreeSurfer):

- each region gets the Yeo network holding most of its 1 mm voxels; left/right pairs are pooled so both hemispheres agree;
- regions with less than 30% of their voxels in the Yeo cortical mask are `Sub`. Every subcortical, cerebellar, hippocampal and amygdala region has coverage ≤ 0.17 and every cortical region ≥ 0.43, so the cut-off is not sensitive;
- `purity`, `runner_up` and the `frac_*` columns record how clear each assignment is. Twelve cortical regions have purity below 0.5 (e.g. precuneus 0.37 DMN vs 0.31 dAtt), which is a limit of mapping a coarse anatomical atlas onto functional networks.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
```

`scripts/reproduce_brain_fc_sc.py` rebuilds the GM-SSFuse interaction figures from saved coupling matrices and checks the network-level values against the original notebook code. `scripts/demo_xia_style.py` lays out Figs 4 and 9 of Xia et al. (2025) from PPMI connectomes. `scripts/make_readme_figures.py --out docs/images` regenerates the pictures above.

## License

MIT
