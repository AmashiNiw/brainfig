# Matrices and chords

```python
import brainfig as bf

atlas = bf.Atlas.load("aal116")
bf.plot_matrix(W, atlas, cbar_label="|w_ij|")          # ROI x ROI, grouped by network
bf.plot_network_matrix(W, atlas)                       # network x network, annotated
bf.plot_network_strength(W, atlas)                     # bars per network
bf.plot_chord(W, atlas, top_pct=2)                     # rows (e.g. SC) right, columns (e.g. FC) left
bf.plot_circle_chord(W, atlas, top_pct=2)              # full circle, one connectome
```

![plot_matrix and plot_network_matrix](../images/matrix.png)

A matrix whose size does not match the atlas raises an error. There is no silent fallback partition.

## Every plot works the same way

Every plot takes `ax=`, or makes its own figure, and returns a {class}`~brainfig.Plot`:

```python
p = bf.plot_circle_chord(W, atlas, top_pct=2)
p.fig, p.ax, p.axes          # where it drew
p.colorbar, p.colorbars      # colorbars it added
p.artist                     # main artist: image, ribbon collection, bars, or nilearn display
p["edges"]                   # what it computed: rows, cols, weights of the drawn ribbons
p.save("figures/chord")      # .pdf and .png of the whole figure
```

`p.values` lists what each plot computed. For example:
- `"matrix"` for matrices
- `"edges"` and `"n_edges"` for chords
- `"diff"` for group differences
- `"values"` for brain views

## Chords

```{image} ../images/chord_split.png
:alt: Split chord, rows on the right and columns on the left
:width: 50%
```

{func}`~brainfig.plot_chord` splits the circle: rows on the right, columns on the left. That suits directed or bipartite coupling such as SC → FC.

{func}`~brainfig.plot_circle_chord` puts the networks around one circle with a box per ROI on the inner ring:
- Boxes are filled for ROIs with a drawn connection, or shaded by `node_values`.
- A symmetric matrix draws each connection once.
- With `thumbnails=True` (needs the `brain` extra), each network gets a small brain beside its arc:
  - Cortical networks are shown on the surface, in whichever view (lateral or medial) shows more of the network.
  - Subcortex and cerebellum are shown as voxel surfaces inside a faint brain outline.
  - `thumbnail_views={"DMN": "medial_left"}` overrides the view.

## Your own networks

Any parcellation or network assignment:

```python
atlas = bf.Atlas.from_assignment("yeo8_aal116.npy", ["Sub", "VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN"],
                                 bf.GMSSFUSE_COLORS)
```

Merge or reorder networks. For example, the seven subnetworks of Xia et al. (2025, *Medical Image Analysis*) put dorsal and ventral attention in one network:

```python
xia = (bf.Atlas.load("aal116")
         .merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
         .reorder_networks(["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"]))
bf.plot_circle_chord(edge_importance, xia, node_values=node_importance, thumbnails=True)
```

## Group differences

```python
diff, p = bf.permutation_test(ctrl_stack, pd_stack, n_perm=5000)
bf.plot_group_difference(ctrl_stack.mean(0), pd_stack.mean(0), atlas, mask=bf.fdr(p, symmetric=True))
```

{func}`~brainfig.plot_group_difference` puts both groups on one colour scale and the difference on a symmetric one. `mask=` keeps only significant entries; here it is an injected DMN effect:

Use enough permutations for FDR. The smallest possible p is `1 / (n_perm + 1)`. The Benjamini–Hochberg cut-off for the k-th smallest of m edges is `q * k / m`, which over thousands of edges is far below 0.05.

![Group difference with permutation-test mask](../images/group_difference.png)

For the Network-Based Statistic and per-network distributions, see {doc}`graphs`.
