# ROI values on the brain

Needs `pip install "brainfig[brain]"` (nilearn).
- The cortical surface is nilearn's bundled fsaverage5.
- Atlas volumes are fetched by nilearn on first use. You can pass `atlas_img=` or `data_dir=` instead.

```python
bf.brain.plot_brain(node_importance, atlas, threshold=0.5, cmap="winter_r",
                    cbar_label="Node importance")                        # lateral + medial, both hemispheres
bf.brain.plot_brain_glass(node_importance, atlas)                        # glass brain: includes subcortex and cerebellum
bf.brain.plot_brain_nodes(node_importance, atlas, threshold=0.5)         # markers at ROI centroids, no volume needed
bf.brain.plot_brain_edges(fc, atlas, top_pct=1, node_values=node_importance)  # strongest edges between centroids
img = bf.brain.paint(node_importance, atlas)                             # NIfTI with each ROI set to its value
```

![Glass brain: includes subcortex and cerebellum](../images/brain_glass.png)

Each surface vertex takes the most frequent ROI sampled between the white and pial surfaces, so region borders stay sharp.
Subcortical and cerebellar ROIs do not reach the cortical surface; use the glass-brain or node view for them.
Brain views take `ax=` like every other plot, or a matplotlib `SubFigure` as `fig=`.

## Edges

{func}`~brainfig.brain.plot_brain_edges` draws the top `top_pct` percent of edges, or those `>= threshold`, with nodes coloured by network.
- `absolute=True` ranks edges by `|W|`, for differences or t values, with a diverging colour scale.
- A directed matrix gets arrows.
- Only ROIs with a drawn edge are shown, unless `all_nodes=True`.

![Strongest edges on a glass brain](../images/brain_edges.png)
