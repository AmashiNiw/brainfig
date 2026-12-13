# brainfig

Atlas-aware figures for brain connectivity and cross-modal coupling (SC↔FC, group differences).
The network ordering, boundaries, labels and colours come from the atlas instead of being re-coded in every notebook.

```{image} images/circle_chord.png
:alt: Full-circle chord with network thumbnails
:width: 45%
```
```{image} images/brain_surface.png
:alt: ROI values on the cortical surface
:width: 52%
```

## Install

```bash
pip install "brainfig[brain,mat] @ git+https://github.com/AmashiNiw/brainfig"
```

The core needs only numpy and matplotlib. The extras add:
- `brain`: nilearn and nibabel, for the brain views
- `mat`: scipy, for MATLAB files
- `interactive`: ipywidgets, for Jupyter controls

## Quick start

```python
import brainfig as bf

atlas = bf.Atlas.load("aal116")         # AAL-116 with Yeo-7 networks + Sub (subcortex, cerebellum)
fc = bf.load_matrix("sub-01_AAL116_correlation_matrix.mat", atlas)

bf.plot_matrix(fc, atlas, cmap="RdBu_r", center=0)      # ROI x ROI, grouped by network
bf.plot_network_matrix(fc, atlas)                       # network x network
bf.plot_circle_chord(fc, atlas, top_pct=2)              # strongest connections
bf.brain.plot_brain_edges(fc, atlas, top_pct=1)         # the same on a glass brain
```

No data at hand? {func}`brainfig.datasets.synthetic` gives seeded synthetic connectomes, which every example in the {doc}`gallery <auto_examples/index>` uses.

```{toctree}
:maxdepth: 2
:caption: Guide

guide/plots
guide/figures
guide/loading
guide/brain
guide/graphs
guide/atlases
guide/interactive
```

```{toctree}
:maxdepth: 1
:caption: Reference

auto_examples/index
api
development
```
