# Interactive figures in Jupyter

`pip install "brainfig[interactive]"` adds controls next to each figure. Change networks (reorder, or merge with `Att=dAtt+vAtt`), palette, top-%, colour limits, thresholds, views and size; **Save** writes the figure, and **Show code** prints brainfig code that rebuilds exactly the figure on screen (the tests check this pixel for pixel).

```python
from brainfig import interactive as bfi

bfi.chord(W, atlas, node_values=importance)        # circle or split, thumbnails, labels
bfi.matrix(W, atlas)                               # ROI or network level
bfi.brain(values, atlas, data_dir="~/nilearn_data") # views, threshold, surface
bfi.group(W_ctrl, W_pd, atlas, p=pvalues)          # mask by p or FDR
```

[`examples/interactive.ipynb`](https://github.com/AmashiNiw/brainfig/blob/main/examples/interactive.ipynb) runs all four on synthetic data.
