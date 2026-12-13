# Paper figures

## One figure, many panels

{func}`~brainfig.panels` lays out a figure at a venue's column width with (a), (b), … labels.
Plots that draw several panels (group differences, brain views, glass brains) fill the area of the `ax` they are given, so any plot fits any panel:

```python
fig, ax = bf.panels("AB;CC;DE", venue="ieee", height=9)    # IEEE double column
bf.plot_matrix(fc, atlas, ax=ax["A"], cmap="RdBu_r", center=0, title="FC")
bf.plot_circle_chord(fc, atlas, ax=ax["B"], top_pct=1, title="Top 1%")
bf.plot_group_difference(ctrl, pat, atlas, ax=ax["C"], fontsize=5)
bf.brain.plot_brain(importance, atlas, ax=ax["D"], views=("lateral_left", "medial_left"))
bf.brain.plot_brain_glass(importance, atlas, ax=ax["E"], display_mode="lr")
bf.savefig(fig, "figures/fig3")
```

```{image} ../images/panels.png
:alt: Five-panel figure made with bf.panels
:width: 85%
```

{func}`~brainfig.label_panels` adds the same labels to axes you made yourself.

## Sizes, fonts and saving

```python
with bf.paper("lncs"):                                 # MICCAI-sized fonts, Type 42 PDF fonts
    fig, ax = plt.subplots(figsize=bf.figsize("lncs", aspect=0.5))
    ...
    bf.savefig(fig, "figures/fig2_coupling")           # writes .pdf and .png
```

Venues and their text widths:

| Venue | Single column (in) | Double column (in) | Font (pt) |
|---|---|---|---|
| `"lncs"` (MICCAI, Springer) | 4.8 | 4.8 | 8 |
| `"ieee"` (TMI, JBHI, TCBB, ICASSP) | 3.5 | 7.16 | 8 |
| `"elsevier"` | 3.54 | 7.48 | 8 |
| `"neurips"` | 5.5 | 5.5 | 9 |
| `"thesis"` | 6.0 | 6.0 | 10 |

{func}`~brainfig.shared_limits` gives several matrices one colour range. {func}`~brainfig.lighten` blends a colour towards white.
