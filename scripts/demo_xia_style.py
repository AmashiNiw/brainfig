"""Figures in the layout of Xia et al. (2025, Medical Image Analysis), Figs 4 and 9, made with brainfig.

The values are stand-ins computed from PPMI connectomes (group differences between PD and
controls), not GNNExplainer outputs, which were not available.

  python demo_xia_style.py --fc ~/brain-fc-sc/dataset_FC --sc ~/brain-fc-sc/dataset_SC \
      --coupling ~/brain-fc-sc/res/interaction_analysis_PPMI \
      --nilearn-data ~/.cache/ppmi_loni_fc/nilearn_data --out out/
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import brainfig as bf  # noqa: E402

# Seven networks of the paper (dorsal + ventral attention merged) and colours close to its figures
ORDER = ["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"]
COLORS = ["#C0272D", "#C9474B", "#E8686B", "#F1E27A", "#F6C915", "#F39C1F", "#7F6A18"]


def xia_atlas():
    a = bf.Atlas.load("aal116").merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
    a = a.reorder_networks(ORDER)
    return a.with_networks(a.networks, a.network_names, COLORS)


def unit(v):
    v = np.asarray(v, float)
    return (v - v.min()) / (v.max() - v.min())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fc", required=True)
    p.add_argument("--sc", required=True)
    p.add_argument("--coupling", required=True)
    p.add_argument("--nilearn-data", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    atlas = xia_atlas()
    print(atlas)

    def group_diff(root):
        nc = np.load(os.path.join(root, "Control", "X.npy"))
        pd = np.load(os.path.join(root, "Disease", "X.npy"))
        d = np.abs(pd.mean(0) - nc.mean(0))
        np.fill_diagonal(d, 0)
        return d

    dfc, dsc = group_diff(a.fc), group_diff(a.sc)
    kw = dict(atlas_img=None, data_dir=a.nilearn_data)

    # Fig 4 layout: salient regions (top) and salient connections (bottom) for FC and SC
    fig = plt.figure(figsize=(12, 10.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.75, 1.1])
    fig.suptitle("Parkinson's Disease (demo: |PD − NC| group differences, PPMI)", fontweight="bold", y=1.03)
    left, right = top.subfigures(1, 2)
    bf.brain.plot_brain(unit(dfc.sum(1)), atlas, fig=left, threshold=0.5, vmin=0.5, vmax=1, cmap="winter_r",
                        cbar_label="Node importance", title="(a) Salient regions of FC", **kw)
    bf.brain.plot_brain(unit(dsc.sum(1)), atlas, fig=right, threshold=0.5, vmin=0.5, vmax=1, cmap="winter_r",
                        cbar_label="Node importance", title="(b) Salient regions of SC", **kw)
    axes = bottom.subplots(1, 2)
    bf.plot_circle_chord(dfc, atlas, ax=axes[0], top_pct=2, title="(c) Salient connections of FC",
                         thumbnails=True, data_dir=a.nilearn_data)
    bf.plot_circle_chord(dsc, atlas, ax=axes[1], top_pct=2, title="(d) Salient connections of SC",
                         thumbnails=True, data_dir=a.nilearn_data)
    full = [f"{n} - {f.lower()}" for n, f in zip(atlas.network_names, atlas.network_fullnames)]
    bottom.text(0.5, 0.02, ";   ".join(full), ha="center", fontsize=9, style="italic")
    bf.savefig(fig, os.path.join(a.out, "xia_fig4_style"), formats=("png", "pdf"), dpi=200)

    # Fig 9 layout: per-ROI difference in SC->FC coupling between NC and PD
    wc = np.load(os.path.join(a.coupling, "W_ctrl_PD.npy"))
    wp = np.load(os.path.join(a.coupling, "W_patient_PD.npy"))
    roi_diff = np.abs(wp - wc).mean(1)
    fig = plt.figure(figsize=(14, 4.6))
    l, r = fig.subfigures(1, 2, width_ratios=[1, 1.5])
    bf.brain.plot_brain(roi_diff, atlas, fig=l, cmap="YlOrRd", vmin=0, cbar_label="Difference in coupling",
                        title="(a) Difference in SC–FC coupling, NC vs PD", **kw)
    ax = r.subplots()
    ax.set_axis_off()
    bf.brain.plot_brain_glass(roi_diff, atlas, axes=ax, figure=r, cmap="YlOrRd", vmin=0,
                              title="(b) same, glass brain (incl. subcortex/cerebellum)", data_dir=a.nilearn_data)
    bf.savefig(fig, os.path.join(a.out, "xia_fig9_style"), formats=("png", "pdf"), dpi=200)

    # Node markers need no volume at all
    disp = bf.brain.plot_brain_nodes(unit(dfc.sum(1)), atlas, threshold=0.5, title="FC node importance (markers)")
    disp.savefig(os.path.join(a.out, "xia_nodes.png"), dpi=150)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
