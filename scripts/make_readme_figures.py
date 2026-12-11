"""Make the README pictures in docs/images from seeded synthetic connectomes (no real data).

  python scripts/make_readme_figures.py --out docs/images [--nilearn-data DIR]

The brain views need nilearn; it fetches the AAL volume on first use unless --nilearn-data
points at a cached copy.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import brainfig as bf  # noqa: E402

DPI = 110


def synthetic(atlas, rng):
    """Correlation-like FC with network structure and distance decay, a directed SC->FC
    coupling, and two groups whose DMN coupling differs."""
    nets = atlas.networks
    d = np.linalg.norm(atlas.coords[:, None] - atlas.coords[None], axis=2)
    same = nets[:, None] == nets[None]
    fc = 0.15 + 0.35 * same + 0.4 * np.exp(-d / 35) + 0.08 * rng.normal(size=d.shape)
    fc = np.clip((fc + fc.T) / 2, -1, 1)
    np.fill_diagonal(fc, 1)

    u = rng.random((atlas.n_rois, 3))
    coupling = u @ rng.random((3, atlas.n_rois)) * (0.6 + 0.4 * same) + 0.05 * rng.random(d.shape)
    coupling /= coupling.max()

    dmn = atlas.members(list(atlas.network_names).index("DMN"))
    base = 0.5 * fc + 0.2
    controls = base + 0.1 * rng.normal(size=(20,) + d.shape)
    patients = base + 0.1 * rng.normal(size=(20,) + d.shape)
    patients[:, dmn[:, None], dmn[None, :]] -= 0.12
    importance = np.exp(-np.linalg.norm(atlas.coords - [0, -55, 30], axis=1) / 45)  # high near precuneus
    importance += 0.6 * np.exp(-np.linalg.norm(atlas.coords - [0, -85, 5], axis=1) / 25)  # and occipital
    return fc, coupling, controls, patients, importance / importance.max()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs/images")
    p.add_argument("--nilearn-data", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    atlas = bf.Atlas.load("aal116")
    fc, coupling, controls, patients, importance = synthetic(atlas, rng)

    def save(fig, name):
        fig.savefig(os.path.join(a.out, name), dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print("wrote", name)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    bf.plot_matrix(fc, atlas, ax=axes[0], cmap="RdBu_r", center=0, title="plot_matrix", cbar_label="FC")
    bf.plot_network_matrix(fc, atlas, ax=axes[1], title="plot_network_matrix", cbar_label="mean FC")
    save(fig, "matrix.png")

    fig, ax = plt.subplots(figsize=(5, 5.4))
    bf.plot_chord(coupling, atlas, ax=ax, top_pct=1.5, title="plot_chord (SC → FC)")
    save(fig, "chord_split.png")

    xia = (atlas.merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
           .reorder_networks(["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"]))
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    bf.plot_circle_chord(fc - np.eye(116), xia, ax=ax, top_pct=1.5, node_values=importance, thumbnails=True,
                         data_dir=a.nilearn_data, title="plot_circle_chord with thumbnails")
    save(fig, "circle_chord.png")

    diff, pval = bf.permutation_test(controls, patients, n_perm=500, seed=0)
    p = bf.plot_group_difference(controls.mean(0), patients.mean(0), atlas, mask=pval < 0.01,
                                 labels=("Controls", "Patients"), diff_label="Patients − controls (p < 0.01)")
    save(p.fig, "group_difference.png")

    p = bf.brain.plot_brain(importance, atlas, threshold=0.4, vmin=0.4, vmax=1, cmap="YlOrRd",
                            cbar_label="Node importance", title="brain.plot_brain", data_dir=a.nilearn_data)
    save(p.fig, "brain_surface.png")

    fig, ax = bf.panels("AB;CC;DE", venue="ieee", height=9)
    bf.plot_matrix(fc, atlas, ax=ax["A"], cmap="RdBu_r", center=0, title="FC")
    bf.plot_circle_chord(fc - np.eye(116), atlas, ax=ax["B"], top_pct=1, title="Top 1%")
    bf.plot_group_difference(controls.mean(0), patients.mean(0), atlas, ax=ax["C"], fontsize=5,
                             labels=("Controls", "Patients"), diff_label="Patients − controls")
    bf.brain.plot_brain(importance, atlas, ax=ax["D"], threshold=0.4, views=("lateral_left", "medial_left"),
                        cbar_label="importance", data_dir=a.nilearn_data)
    bf.brain.plot_brain_glass(importance, atlas, ax=ax["E"], threshold=0.4, display_mode="lr",
                              data_dir=a.nilearn_data)
    save(fig, "panels.png")

    fig = plt.figure(figsize=(9, 3))
    bf.brain.plot_brain_glass(importance, atlas, fig=fig, threshold=0.4, vmin=0.4, vmax=1,
                              title="brain.plot_brain_glass", data_dir=a.nilearn_data)
    save(fig, "brain_glass.png")


if __name__ == "__main__":
    main()
