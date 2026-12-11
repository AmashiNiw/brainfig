"""ROI x ROI and network x network matrix figures."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .atlas import Atlas


def reorder(W, atlas: Atlas) -> np.ndarray:
    """Permute rows and columns of ``W`` so ROIs are grouped by network."""
    W = atlas.check(W)
    o = atlas.order
    return W[np.ix_(o, o)]


def network_matrix(W, atlas: Atlas, reduce: str = "mean", exclude_diagonal: bool = False) -> np.ndarray:
    """Collapse an ROI x ROI matrix to network x network over the networks present.

    ``reduce`` is ``"mean"``, ``"sum"``, ``"median"`` or ``"absmean"``. With
    ``exclude_diagonal`` the ROI self-entries are left out of the within-network blocks.
    """
    W = atlas.check(W).astype(float)
    if exclude_diagonal:
        W = W.copy()
        np.fill_diagonal(W, np.nan)
    fn = {"mean": np.nanmean, "sum": np.nansum, "median": np.nanmedian,
          "absmean": lambda x: np.nanmean(np.abs(x))}[reduce]
    nets = atlas.present
    C = np.zeros((len(nets), len(nets)))
    for p, a in enumerate(nets):
        for q, b in enumerate(nets):
            C[p, q] = fn(W[np.ix_(atlas.members(a), atlas.members(b))])
    return C


def network_strength(W, atlas: Atlas, axis: int = 1, reduce: str = "sum") -> np.ndarray:
    """Per-network total (or mean) of ``W``: ``axis=1`` sums rows (out-strength of row ROIs)."""
    W = atlas.check(W).astype(float)
    per_roi = W.sum(axis=axis)
    fn = np.sum if reduce == "sum" else np.mean
    return np.array([fn(per_roi[atlas.members(k)]) for k in atlas.present])


def _network_ticks(ax, atlas: Atlas, which: str = "both", fontsize=None, rotation: float = 45):
    centres = [(s + e - 1) / 2 for _, s, e in atlas.blocks]
    names = [atlas.network_names[k] for k, _, _ in atlas.blocks]
    if which in ("both", "x"):
        ax.set_xticks(centres)
        ax.set_xticklabels(names, rotation=rotation, ha="right" if rotation else "center", fontsize=fontsize)
    if which in ("both", "y"):
        ax.set_yticks(centres)
        ax.set_yticklabels(names, fontsize=fontsize)
    ax.tick_params(length=0)


def _color_strips(ax, atlas: Atlas, width: float = 0.025):
    """Coloured network bars along the left and top edges of an ordered matrix."""
    n = atlas.n_rois
    for k, s, e in atlas.blocks:
        c = atlas.network_colors[k]
        ax.add_patch(plt.Rectangle((-0.5 - width * n, s - 0.5), width * n, e - s, color=c,
                                   clip_on=False, transform=ax.transData, linewidth=0))
        ax.add_patch(plt.Rectangle((s - 0.5, -0.5 - width * n), e - s, width * n, color=c,
                                   clip_on=False, transform=ax.transData, linewidth=0))


def plot_matrix(W, atlas: Atlas, ax=None, cmap: str = "viridis", vmin=None, vmax=None,
                center: Optional[float] = None, order: bool = True, lines: bool = True,
                line_color: Optional[str] = None, ticks: bool = True, strips: bool = False,
                colorbar: bool = True, cbar_label: Optional[str] = None, title: Optional[str] = None,
                xlabel: Optional[str] = None, ylabel: Optional[str] = None, fontsize=None):
    """Plot an ROI x ROI matrix grouped by network, with network boundaries and labels.

    ``center`` (e.g. ``0`` for differences) gives a diverging scale around that value.
    Returns the ``AxesImage``.
    """
    W = reorder(W, atlas) if order else atlas.check(W)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    norm = None
    if center is not None:
        lo = np.nanmin(W) if vmin is None else vmin
        hi = np.nanmax(W) if vmax is None else vmax
        m = max(abs(lo - center), abs(hi - center), 1e-12)
        norm = TwoSlopeNorm(vcenter=center, vmin=center - m, vmax=center + m)
        vmin = vmax = None
    im = ax.imshow(W, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, aspect="equal", interpolation="nearest")
    if order and lines:
        lc = line_color or ("black" if center is not None else "white")
        for _, _, e in atlas.blocks[:-1]:
            ax.axhline(e - 0.5, color=lc, linewidth=0.6, alpha=0.7)
            ax.axvline(e - 0.5, color=lc, linewidth=0.6, alpha=0.7)
    if order and ticks:
        _network_ticks(ax, atlas, fontsize=fontsize)
    elif not ticks:
        ax.set_xticks([]); ax.set_yticks([])
    if order and strips:
        _color_strips(ax, atlas)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return im


def plot_network_matrix(W, atlas: Atlas, ax=None, reduce: str = "mean", precomputed: bool = False,
                        cmap: str = "YlOrRd", vmin=None, vmax=None, annot: bool = True, fmt: str = ".2f",
                        colorbar: bool = True, cbar_label: Optional[str] = None, title: Optional[str] = None,
                        xlabel: Optional[str] = None, ylabel: Optional[str] = None, fontsize=None):
    """Network x network heatmap of ``W`` (or of an already collapsed matrix with ``precomputed``)."""
    C = np.asarray(W, float) if precomputed else network_matrix(W, atlas, reduce=reduce)
    names = [atlas.network_names[k] for k in atlas.present]
    if C.shape != (len(names), len(names)):
        raise ValueError(f"network matrix of shape {C.shape} does not match {len(names)} networks")
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(C, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=fontsize)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=fontsize)
    ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if annot:
        size = (fontsize or plt.rcParams["font.size"]) * 0.85
        lo, hi = im.norm.vmin, im.norm.vmax
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                dark = (C[i, j] - lo) / max(hi - lo, 1e-12) > 0.6
                ax.text(j, i, format(C[i, j], fmt), ha="center", va="center",
                        color="white" if dark else "black", fontsize=size)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return im


def plot_network_strength(W, atlas: Atlas, ax=None, axis: int = 1, reduce: str = "sum",
                          fullnames: bool = True, annot: bool = True, title: Optional[str] = None,
                          xlabel: Optional[str] = None):
    """Horizontal bars of per-network strength, coloured by network."""
    vals = network_strength(W, atlas, axis=axis, reduce=reduce)
    names_src = atlas.network_fullnames if (fullnames and atlas.network_fullnames) else atlas.network_names
    names = [names_src[k] for k in atlas.present]
    colors = [atlas.network_colors[k] for k in atlas.present]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.barh(names, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    if annot:
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:.2f}", va="center",
                    fontsize="small")
    ax.set_xlabel(xlabel or ("Total strength" if reduce == "sum" else "Mean strength"))
    if title:
        ax.set_title(title)
    return bars
