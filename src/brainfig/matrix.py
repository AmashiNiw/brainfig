"""ROI x ROI and network x network matrix figures."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .atlas import Atlas
from .layout import Plot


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
    from matplotlib.ticker import FuncFormatter

    centres = np.array([(s + e - 1) / 2 for _, s, e in atlas.blocks], float)
    names = [atlas.network_names[k] for k, _, _ in atlas.blocks]
    # Small networks (e.g. 2 ROIs) put labels on top of each other. The locator moves them
    # apart just enough, using the axes size at draw time (after colorbars and layout).
    if which in ("both", "x"):
        ax.xaxis.set_major_locator(_SpreadLocator(centres, atlas.n_rois, fontsize, rotation))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, i, n=names: n[i] if i is not None and i < len(n) else ""))
        for t in ax.get_xticklabels():
            t.set_rotation(rotation)
            t.set_ha("right" if rotation else "center")
        ax.tick_params(axis="x", labelrotation=rotation, **({"labelsize": fontsize} if fontsize else {}))
        if rotation:
            plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
            ax.tick_params(axis="x", pad=2)
    if which in ("both", "y"):
        ax.yaxis.set_major_locator(_SpreadLocator(centres, atlas.n_rois, fontsize, 0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, i, n=names: n[i] if i is not None and i < len(n) else ""))
        if fontsize:
            ax.tick_params(axis="y", labelsize=fontsize)
    ax.tick_params(length=0)


def _label_gap(ax, n: int, fontsize=None) -> float:
    """Data units taken by one line of tick text on a square n x n matrix in ``ax``."""
    from matplotlib.font_manager import FontProperties

    size = FontProperties(size=fontsize if fontsize is not None else plt.rcParams["ytick.labelsize"]).get_size_in_points()
    bb = ax.get_window_extent()
    side = min(bb.width, bb.height) * 72.0 / ax.figure.dpi  # aspect="equal": the shorter side
    return 1.15 * size * n / max(side, 1e-6)


class _SpreadLocator:
    """Tick locator placing network labels at their block centres, spread apart at draw
    time so that neighbouring labels never overlap."""

    def __new__(cls, *args, **kwargs):
        from matplotlib.ticker import Locator

        class _Impl(Locator):
            def __init__(self, centres, n, fontsize, rotation):
                self.centres, self.n, self.fontsize, self.rotation = centres, n, fontsize, rotation

            def __call__(self):
                gap = _label_gap(self.axis.axes, self.n, self.fontsize)
                if self.rotation:  # parallel labels at angle a need 1/sin(a) more room
                    gap /= np.sin(np.radians(self.rotation))
                return _spread(self.centres, gap, -0.5, self.n - 0.5)

            def tick_values(self, vmin, vmax):
                return self()

        return _Impl(*args, **kwargs)


def _spread(pos: np.ndarray, gap: float, lo: float, hi: float) -> np.ndarray:
    """Positions at least ``gap`` apart and as close as possible to ``pos`` (sorted input).

    Left to right, each label starts as its own group; a group that would overlap the one
    before is merged with it, and every group is centred on its members' original positions
    (and kept inside ``[lo, hi]``).
    """
    pos = np.asarray(pos, float)
    if len(pos) < 2 or gap * (len(pos) - 1) > hi - lo:
        return pos
    groups = []  # [start, count, sum of original positions]

    def place(total, count):
        width = gap * (count - 1)
        return min(max(total / count - width / 2, lo), hi - width)

    for p in pos:
        groups.append([place(p, 1), 1, p])
        while len(groups) > 1:
            prev, cur = groups[-2], groups[-1]
            if prev[0] + gap * prev[1] <= cur[0] + 1e-9:
                break
            count, total = prev[1] + cur[1], prev[2] + cur[2]
            groups[-2:] = [[place(total, count), count, total]]
    return np.concatenate([g[0] + gap * np.arange(g[1]) for g in groups])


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
    Returns a :class:`~brainfig.Plot` with ``values["matrix"]``, the matrix as drawn.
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
    if order and strips:
        _color_strips(ax, atlas)
    cbars = [ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)] if colorbar else []
    # after the colorbar, which shrinks the axes, so label spacing uses the final size
    if order and ticks:
        _network_ticks(ax, atlas, fontsize=fontsize)
    elif not ticks:
        ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return Plot("matrix", ax.figure, [ax], cbars, im, {"matrix": W})


def plot_network_matrix(W, atlas: Atlas, ax=None, reduce: str = "mean", precomputed: bool = False,
                        cmap: str = "YlOrRd", vmin=None, vmax=None, annot: bool = True, fmt: str = ".2f",
                        colorbar: bool = True, cbar_label: Optional[str] = None, title: Optional[str] = None,
                        xlabel: Optional[str] = None, ylabel: Optional[str] = None, fontsize=None):
    """Network x network heatmap of ``W`` (or of an already collapsed matrix with ``precomputed``).

    Returns a :class:`~brainfig.Plot` with ``values["matrix"]`` (networks x networks) and
    ``values["networks"]`` (their names).
    """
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
    cbars = [ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)] if colorbar else []
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return Plot("network_matrix", ax.figure, [ax], cbars, im, {"matrix": C, "networks": names})


def plot_network_strength(W, atlas: Atlas, ax=None, axis: int = 1, reduce: str = "sum",
                          fullnames: bool = True, annot: bool = True, title: Optional[str] = None,
                          xlabel: Optional[str] = None):
    """Horizontal bars of per-network strength, coloured by network.

    Returns a :class:`~brainfig.Plot` with ``values["strength"]`` and ``values["networks"]``.
    """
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
    return Plot("network_strength", ax.figure, [ax], [], bars, {"strength": vals, "networks": names})
