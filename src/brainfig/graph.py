"""Node degree, hubs and per-network graph metrics of undirected connectomes.

Metrics are taken on a thresholded graph: the strongest ``density`` share of possible edges,
or the edges with weight ``>= value``, or (neither given) all positive edges. The diagonal
and negative weights are dropped. Network membership comes from the atlas, so participation
and within-module degree use the atlas networks as modules (Guimera and Amaral 2005).
"""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .atlas import Atlas
from .layout import Plot


def threshold(W, density: Optional[float] = None, value: Optional[float] = None) -> np.ndarray:
    """``W`` with only the kept edges (see the module docstring); the rest set to 0."""
    from .connectivity import is_directed

    W = np.array(W, float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"need a square matrix, got shape {W.shape}")
    if is_directed(W):
        raise ValueError("graph metrics here are for undirected matrices; symmetrize first, "
                         "e.g. (W + W.T) / 2")
    W[~np.isfinite(W)] = 0
    np.fill_diagonal(W, 0)
    if density is not None:
        if not 0 < density <= 1:
            raise ValueError("density must be in (0, 1]")
        iu = np.triu_indices(len(W), 1)
        vals = W[iu]
        k = int(round(density * len(vals)))
        keep = np.zeros(len(vals), bool)
        keep[np.argsort(-vals, kind="stable")[:k]] = True
        keep &= vals > 0
        out = np.zeros_like(W)
        out[iu[0][keep], iu[1][keep]] = vals[keep]
        return out + out.T
    cut = 0.0 if value is None else value
    return np.where((W >= cut) & (W > 0), W, 0.0)


def degree(W, density: Optional[float] = None, value: Optional[float] = None,
           weighted: bool = False) -> np.ndarray:
    """Number of kept edges of each ROI (or, ``weighted``, the sum of their weights: strength)."""
    A = threshold(W, density, value)
    return A.sum(1) if weighted else (A > 0).sum(1).astype(float)


def _module_degrees(A, atlas: Atlas):
    """``(N, n_networks)``: each ROI's degree into each network."""
    M = np.zeros((atlas.n_rois, len(atlas.network_names)))
    M[np.arange(atlas.n_rois), atlas.networks] = 1
    return A @ M


def participation(W, atlas: Atlas, density: Optional[float] = None, value: Optional[float] = None,
                  weighted: bool = True) -> np.ndarray:
    """Participation coefficient ``1 - sum_s (k_is / k_i)^2`` over atlas networks ``s``.

    Near 0: a ROI's edges stay in its own network; higher: they spread across networks.
    ROIs without edges get 0.
    """
    A = threshold(atlas.check(W), density, value)
    A = A if weighted else (A > 0).astype(float)
    K = _module_degrees(A, atlas)
    k = K.sum(1)
    share = np.divide(K, k[:, None], out=np.zeros_like(K), where=k[:, None] > 0)
    return np.where(k > 0, 1 - (share ** 2).sum(1), 0.0)


def within_module_z(W, atlas: Atlas, density: Optional[float] = None, value: Optional[float] = None,
                    weighted: bool = True) -> np.ndarray:
    """Within-module degree z-score: a ROI's degree inside its own network, as a z-score
    among that network's ROIs (0 where the network's degrees do not vary)."""
    A = threshold(atlas.check(W), density, value)
    A = A if weighted else (A > 0).astype(float)
    own = _module_degrees(A, atlas)[np.arange(atlas.n_rois), atlas.networks]
    z = np.zeros(atlas.n_rois)
    for k in atlas.present:
        m = atlas.members(k)
        sd = own[m].std()
        if sd > 0:
            z[m] = (own[m] - own[m].mean()) / sd
    return z


METRICS = ("within", "between", "strength", "degree", "participation")


def network_metric(W, atlas: Atlas, metric: str = "within", density: Optional[float] = None,
                   value: Optional[float] = None) -> np.ndarray:
    """A per-network value for one matrix ``(N, N)`` -> ``(K,)``, or for each subject of a
    stack ``(S, N, N)`` -> ``(S, K)``, with K the atlas networks present (in atlas order).

    ``"within"``: mean edge weight inside the network; ``"between"``: mean weight of its edges
    to all other networks; ``"strength"``, ``"degree"``, ``"participation"``: mean over the
    network's ROIs of node strength, degree or participation coefficient on the thresholded
    graph. Feed a stack per group to :func:`brainfig.plot_group_distributions`.
    """
    X = np.asarray(W, float)
    if X.ndim == 3:
        return np.stack([network_metric(x, atlas, metric, density, value) for x in X])
    X = atlas.check(X)
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    nets = atlas.networks
    out = []
    if metric in ("within", "between"):
        off = ~np.eye(atlas.n_rois, dtype=bool)
        for k in atlas.present:
            m = nets == k
            sel = (m[:, None] & m[None]) if metric == "within" else (m[:, None] & ~m[None]) | (~m[:, None] & m[None])
            vals = X[sel & off]
            out.append(np.nanmean(vals) if vals.size else np.nan)
        return np.array(out)
    node = (degree(X, density, value, weighted=True) if metric == "strength" else
            degree(X, density, value) if metric == "degree" else
            participation(X, atlas, density, value))
    return np.array([node[nets == k].mean() for k in atlas.present])


def _bars_by_network(ax, values, atlas: Atlas):
    o = atlas.order
    colors = [atlas.network_colors[k] for k in atlas.networks[o]]
    bars = ax.bar(np.arange(atlas.n_rois), values[o], width=0.85, color=colors, linewidth=0)
    for _, _, e in atlas.blocks[:-1]:
        ax.axvline(e - 0.5, color="0.85", linewidth=0.6, zorder=0)
    return bars


def plot_degree(W, atlas: Atlas, ax=None, density: Optional[float] = 0.1, value: Optional[float] = None,
                weighted: bool = False, hub_sd: Optional[float] = 1.0, label_hubs: int = 10,
                ylabel: Optional[str] = None, title: Optional[str] = None, fontsize=None):
    """Degree of every ROI as bars, grouped and coloured by network, with hubs marked.

    ``W`` is a matrix (degree taken at ``density`` / ``value``; ``weighted`` for strength) or
    already one value per ROI, e.g. a group's mean degree. Hubs are ROIs above
    ``mean + hub_sd * SD`` (dashed line; ``hub_sd=None`` for none); the ``label_hubs``
    highest are named. Returns a :class:`~brainfig.Plot` with ``values["degree"]`` (atlas
    ROI order, not plot order) and ``values["hubs"]`` (ROI indices, highest first).
    """
    from .matrix import _network_ticks, _spread

    v = np.asarray(W, float)
    if v.ndim == 2:
        v = degree(atlas.check(v), density, value, weighted)
    if v.shape != (atlas.n_rois,):
        raise ValueError(f"need an {atlas.n_rois} x {atlas.n_rois} matrix or {atlas.n_rois} values, got {v.shape}")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 2.8))
    bars = _bars_by_network(ax, v, atlas)
    hubs = np.array([], int)
    if hub_sd is not None:
        cut = np.nanmean(v) + hub_sd * np.nanstd(v)
        ax.axhline(cut, color="0.3", linestyle="--", linewidth=0.8)
        hubs = np.flatnonzero(v > cut)
        hubs = hubs[np.argsort(-v[hubs], kind="stable")]
    ax.set_xlim(-0.6, atlas.n_rois - 0.4)
    top = np.nanmax(v)
    named = hubs[:label_hubs]
    ax.set_ylim(top=top * (1.45 if len(named) else 1.05))
    if len(named):  # names in a row above the bars, spread apart, with leader lines
        size = (fontsize or plt.rcParams["font.size"]) * 0.7
        x = np.argsort(atlas.order)[named]  # plot position of each named ROI
        o = np.argsort(x)
        width_pt = ax.get_window_extent().width * 72 / ax.figure.dpi
        gap = 1.25 * size * atlas.n_rois / max(width_pt, 1e-6)
        lx = _spread(x[o], gap, -0.5, atlas.n_rois - 0.5)
        base = top * 1.08
        for r, x0, x1 in zip(named[o], x[o], lx):
            ax.plot([x0, x0, x1], [v[r] + 0.01 * top, base - 0.03 * top, base], color="0.5", linewidth=0.4)
            ax.text(x1, base, atlas.labels[r], rotation=90, ha="center", va="bottom", fontsize=size)
    ax.spines[["top", "right"]].set_visible(False)
    _network_ticks(ax, atlas, which="x", fontsize=fontsize)
    ax.tick_params(axis="y", length=3)
    ax.set_ylabel(ylabel or ("Strength" if weighted else "Degree"))
    if title:
        ax.set_title(title)
    return Plot("degree", ax.figure, [ax], [], bars, {"degree": v, "hubs": hubs})


def plot_hubs(W, atlas: Atlas, ax=None, density: Optional[float] = 0.1, value: Optional[float] = None,
              weighted: bool = True, z_hub: float = 2.5, p_connector: float = 0.3, label: int = 10,
              legend: bool = False, title: Optional[str] = None, fontsize=None):
    """Hub roles (Guimera and Amaral 2005): participation coefficient against within-module
    degree z-score, one dot per ROI coloured by network and sized by degree.

    ROIs with ``z >= z_hub`` are hubs: provincial below ``p_connector``, connector hubs
    above (Guimera and Amaral use 2.5 and 0.3; brain studies often use a lower ``z_hub``).
    The ``label`` hubs with the highest z are named (0 for none).
    Returns a :class:`~brainfig.Plot` with ``values["participation"]``, ``values["within_z"]``,
    ``values["hubs"]``, ``values["connector_hubs"]`` and ``values["provincial_hubs"]``.
    """
    from .matrix import _spread

    W = atlas.check(W)
    P = participation(W, atlas, density, value, weighted)
    Z = within_module_z(W, atlas, density, value, weighted)
    k = degree(W, density, value)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.4, 3.6))
    colors = [atlas.network_colors[n] for n in atlas.networks]
    size = 8 + 40 * (k / k.max() if k.max() > 0 else 0)
    sc = ax.scatter(P, Z, s=size, c=colors, edgecolors="0.25", linewidths=0.3, zorder=3)
    ax.axhline(z_hub, color="0.4", linestyle="--", linewidth=0.8)
    ax.plot([p_connector, p_connector], [z_hub, max(Z.max(), z_hub) + 0.5], color="0.4", linestyle="--",
            linewidth=0.8)
    hubs = np.flatnonzero(Z >= z_hub)
    small = (fontsize or plt.rcParams["font.size"]) * 0.7
    top = max(Z.max(), z_hub) + 0.9  # room for the region names
    ax.set_ylim(min(Z.min(), 0) - 0.3, top)
    ax.set_xlim(-0.02, max(P.max(), p_connector) + 0.08)
    lo, hi = ax.get_ylim()
    # 1.6 lines: the axes usually shrink once a layout engine runs
    line = 1.6 * small * (hi - lo) / max(ax.get_window_extent().height * 72 / ax.figure.dpi, 1e-6)
    ax.text(p_connector, hi, "provincial ", ha="right", va="top", fontsize=small, color="0.4")
    ax.text(p_connector, hi, " connector", ha="left", va="top", fontsize=small, color="0.4")
    named = hubs[np.argsort(-Z[hubs], kind="stable")][:int(label)]
    x0, x1 = ax.get_xlim()
    dx = 0.03 * (x1 - x0)
    o = named[np.argsort(Z[named])]
    for r, y in zip(o, _spread(Z[o], line, lo, hi - 1.5 * line)):  # one name per height: no overlaps
        side = P[r] <= (x0 + x1) / 2  # on the side with more room
        ax.annotate(atlas.labels[r], (P[r], Z[r]), xytext=(P[r] + (dx if side else -dx), y), fontsize=small,
                    va="center", ha="left" if side else "right",
                    arrowprops=dict(arrowstyle="-", color="0.6", linewidth=0.4, shrinkA=0, shrinkB=2))
    ax.set_xlabel("Participation coefficient")
    ax.set_ylabel("Within-network degree (z)")
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", linestyle="", color=atlas.network_colors[n],
                          label=atlas.network_names[n]) for n in atlas.present]
        ax.legend(handles=handles, frameon=False, fontsize=small, loc="center left", bbox_to_anchor=(1, 0.5))
    if title:
        ax.set_title(title)
    return Plot("hubs", ax.figure, [ax], [], sc,
                {"participation": P, "within_z": Z, "hubs": hubs,
                 "connector_hubs": hubs[P[hubs] > p_connector], "provincial_hubs": hubs[P[hubs] <= p_connector]})
