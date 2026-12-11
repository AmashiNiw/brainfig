"""Structure-function (SC-FC) coupling of each ROI, and scatter plots of it.

A ROI's coupling is the correlation between its structural and functional connectivity
profiles: row ``i`` of SC against row ``i`` of FC over the other ROIs, by default Spearman's
rank correlation over the ROIs it has a structural connection to (Baum et al. 2020, PNAS).
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .atlas import Atlas
from .layout import Plot, _cell


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (as scipy.stats.rankdata)."""
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    _, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    r = np.empty(len(x))
    r[o] = (starts + (counts - 1) / 2)[inv]
    return r


def _corr(x, y, method: str) -> float:
    if len(x) < 3:
        return np.nan
    if method == "spearman":
        x, y = _rank(x), _rank(y)
    elif method != "pearson":
        raise ValueError("method must be 'spearman' or 'pearson'")
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / d) if d > 0 else np.nan


def _profile(SC, FC, i, exclude_zero):
    n = SC.shape[-1]
    keep = np.arange(n) != i
    keep &= np.isfinite(SC[i]) & np.isfinite(FC[i])
    if exclude_zero:
        keep &= SC[i] != 0
    return SC[i, keep], FC[i, keep], np.flatnonzero(keep)


def sc_fc_coupling(SC, FC, method: str = "spearman", exclude_zero: bool = True) -> np.ndarray:
    """Per-ROI SC-FC coupling: ``(N,)`` for one subject, ``(S, N)`` for stacks ``(S, N, N)``.

    ``exclude_zero`` leaves out ROIs with no structural connection (SC = 0). ROIs with
    fewer than three connections get NaN. Show the result with :func:`brainfig.brain.plot_brain`
    or, per network, :func:`brainfig.plot_group_distributions`.
    """
    S, F = np.asarray(SC, float), np.asarray(FC, float)
    if S.shape != F.shape or S.ndim not in (2, 3) or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"SC and FC must be matching (N, N) or (S, N, N) arrays: {S.shape}, {F.shape}")
    if S.ndim == 3:
        return np.stack([sc_fc_coupling(s, f, method, exclude_zero) for s, f in zip(S, F)])
    return np.array([_corr(*_profile(S, F, i, exclude_zero)[:2], method) for i in range(S.shape[0])])


def _roi_index(atlas: Atlas, roi) -> int:
    if isinstance(roi, str):
        if roi not in atlas.labels:
            raise KeyError(f"no ROI {roi!r} in {atlas.name}")
        return list(atlas.labels).index(roi)
    return int(roi)


def _fit_line(ax, x, y, color="0.2"):
    if len(x) > 2 and np.ptp(x) > 0:
        a, b = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, a * xs + b, color=color, linewidth=1)


def plot_sc_fc_scatter(SC, FC, atlas: Atlas, rois: Optional[Sequence] = None, ax=None, ncols: int = 4,
                       method: str = "spearman", exclude_zero: bool = True, log_sc: bool = False,
                       fit: bool = True, s: float = 8, xlabel: str = "SC", ylabel: str = "FC",
                       title: Optional[str] = None, fontsize=None):
    """Scatter of structural against functional connectivity.

    With ``rois`` (labels or indices): one panel per ROI showing its SC and FC to every other
    ROI, dots coloured by the other ROI's network, titled with the ROI's coupling. Without:
    one panel of all edges, coloured by network for edges within a network and grey between
    networks. ``log_sc`` plots log10 SC (the correlation is unchanged for Spearman).

    Draws into the area of ``ax`` or a new figure. Returns a :class:`~brainfig.Plot` with
    ``values["r"]`` (one per panel) and ``values["rois"]`` (indices; None for all edges).
    """
    from .connectivity import is_directed

    S, F = atlas.check(SC).astype(float), atlas.check(FC).astype(float)
    small = (fontsize or plt.rcParams["font.size"]) * 0.85
    tx = (lambda x: np.log10(x)) if log_sc else (lambda x: x)
    if rois is None:
        if ax is None:
            _, ax = plt.subplots(figsize=(4, 3.6))
        n = atlas.n_rois
        r_, c_ = np.triu_indices(n, 1) if not (is_directed(S) or is_directed(F)) else np.nonzero(~np.eye(n, dtype=bool))
        x, y = S[r_, c_], F[r_, c_]
        keep = np.isfinite(x) & np.isfinite(y) & ((x != 0) if exclude_zero else True)
        if log_sc:
            keep &= x > 0
        same = atlas.networks[r_] == atlas.networks[c_]
        colors = np.where(same, [atlas.network_colors[k] for k in atlas.networks[r_]], "#BBBBBB")
        o = np.argsort(same[keep], kind="stable")  # within-network edges on top
        art = ax.scatter(tx(x[keep])[o], y[keep][o], s=s * 0.5, c=colors[keep][o], linewidths=0, alpha=0.8)
        if fit:
            _fit_line(ax, tx(x[keep]), y[keep])
        r = _corr(x[keep], y[keep], method)
        ax.set_title(title or f"{'ρ' if method == 'spearman' else 'r'} = {r:.2f}", fontsize=fontsize)
        ax.set_xlabel(("log10 " if log_sc else "") + xlabel)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        return Plot("sc_fc_scatter", ax.figure, [ax], [], art, {"r": np.array([r]), "rois": None})

    idx = [_roi_index(atlas, roi) for roi in rois]
    ncols = min(ncols, len(idx))
    nrows = int(np.ceil(len(idx) / ncols))
    if ax is not None:
        fig, gs = _cell(ax, nrows, ncols)
    else:
        fig = plt.figure(figsize=(2.3 * ncols, 2.1 * nrows + (0.3 if title else 0)), constrained_layout=True)
        gs = fig.add_gridspec(nrows, ncols)
    axes, rs, art = [], [], None
    for j, i in enumerate(idx):
        a = fig.add_subplot(gs[j // ncols, j % ncols])
        x, y, others = _profile(S, F, i, exclude_zero)
        if log_sc:
            pos = x > 0
            x, y, others = x[pos], y[pos], others[pos]
        art = a.scatter(tx(x), y, s=s, c=[atlas.network_colors[k] for k in atlas.networks[others]],
                        linewidths=0, alpha=0.85)
        if fit:
            _fit_line(a, tx(x), y)
        r = _corr(x, y, method)
        rs.append(r)
        a.set_title(f"{atlas.labels[i]} ({'ρ' if method == 'spearman' else 'r'} = {r:.2f})", fontsize=small)
        a.tick_params(labelsize=small)
        a.spines[["top", "right"]].set_visible(False)
        if j // ncols == nrows - 1:
            a.set_xlabel(("log10 " if log_sc else "") + xlabel, fontsize=small)
        if j % ncols == 0:
            a.set_ylabel(ylabel, fontsize=small)
        axes.append(a)
    if title:
        fig.suptitle(title)
    return Plot("sc_fc_scatter", axes[0].figure, axes, [], art, {"r": np.array(rs), "rois": np.array(idx)})
