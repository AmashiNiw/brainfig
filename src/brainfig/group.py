"""Group comparisons: control / patient / difference panels and edgewise tests."""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .atlas import Atlas
from .layout import Plot, _cell
from .matrix import plot_matrix


def permutation_test(group_a, group_b, n_perm: int = 1000, seed: Optional[int] = 0):
    """Two-sided edgewise permutation test on the difference of group means (b - a).

    ``group_a`` and ``group_b`` are subject stacks of shape ``(n_subjects, N, N)``.
    Returns ``(diff, p)`` with ``p`` from ``(1 + #|perm diff| >= |diff|) / (1 + n_perm)``.
    """
    A = np.asarray(group_a, float)
    B = np.asarray(group_b, float)
    if A.ndim != 3 or B.ndim != 3 or A.shape[1:] != B.shape[1:]:
        raise ValueError("groups must be (n_subjects, N, N) stacks of the same N")
    X = np.concatenate([A, B])
    na = len(A)
    diff = B.mean(0) - A.mean(0)
    rng = np.random.default_rng(seed)
    exceed = np.zeros_like(diff)
    for _ in range(n_perm):
        idx = rng.permutation(len(X))
        d = X[idx[na:]].mean(0) - X[idx[:na]].mean(0)
        exceed += np.abs(d) >= np.abs(diff) - 1e-12
    return diff, (1 + exceed) / (1 + n_perm)


def fdr(p, q: float = 0.05, symmetric: bool = False) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of entries significant at false discovery rate ``q``.

    With ``symmetric`` only the upper triangle of a square matrix is tested and mirrored.
    """
    p = np.asarray(p, float)
    if symmetric:
        iu = np.triu_indices(p.shape[0], 1)
        flat = p[iu]
    else:
        flat = p.ravel()
    m = len(flat)
    o = np.argsort(flat)
    passed = flat[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    sig = np.zeros(m, bool)
    sig[o[:k]] = True
    if symmetric:
        out = np.zeros(p.shape, bool)
        out[iu] = sig
        return out | out.T
    return sig.reshape(p.shape)


def plot_group_difference(W_a, W_b, atlas: Atlas, labels: Sequence[str] = ("Healthy controls", "Patients"),
                          diff_label: Optional[str] = None, normalize: bool = False, mask=None,
                          ax=None, fig=None, cmap: str = "viridis", diff_cmap: str = "RdBu_r",
                          title: Optional[str] = None, xlabel: Optional[str] = None,
                          ylabel: Optional[str] = None, fontsize=None):
    """Three panels: group A, group B on a shared scale, and B - A on a symmetric scale.

    ``normalize`` scales each group matrix to max 1 before differencing. ``mask`` (boolean,
    e.g. from :func:`fdr`) keeps only those entries in the difference panel.

    Draws into ``ax`` (one axes, whose area is split in three, or a sequence of three axes),
    or ``fig`` (a Figure or SubFigure), or a new figure. Returns a :class:`~brainfig.Plot`
    with ``values["diff"]``, the difference as drawn.
    """
    A = atlas.check(W_a).astype(float)
    B = atlas.check(W_b).astype(float)
    if normalize:
        A = A / A.max() if A.max() > 0 else A
        B = B / B.max() if B.max() > 0 else B
    D = B - A
    if mask is not None:
        D = np.where(np.asarray(mask, bool), D, 0.0)
    owner = None
    if ax is not None and not hasattr(ax, "figure"):  # three axes
        axes = list(ax)
        if len(axes) != 3:
            raise ValueError("pass one axes or three")
    elif ax is not None:
        owner, gs = _cell(ax, 1, 3)
        axes = [owner.add_subplot(gs[0, i]) for i in range(3)]
    elif fig is not None:
        axes = list(fig.subplots(1, 3))
    else:
        _, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
        axes = list(axes)
    hi = max(np.abs(A).max(), np.abs(B).max())
    dmax = max(np.abs(D).max(), 1e-12)
    kw = dict(xlabel=xlabel, ylabel=ylabel, fontsize=fontsize)
    parts = [plot_matrix(A, atlas, ax=axes[0], cmap=cmap, vmin=0, vmax=hi, title=labels[0], **kw),
             plot_matrix(B, atlas, ax=axes[1], cmap=cmap, vmin=0, vmax=hi, title=labels[1], **kw),
             plot_matrix(D, atlas, ax=axes[2], cmap=diff_cmap, vmin=-dmax, vmax=dmax, line_color="black",
                         title=diff_label or f"Difference ({labels[1]} − {labels[0]})", **kw)]
    if title:
        (owner or fig or axes[0].figure).suptitle(title)
    return Plot("group_difference", axes[0].figure, axes, [c for p in parts for c in p.colorbars],
                parts[2].artist, {"diff": D, "a": A, "b": B})
