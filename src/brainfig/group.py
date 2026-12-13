"""Group comparisons: control / patient / difference panels and edgewise tests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .atlas import Atlas
from .layout import Plot, _cell
from .matrix import plot_matrix
from .style import lighten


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


# ---------------------------------------------------------------------- Network-Based Statistic
def _stack(x, what):
    X = np.asarray(x, float)
    if X.ndim != 3 or X.shape[1] != X.shape[2]:
        raise ValueError(f"{what} must be a (n_subjects, N, N) stack, got shape {X.shape}")
    return X


def _t(A, B):
    """Two-sample Student t of mean(B) - mean(A) per column (pooled variance, as the NBS toolbox)."""
    na, nb = len(A), len(B)
    va, vb = A.var(0, ddof=1), B.var(0, ddof=1)
    se = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2) * (1 / na + 1 / nb))
    d = B.mean(0) - A.mean(0)
    return np.divide(d, se, out=np.zeros_like(d), where=se > 0)


def _component_labels(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Connected component of each node in the graph with edges ``rows``-``cols`` (label
    propagation: every node takes the smallest label among its neighbours until stable)."""
    lab = np.arange(n)
    while True:
        new = lab.copy()
        np.minimum.at(new, rows, lab[cols])
        np.minimum.at(new, cols, lab[rows])
        new = new[new]  # jump along chains of labels
        if np.array_equal(new, lab):
            return lab
        lab = new


def _component_sizes(n, rows, cols):
    """Edges per component, keyed by component label, and the label of each edge."""
    if len(rows) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    lab = _component_labels(n, rows, cols)
    edge_lab = lab[rows]
    return np.bincount(edge_lab, minlength=n), edge_lab


@dataclass(eq=False, repr=False)
class NBSResult:
    """Result of :func:`nbs`.

    ``t``
        ``(N, N)`` t statistic of group b - group a
    ``threshold``
        the primary t threshold
    ``components``
        ``[(mask, n_edges, p), ...]`` for each connected component of supra-threshold
        edges, largest first; ``mask`` is an ``(N, N)`` boolean matrix
    ``null``
        largest component size in each permutation
    ``alpha``
        the family-wise error rate used for ``mask``
    """

    t: np.ndarray
    threshold: float
    tail: str
    components: list
    null: np.ndarray
    alpha: float = 0.05

    @property
    def p(self) -> np.ndarray:
        """FWE-corrected p value of each component."""
        return np.array([c[2] for c in self.components])

    @property
    def mask(self) -> np.ndarray:
        """Edges in components with ``p < alpha``."""
        out = np.zeros(self.t.shape, bool)
        for m, _, p in self.components:
            if p < self.alpha:
                out |= m
        return out

    def __repr__(self):
        sig = [(k, p) for _, k, p in self.components if p < self.alpha]
        parts = ", ".join(f"{k} edges (p = {p:.3g})" for k, p in sig) or "none"
        return (f"<NBSResult t > {self.threshold:g} ({self.tail}), {len(self.components)} components; "
                f"significant at {self.alpha:g}: {parts}>")


def nbs(group_a, group_b, threshold: float = 3.0, n_perm: int = 1000, tail: str = "both",
        alpha: float = 0.05, seed: Optional[int] = 0) -> NBSResult:
    """Network-Based Statistic (Zalesky, Fornito and Bullmore 2010) for group b vs group a.

    Each edge gets a two-sample t statistic (b - a). Edges with ``t > threshold``
    (``tail="greater"``), ``t < -threshold`` (``"less"``) or ``|t| > threshold`` (``"both"``)
    form connected components; a component's size is its number of edges. Its p value is the
    share of ``n_perm`` group relabellings whose largest component is at least as large, which
    controls the family-wise error over components. ``group_a`` and ``group_b`` are undirected
    ``(n_subjects, N, N)`` stacks. Returns an :class:`NBSResult`; ``result.mask`` is the
    significant edges, e.g. for ``plot_group_difference(..., mask=result.mask)``.
    """
    from .connectivity import is_directed

    A, B = _stack(group_a, "group_a"), _stack(group_b, "group_b")
    if A.shape[1:] != B.shape[1:]:
        raise ValueError(f"groups have different matrix sizes: {A.shape[1:]} and {B.shape[1:]}")
    if is_directed(A) or is_directed(B):
        raise ValueError("NBS needs undirected (symmetric) matrices")
    if tail not in ("both", "greater", "less"):
        raise ValueError("tail must be 'both', 'greater' or 'less'")
    n = A.shape[1]
    iu = np.triu_indices(n, 1)
    X = np.concatenate([A[:, iu[0], iu[1]], B[:, iu[0], iu[1]]])
    na = len(A)

    def supra(t):
        return np.flatnonzero(t > threshold if tail == "greater" else
                              t < -threshold if tail == "less" else np.abs(t) > threshold)

    t = _t(X[:na], X[na:])
    keep = supra(t)
    sizes, edge_lab = _component_sizes(n, iu[0][keep], iu[1][keep])
    rng = np.random.default_rng(seed)
    null = np.zeros(n_perm, int)
    for i in range(n_perm):
        idx = rng.permutation(len(X))
        k = supra(_t(X[idx[:na]], X[idx[na:]]))
        s, _ = _component_sizes(n, iu[0][k], iu[1][k])
        null[i] = s.max() if len(s) else 0
    T = np.zeros((n, n))
    T[iu] = t
    T = T + T.T
    components = []
    for lab in np.flatnonzero(sizes):
        e = keep[edge_lab == lab]
        m = np.zeros((n, n), bool)
        m[iu[0][e], iu[1][e]] = True
        components.append((m | m.T, int(sizes[lab]), (1 + (null >= sizes[lab]).sum()) / (1 + n_perm)))
    components.sort(key=lambda c: -c[1])
    return NBSResult(T, threshold, tail, components, null, alpha)


# ---------------------------------------------------------------------- distributions
def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (q values), same shape as ``p``."""
    p = np.asarray(p, float)
    flat = p.ravel()
    m = len(flat)
    o = np.argsort(flat)
    q = flat[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out.reshape(p.shape)


def _perm_columns(A, B, n_perm, seed):
    """Two-sided permutation p of mean(B) - mean(A) for each column."""
    X = np.concatenate([A, B])
    na = len(A)
    obs = np.abs(B.mean(0) - A.mean(0))
    rng = np.random.default_rng(seed)
    exceed = np.zeros(X.shape[1])
    for _ in range(n_perm):
        idx = rng.permutation(len(X))
        exceed += np.abs(X[idx[na:]].mean(0) - X[idx[:na]].mean(0)) >= obs - 1e-12
    return (1 + exceed) / (1 + n_perm)


def _stars(q) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


GROUP_COLORS = ("#7F7F7F", "#C0392B", "#2980B9", "#27AE60", "#8E44AD")


def plot_group_distributions(groups: dict, atlas: Optional[Atlas] = None, names: Optional[Sequence[str]] = None,
                             ax=None, kind: str = "box", points: bool = True, colors: Optional[Sequence[str]] = None,
                             stats: bool = True, n_perm: int = 5000, seed: Optional[int] = 0,
                             ylabel: Optional[str] = None, title: Optional[str] = None, legend: bool = True,
                             fontsize=None):
    """Per-subject values of each group side by side, for each network (or other measure).

    ``groups`` maps a group label to its values: ``(n_subjects,)`` for one measure or
    ``(n_subjects, K)`` for K measures, e.g. a network metric from
    :func:`brainfig.network_metric`. With an ``atlas`` and K equal to its number of networks,
    the columns are named and coloured by network; otherwise pass ``names``. ``kind`` is
    ``"box"`` or ``"violin"``; ``points`` adds each subject. With two groups and ``stats``,
    each column gets a two-sided permutation test of the difference in means, corrected
    across columns by Benjamini-Hochberg; stars mark q < 0.05, 0.01, 0.001.

    Returns a :class:`~brainfig.Plot` with ``values["p"]``, ``values["q"]`` (two groups),
    ``values["names"]`` and ``values["means"]`` (groups x K).
    """
    labels = list(groups)
    data = [np.asarray(groups[g], float) for g in labels]
    data = [d[:, None] if d.ndim == 1 else d for d in data]
    K = data[0].shape[1]
    if any(d.ndim != 2 or d.shape[1] != K for d in data):
        raise ValueError("every group needs the same number of measures (columns)")
    net_colors = None
    if names is None:
        if atlas is not None and K == len(atlas.present):
            names = [atlas.network_names[k] for k in atlas.present]
            net_colors = [atlas.network_colors[k] for k in atlas.present]
        else:
            names = [""] if K == 1 else [str(i + 1) for i in range(K)]
    if len(names) != K:
        raise ValueError(f"{len(names)} names for {K} columns")
    colors = list(colors or GROUP_COLORS)[:len(labels)]
    if ax is None:
        _, ax = plt.subplots(figsize=(max(3.0, 0.75 * K * len(labels) + 1.5), 3.6))
    g = len(labels)
    width = 0.8 / g
    rng = np.random.default_rng(0)
    artists = []
    for i, (d, c) in enumerate(zip(data, colors)):
        pos = np.arange(K) + (i - (g - 1) / 2) * width
        cols = [col[np.isfinite(col)] for col in d.T]
        if kind == "violin":
            parts = ax.violinplot(cols, positions=pos, widths=width * 0.9, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(c)
                b.set_edgecolor(c)
                b.set_alpha(0.35)
            ax.hlines([np.median(x) for x in cols], pos - width * 0.25, pos + width * 0.25, color=c, linewidth=1.5)
            artists.append(parts["bodies"][0])
        elif kind == "box":
            bp = ax.boxplot(cols, positions=pos, widths=width * 0.75, patch_artist=True, showfliers=not points,
                            medianprops=dict(color=c, linewidth=1.5), whiskerprops=dict(color=c),
                            capprops=dict(color=c), boxprops=dict(edgecolor=c), flierprops=dict(markeredgecolor=c))
            for b in bp["boxes"]:
                b.set_facecolor(lighten(c, 0.7))
            artists.append(bp["boxes"][0])
        else:
            raise ValueError("kind must be 'box' or 'violin'")
        if points:
            for p_, x in zip(pos, cols):
                ax.scatter(p_ + rng.uniform(-width * 0.18, width * 0.18, len(x)), x, s=6, color=c,
                           alpha=0.7, linewidths=0, zorder=3)
    ax.set_xticks(np.arange(K))
    ax.set_xticklabels(names, fontsize=fontsize)
    if net_colors is not None:
        for t, c in zip(ax.get_xticklabels(), net_colors):
            t.set_color(c if c.upper() not in ("#DCF8A4",) else "#7A9A40")  # limbic is too pale as text
    ax.set_xlim(-0.6, K - 0.4)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if legend and g > 1:
        ax.legend(artists, labels, frameon=False, fontsize=fontsize or "small", loc="best")
    out = {"names": list(names), "means": np.array([np.nanmean(d, 0) for d in data])}
    if stats and g == 2:
        p = _perm_columns(data[0], data[1], n_perm, seed)
        q = bh_adjust(p)
        top = max(np.nanmax(d) for d in data)
        span = top - min(np.nanmin(d) for d in data)
        for k in range(K):
            s = _stars(q[k])
            if s:
                hi = max(np.nanmax(d[:, k]) for d in data)
                ax.text(k, hi + 0.04 * span, s, ha="center", va="bottom", fontsize=fontsize)
        ax.set_ylim(top=max(ax.get_ylim()[1], top + 0.12 * span))
        out.update(p=p, q=q)
    return Plot("group_distributions", ax.figure, [ax], [], artists[0] if artists else None, out)
