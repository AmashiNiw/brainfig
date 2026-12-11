"""Split chord diagram for directed or bipartite ROI x ROI coupling (e.g. SC -> FC)."""
from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

from .atlas import Atlas
from .connectivity import is_directed
from .layout import Plot
from .style import lighten


def top_edges(W, top_pct: Optional[float] = 5.0, threshold: Optional[float] = None,
              max_edges: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, columns and weights of the strongest entries, sorted by decreasing weight.

    Keeps entries ``>= threshold`` if given, else the top ``top_pct`` percent of all entries.
    """
    W = np.asarray(W, float)
    if threshold is None:
        threshold = np.percentile(W, 100 - top_pct)
    r, c = np.nonzero(W >= threshold)
    w = W[r, c]
    o = np.argsort(-w, kind="stable")
    if max_edges is not None:
        o = o[:max_edges]
    return r[o], c[o], w[o]


def _side_angles(atlas: Atlas, start: float, sweep: float, pad: float):
    """Angles for each ROI and network span on one side; ``sweep`` is signed (degrees)."""
    blocks = atlas.blocks
    usable = abs(sweep) - pad * (len(blocks) - 1)
    sign = np.sign(sweep)
    roi_theta = np.zeros(atlas.n_rois)
    spans, a = [], start
    for k, _, _ in blocks:
        members = atlas.members(k)
        span = usable * len(members) / atlas.n_rois
        for r, roi in enumerate(members):
            roi_theta[roi] = a + sign * span * (r + 0.5) / len(members)
        spans.append((k, a, a + sign * span))
        a += sign * (span + pad)
    return roi_theta, spans


def _band(ax, t0, t1, r0, r1, color, zorder=3):
    ts = np.radians(np.linspace(t0, t1, 64))
    x = np.concatenate([r1 * np.cos(ts), r0 * np.cos(ts[::-1])])
    y = np.concatenate([r1 * np.sin(ts), r0 * np.sin(ts[::-1])])
    ax.fill(x, y, color=color, linewidth=0, zorder=zorder)


def plot_chord(W, atlas: Atlas, ax=None, top_pct: Optional[float] = 5.0, threshold: Optional[float] = None,
               max_edges: Optional[int] = None, row_label: str = "Structure", col_label: str = "Function",
               ribbon_color: str = "#A0A0A0", ribbon_alpha: Tuple[float, float] = (0.2, 0.7),
               ribbon_width: Tuple[float, float] = (0.3, 1.2), gap_deg: float = 6.0, pad_deg: float = 3.0,
               arc_width: float = 0.12, lighten_cols: float = 0.35, roi_ticks: bool = True,
               network_labels: bool = True, legend: bool = False, title: Optional[str] = None,
               fontsize: Optional[float] = None):
    """Chord diagram with row ROIs on the right half and column ROIs on the left half.

    ``W[i, j]`` is the coupling from row ROI ``i`` (e.g. a structural region) to column ROI
    ``j`` (e.g. a functional region). Both halves list networks from top to bottom in atlas
    order. ``ribbon_color`` is a colour, or ``"network"`` to colour ribbons by the row ROI's
    network. Returns a :class:`~brainfig.Plot`; ``values["edges"]`` holds the drawn
    ``(rows, cols, weights)``, strongest first, and ``values["n_edges"]`` their number.
    """
    W = atlas.check(W).astype(float)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5.4))
    ax.set_aspect("equal")
    ax.axis("off")
    lim = 1.42
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim - 0.12, lim)

    half = 180.0 - gap_deg
    col_theta, col_spans = _side_angles(atlas, 90 + gap_deg / 2, half, pad_deg)   # left, top -> bottom
    row_theta, row_spans = _side_angles(atlas, 90 - gap_deg / 2, -half, pad_deg)  # right, top -> bottom

    r_in, r_out = 1.0, 1.0 + arc_width
    for spans, thetas, light in ((col_spans, col_theta, lighten_cols), (row_spans, row_theta, 0.0)):
        for k, t0, t1 in spans:
            color = lighten(atlas.network_colors[k], light) if light else atlas.network_colors[k]
            _band(ax, t0, t1, r_in, r_out, color)
            if roi_ticks:
                members = atlas.members(k)
                step = (t1 - t0) / len(members)
                for m in range(1, len(members)):
                    t = np.radians(t0 + m * step)
                    ax.plot([r_in * np.cos(t), r_out * np.cos(t)], [r_in * np.sin(t), r_out * np.sin(t)],
                            color="white", linewidth=0.4, alpha=0.6, zorder=4)
            if network_labels:
                name = atlas.network_names[k]
                tc = (t0 + t1) / 2
                c, s = np.cos(np.radians(tc)), np.sin(np.radians(tc))
                if abs(t1 - t0) >= 4.0 * len(name):  # wide arc: text runs along the arc
                    rot = (tc - 90 + 90) % 180 - 90
                    ax.text(1.22 * c, 1.22 * s, name, ha="center", va="center", rotation=rot,
                            rotation_mode="anchor", fontsize=fontsize, fontweight="bold", color="#333333")
                else:  # narrow arc: text points outwards so neighbours do not collide
                    rot = tc if c >= 0 else tc - 180
                    ax.text(1.16 * c, 1.16 * s, name, ha="left" if c >= 0 else "right", va="center",
                            rotation=rot, rotation_mode="anchor", fontsize=fontsize, fontweight="bold",
                            color="#333333")

    ax.plot([0, 0], [-1.25, 1.25], color="#888888", linewidth=1.0, linestyle=(0, (5, 3)), alpha=0.6, zorder=0)
    ax.text(-0.8, -lim, col_label, ha="center", va="top", fontsize=fontsize, fontweight="bold", color="#444444")
    ax.text(0.8, -lim, row_label, ha="center", va="top", fontsize=fontsize, fontweight="bold", color="#444444")

    rows, cols, w = top_edges(W, top_pct=top_pct, threshold=threshold, max_edges=max_edges)
    lc = None
    if len(w):
        s = w / w.max() if w.max() > 0 else np.ones_like(w)
        t = np.linspace(0, 1, 48)[:, None]
        p0 = np.c_[np.cos(np.radians(row_theta[rows])), np.sin(np.radians(row_theta[rows]))] * (r_in - 0.01)
        p2 = np.c_[np.cos(np.radians(col_theta[cols])), np.sin(np.radians(col_theta[cols]))] * (r_in - 0.01)
        # quadratic Bezier through the centre: (1-t)^2 p0 + t^2 p2
        curves = (1 - t)[None] ** 2 * p0[:, None, :] + (t ** 2)[None] * p2[:, None, :]
        if ribbon_color == "network":
            base = [atlas.network_colors[atlas.networks[i]] for i in rows]
        else:
            base = [ribbon_color] * len(rows)
        from matplotlib.colors import to_rgba
        a0, a1 = ribbon_alpha
        colors = [to_rgba(c, a0 + (a1 - a0) * v) for c, v in zip(base, s)]
        widths = ribbon_width[0] + (ribbon_width[1] - ribbon_width[0]) * s
        # weakest first so strong ribbons sit on top
        lc = LineCollection(curves[::-1], colors=colors[::-1], linewidths=widths[::-1], zorder=2,
                            capstyle="round")
        ax.add_collection(lc)

    if legend:
        handles = [Patch(color=atlas.network_colors[k], label=(atlas.network_fullnames or atlas.network_names)[k])
                   for k in atlas.present]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
                  fontsize=fontsize)
    if title:
        ax.set_title(title, fontweight="bold")
    return _result("chord", ax, lc, rows, cols, w)


def _result(kind, ax, ribbons, rows, cols, w, extra_axes=()):
    return Plot(kind, ax.figure, [ax, *extra_axes], [], ribbons,
                {"edges": (rows, cols, w), "n_edges": len(w)})


def _ring(atlas: Atlas, start: float, clockwise: bool, pad: float):
    """Angle of every ROI and the span of every network around a full circle."""
    blocks = atlas.blocks
    usable = 360.0 - pad * len(blocks)
    sign = -1.0 if clockwise else 1.0
    theta = np.zeros(atlas.n_rois)
    spans, a = [], start - sign * pad / 2
    for k, _, _ in blocks:
        members = atlas.members(k)
        span = usable * len(members) / atlas.n_rois
        for r, roi in enumerate(members):
            theta[roi] = a + sign * span * (r + 0.5) / len(members)
        spans.append((k, a, a + sign * span))
        a += sign * (span + pad)
    return theta, spans


def _luminance(color) -> float:
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def plot_circle_chord(W, atlas: Atlas, ax=None, top_pct: Optional[float] = 2.0,
                      threshold: Optional[float] = None, max_edges: Optional[int] = None,
                      symmetric: Optional[bool] = None, node_values=None,
                      ribbon_color: str = "#B4B4B4", ribbon_alpha: Tuple[float, float] = (0.45, 0.9),
                      ribbon_width: Tuple[float, float] = (0.4, 3.5), start_deg: float = 90.0,
                      clockwise: bool = True, pad_deg: float = 2.5, roi_boxes: bool = True,
                      network_labels: bool = True, legend: bool = False, title: Optional[str] = None,
                      fontsize: Optional[float] = None, thumbnails: bool = False, thumbnail_size: float = 0.46,
                      thumbnail_views: Optional[dict] = None, atlas_img=None, data_dir: Optional[str] = None):
    """Full-circle chord diagram of the strongest connections within one connectome.

    Networks sit around the circle in atlas order (clockwise from the top by default), with
    one box per ROI on the inner ring. ``W`` is treated as undirected when it is symmetric
    (or ``symmetric=True``, or a :class:`~brainfig.Connectivity` loaded as undirected), so
    each connection is drawn once. Ribbon width and opacity
    follow the weight. ROI boxes are filled when the ROI has a drawn connection, or, with
    ``node_values`` (e.g. node importance), shaded by value. With ``thumbnails`` a small brain
    showing each network's ROIs sits beside its arc (needs nilearn and the atlas volume, see
    :mod:`brainfig.brain`); ``thumbnail_views`` maps network names to a view such as
    ``"medial_left"``. Returns a :class:`~brainfig.Plot` like :func:`plot_chord`; the
    thumbnail axes follow the chord axes in ``axes``.
    """
    from matplotlib.colors import to_rgba

    directed = getattr(W, "directed", None)  # known for a loaded Connectivity
    W = atlas.check(W).astype(float)
    if symmetric is None:
        symmetric = not (directed if directed is not None else is_directed(W))
    n = atlas.n_rois
    iu = np.triu_indices(n, 1) if symmetric else np.nonzero(~np.eye(n, dtype=bool))
    vals = W[iu]
    if threshold is None:
        threshold = np.percentile(vals, 100 - top_pct)
    keep = np.flatnonzero(vals >= threshold)
    keep = keep[np.argsort(-vals[keep], kind="stable")]
    if max_edges is not None:
        keep = keep[:max_edges]
    rows, cols, w = iu[0][keep], iu[1][keep], vals[keep]

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")
    lim = 1.2 + (thumbnail_size + 0.1 if thumbnails else 0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    theta, spans = _ring(atlas, start_deg, clockwise, pad_deg)
    r_rib, r_box0, r_box1, r_arc0, r_arc1 = 0.84, 0.86, 0.93, 0.955, 1.10

    # ribbons: quadratic Bezier bending towards the centre, more for distant ROIs
    ribbons = None
    if len(w):
        s = w / w.max() if w.max() > 0 else np.ones_like(w)
        u0 = np.c_[np.cos(np.radians(theta[rows])), np.sin(np.radians(theta[rows]))]
        u2 = np.c_[np.cos(np.radians(theta[cols])), np.sin(np.radians(theta[cols]))]
        ctrl = (u0 + u2) / 2 * r_rib * 0.45
        t = np.linspace(0, 1, 48)[None, :, None]
        curves = (1 - t) ** 2 * (u0 * r_rib)[:, None] + 2 * (1 - t) * t * ctrl[:, None] + t ** 2 * (u2 * r_rib)[:, None]
        if ribbon_color == "network":
            base = [atlas.network_colors[atlas.networks[i]] for i in rows]
        else:
            base = [ribbon_color] * len(rows)
        a0, a1 = ribbon_alpha
        colors = [to_rgba(c, a0 + (a1 - a0) * v) for c, v in zip(base, s)]
        widths = ribbon_width[0] + (ribbon_width[1] - ribbon_width[0]) * s
        ribbons = LineCollection(curves[::-1], colors=colors[::-1], linewidths=widths[::-1],
                                 zorder=2, capstyle="butt")
        ax.add_collection(ribbons)

    # ROI boxes on the inner ring
    if roi_boxes:
        if node_values is not None:
            v = np.asarray(node_values, float)
            if v.shape != (n,):
                raise ValueError(f"node_values must have {n} entries")
            lo, hi = np.nanmin(v), np.nanmax(v)
            level = (v - lo) / (hi - lo) if hi > lo else np.ones(n)
        else:
            level = np.zeros(n)
            level[np.unique(np.r_[rows, cols])] = 1.0
        for k, t0, t1 in spans:
            members = atlas.members(k)
            step = (t1 - t0) / len(members)
            for r, roi in enumerate(members):
                a = t0 + step * (r + 0.1)
                b = t0 + step * (r + 0.9)
                face = lighten(atlas.network_colors[k], 1 - level[roi]) if level[roi] > 0 else "white"
                _band(ax, a, b, r_box0, r_box1, face, zorder=3)
                ts = np.radians(np.linspace(a, b, 12))
                x = np.r_[r_box0 * np.cos(ts), r_box1 * np.cos(ts[::-1]), r_box0 * np.cos(ts[0])]
                y = np.r_[r_box0 * np.sin(ts), r_box1 * np.sin(ts[::-1]), r_box0 * np.sin(ts[0])]
                ax.plot(x, y, color=atlas.network_colors[k], linewidth=0.4, zorder=4)

    # network arcs with labels inside
    for k, t0, t1 in spans:
        color = atlas.network_colors[k]
        _band(ax, t0, t1, r_arc0, r_arc1, color)
        if network_labels:
            tc = (t0 + t1) / 2
            rot = (tc - 90 + 90) % 180 - 90
            ax.text((r_arc0 + r_arc1) / 2 * np.cos(np.radians(tc)), (r_arc0 + r_arc1) / 2 * np.sin(np.radians(tc)),
                    atlas.network_names[k], ha="center", va="center", rotation=rot, rotation_mode="anchor",
                    fontsize=fontsize, color="white" if _luminance(color) < 0.55 else "#222222", zorder=5)

    thumbs = []
    if thumbnails:
        from .brain import plot_network_thumbnail
        r_th = 1.1 + 0.06 + thumbnail_size / 2
        for k, t0, t1 in spans:
            tc = np.radians((t0 + t1) / 2)
            cx, cy = r_th * np.cos(tc), r_th * np.sin(tc)
            bounds = [cx - thumbnail_size / 2, cy - thumbnail_size / 2, thumbnail_size, thumbnail_size]
            try:  # matplotlib >= 3.6
                tax = ax.inset_axes(bounds, transform=ax.transData, projection="3d")
            except (TypeError, ValueError):
                ax.apply_aspect()
                owner = ax.figure
                to_fig = (owner.transSubfigure if hasattr(owner, "transSubfigure") else owner.transFigure).inverted()
                (x0, y0), (x1, y1) = to_fig.transform(ax.transData.transform(
                    [[bounds[0], bounds[1]], [bounds[0] + bounds[2], bounds[1] + bounds[3]]]))
                tax = owner.add_axes([x0, y0, x1 - x0, y1 - y0], projection="3d")
            view = (thumbnail_views or {}).get(atlas.network_names[k])
            plot_network_thumbnail(tax, atlas, k, view=view, atlas_img=atlas_img, data_dir=data_dir)
            thumbs.append(tax)

    if legend:
        full = atlas.network_fullnames or atlas.network_names
        handles = [Patch(color=atlas.network_colors[k], label=atlas.network_names[k] if full[k] == atlas.network_names[k]
                         else f"{atlas.network_names[k]} - {full[k]}") for k in atlas.present]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False,
                  fontsize=fontsize)
    if title:
        ax.set_title(title)
    return _result("circle_chord", ax, ribbons, rows, cols, w, thumbs)
