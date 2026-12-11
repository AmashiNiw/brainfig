"""ROI values on the brain: cortical surface views, glass brain, node markers and edges.

Needs ``nilearn`` (and ``nibabel``): ``pip install brainfig[brain]``. The surface uses
nilearn's bundled fsaverage5 meshes, so no surface download is needed. The bundled atlases
fetch their labels volume (AAL SPM12, Schaefer 2018, Harvard-Oxford) through nilearn on
first use, or draw spheres around their coordinates (Power 264); pass
``atlas_img`` (a path or image) to use a local copy, or ``data_dir`` for nilearn's cache.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from . import volumes
from .atlas import Atlas
from .layout import Plot, _cell

VIEWS = {  # (hemisphere, elevation, azimuth)
    "lateral_left": ("left", 0, 180), "medial_left": ("left", 0, 0),
    "lateral_right": ("right", 0, 0), "medial_right": ("right", 0, 180),
    "dorsal_left": ("left", 90, -90), "dorsal_right": ("right", 90, -90),
    "ventral_left": ("left", -90, 90), "ventral_right": ("right", -90, 90),
}
_CACHE: dict = {}


def _require():
    """Import check with an install hint, like brainfig.interactive."""
    try:
        import nibabel  # noqa: F401
        import nilearn  # noqa: F401
    except ImportError as e:
        raise ImportError('brain views need nilearn and nibabel: pip install "brainfig[brain]"') from e


def atlas_image(atlas: Atlas, atlas_img=None, data_dir: Optional[str] = None):
    """The labels volume of ``atlas`` as a nibabel image."""
    _require()
    import nibabel as nib

    if atlas_img is not None:
        return nib.load(str(atlas_img)) if isinstance(atlas_img, (str, os.PathLike)) else atlas_img
    if atlas.volume is None:
        raise ValueError(f"{atlas.name} has no labels volume; pass atlas_img=")
    if atlas.volume.startswith("nilearn:"):
        from nilearn import datasets
        kind = atlas.volume.split(":")[1:]
        if kind == ["aal_spm12"]:
            maps = datasets.fetch_atlas_aal(version="SPM12", data_dir=data_dir).maps
        elif kind[0] == "schaefer_2018":
            maps = datasets.fetch_atlas_schaefer_2018(n_rois=int(kind[1]), yeo_networks=int(kind[2]),
                                                      resolution_mm=1, data_dir=data_dir).maps
        elif kind[0] == "harvard_oxford":
            cort, sub = (datasets.fetch_atlas_harvard_oxford(f"{part}-maxprob-{kind[1]}-1mm", data_dir=data_dir).maps
                         for part in ("cortl", "sub"))
            return volumes.harvard_oxford(_load(cort), _load(sub))
        else:
            raise ValueError(f"unknown nilearn atlas {atlas.volume!r}")
        return _load(maps)
    if atlas.volume.startswith("spheres:"):
        if atlas.coords is None:
            raise ValueError(f"{atlas.name} has no coordinates for its spheres")
        return volumes.spheres(atlas.coords, float(atlas.volume.split(":")[1]), _codes(atlas))
    return nib.load(atlas.volume)


def _load(maps):
    import nibabel as nib

    return nib.load(maps) if isinstance(maps, (str, os.PathLike)) else maps


def _codes(atlas: Atlas) -> np.ndarray:
    return np.asarray(atlas.codes) if atlas.codes is not None else np.arange(1, atlas.n_rois + 1)


def paint(values, atlas: Atlas, atlas_img=None, data_dir: Optional[str] = None, background: float = 0.0):
    """Volume with each ROI's voxels set to its value (``background`` elsewhere)."""
    _require()
    import nibabel as nib

    v = np.asarray(values, float)
    if v.shape != (atlas.n_rois,):
        raise ValueError(f"need {atlas.n_rois} values, got shape {v.shape}")
    img = atlas_image(atlas, atlas_img, data_dir)
    lab = np.asarray(img.dataobj).astype(np.int64)
    codes = _codes(atlas)
    lut = np.full(max(int(lab.max()), int(codes.max())) + 1, background, dtype=np.float32)
    lut[codes] = v
    return nib.Nifti1Image(lut[lab], img.affine)


def _mesh(hemi: str, surface: str, mesh: str):
    key = ("mesh", hemi, surface, mesh)
    if key not in _CACHE:
        _require()
        from nilearn import datasets
        from nilearn import surface as nsurf

        fs = datasets.fetch_surf_fsaverage(mesh)

        def load(name):
            m = nsurf.load_surf_mesh(fs[f"{name}_{hemi}"])
            return np.asarray(m.coordinates if hasattr(m, "coordinates") else m[0], float), \
                np.asarray(m.faces if hasattr(m, "faces") else m[1], int)

        coords, faces = load(surface)
        pial, _ = load("pial")
        white, _ = load("white")
        sulc = np.asarray(nsurf.load_surf_data(fs[f"sulc_{hemi}"]), float)
        _CACHE[key] = (coords, faces, pial, white, sulc)
    return _CACHE[key]


def vertex_rois(atlas: Atlas, hemi: str, atlas_img=None, data_dir: Optional[str] = None,
                mesh: str = "fsaverage5", n_samples: int = 7) -> np.ndarray:
    """ROI index of every surface vertex (-1 if none).

    Samples the labels volume at ``n_samples`` depths between the white and pial surfaces
    and takes the most frequent ROI, so region borders stay sharp.
    """
    img = atlas_image(atlas, atlas_img, data_dir)
    key = ("roi", id(img) if atlas_img is not None else atlas.volume, atlas.name, hemi, mesh)
    if key in _CACHE:
        return _CACHE[key]
    _, _, pial, white, _ = _mesh(hemi, "pial", mesh)
    lab = np.asarray(img.dataobj).astype(np.int64)
    inv = np.linalg.inv(img.affine)
    codes = _codes(atlas)
    to_roi = np.full(max(int(lab.max()), int(codes.max())) + 1, -1)
    to_roi[codes] = np.arange(atlas.n_rois)
    samples = []
    for t in np.linspace(0.0, 1.0, n_samples):
        xyz = white + t * (pial - white)
        ijk = np.rint(xyz @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < lab.shape), axis=1)
        roi = np.full(len(xyz), -1)
        roi[ok] = to_roi[lab[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]]
        samples.append(roi)
    samples = np.stack(samples, 1)
    out = np.full(len(samples), -1)
    for i, row in enumerate(samples):
        row = row[row >= 0]
        if len(row):
            out[i] = np.bincount(row).argmax()
    _CACHE[key] = out
    return out


def _render(ax, coords, faces, sulc, face_vals, cmap, norm, elev, azim, alpha_bg):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tri = coords[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    e, a = np.radians(elev), np.radians(azim)
    light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    shade = 0.45 + 0.55 * np.clip(normals @ light, 0, 1)
    gyral = (sulc[faces].mean(1) < 0).astype(float)
    base = (0.72 + 0.14 * gyral)[:, None] * np.ones(3)
    colors = np.c_[base * shade[:, None], np.ones(len(faces))]
    has = np.isfinite(face_vals)
    if has.any():
        over = cmap(norm(face_vals[has]))
        colors[has, :3] = over[:, :3] * (0.35 + 0.65 * shade[has, None])
    colors[~has, 3] = alpha_bg
    pc = Poly3DCollection(tri, facecolors=colors, edgecolors=colors, linewidths=0.25)  # edges hide seams
    ax.add_collection3d(pc)
    lo, hi = coords.min(0), coords.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    try:
        ax.set_box_aspect(hi - lo, zoom=1.2)  # matplotlib >= 3.6: less empty space
    except TypeError:
        ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_axis_off()


def plot_brain(values, atlas: Atlas, views: Sequence[str] = ("lateral_left", "lateral_right",
                                                             "medial_left", "medial_right"),
               ncols: int = 2, ax=None, fig=None, cmap="YlOrRd", vmin=None, vmax=None,
               threshold: Optional[float] = None, colorbar: bool = True, cbar_label: Optional[str] = None,
               title: Optional[str] = None, atlas_img=None, data_dir: Optional[str] = None,
               surface: str = "pial", mesh: str = "fsaverage5", panel_size: float = 2.4):
    """ROI values painted on the cortical surface, one panel per view.

    ROIs with ``|value| < threshold`` (or NaN) are left grey. Subcortical and cerebellar
    ROIs do not reach the cortical surface; show them with :func:`plot_brain_glass` or
    :func:`plot_brain_nodes`.

    Draws into the area of ``ax``, or into ``fig`` (a Figure or SubFigure), or a new figure.
    Returns a :class:`~brainfig.Plot` with ``values["values"]``, the values as shown (NaN where
    below ``threshold``).
    """
    v = np.asarray(values, float)
    if v.shape != (atlas.n_rois,):
        raise ValueError(f"need {atlas.n_rois} values, got shape {v.shape}")
    shown = v.copy()
    if threshold is not None:
        shown[np.abs(shown) < threshold] = np.nan
    finite = shown[np.isfinite(shown)]
    vmin = (finite.min() if len(finite) else 0) if vmin is None else vmin
    vmax = (finite.max() if len(finite) else 1) if vmax is None else vmax
    norm = Normalize(vmin, vmax)
    cmap = plt.get_cmap(cmap)
    nrows = int(np.ceil(len(views) / ncols))
    grid = dict(width_ratios=[1] * ncols + ([0.08] if colorbar else []), wspace=-0.05, hspace=-0.1)
    if ax is not None:
        fig, gs = _cell(ax, nrows, ncols + (1 if colorbar else 0), **grid)
    else:
        if fig is None:
            fig = plt.figure(figsize=(panel_size * ncols * 1.25 + (0.8 if colorbar else 0), panel_size * nrows))
        gs = fig.add_gridspec(nrows, ncols + (1 if colorbar else 0), left=0, right=0.86 if colorbar else 1,
                              bottom=0, top=0.9 if title else 1, **grid)
    # ``fig`` may also be a SubFigure, so the brain can sit inside a larger figure
    _clear_subfigure_backgrounds(fig)
    axes = []
    for i, view in enumerate(views):
        hemi, elev, azim = VIEWS[view]
        coords, faces, _, _, sulc = _mesh(hemi, surface, mesh)
        roi = vertex_rois(atlas, hemi, atlas_img, data_dir, mesh)
        vert = np.where(roi >= 0, shown[np.clip(roi, 0, None)], np.nan)
        fv = vert[faces]
        # a face takes a value only when all three corners do, so borders follow the ROI
        face_vals = np.where(np.isfinite(fv).all(1), np.nanmean(np.where(np.isfinite(fv), fv, 0), 1), np.nan)
        bax = fig.add_subplot(gs[i // ncols, i % ncols], projection="3d")
        _render(bax, coords, faces, sulc, face_vals, cmap, norm, elev, azim, 1.0)
        axes.append(bax)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbars = []
    if colorbar:
        cax = fig.add_subplot(gs[:, -1])
        cax.set_box_aspect(14)
        cbars.append(fig.colorbar(mappable, cax=cax, label=cbar_label))
    if title:
        fig.suptitle(title)
    return Plot("brain", fig, axes, cbars, mappable, {"values": shown})


def _clear_subfigure_backgrounds(fig):
    """Older matplotlib (<3.8) paints SubFigures white, hiding anything drawn across their
    edges (colorbar labels, nilearn axes). Make every SubFigure of the root transparent."""
    from matplotlib.figure import SubFigure

    root = fig
    while isinstance(root, SubFigure):
        root = root._parent
    stack = list(getattr(root, "subfigs", []))
    while stack:
        sf = stack.pop()
        sf.set_facecolor("none")
        stack.extend(getattr(sf, "subfigs", []))
    return root


def _freeze_layout(fig):
    """nilearn places its axes once, from the target axes' position; run a constrained
    layout now and switch it off so later draws do not move the target away."""
    engine = getattr(fig, "get_layout_engine", lambda: None)()
    if engine is None or not hasattr(engine, "execute"):
        return
    if hasattr(fig, "draw_without_rendering"):  # a full layout pass, as at draw time
        fig.draw_without_rendering()
    else:
        engine.execute(fig)
    try:
        fig.set_layout_engine("none")
    except Exception:
        fig.set_layout_engine(None)


def _display_plot(kind, display, values):
    """Plot for a nilearn display: its figure, its projection axes and colorbar axes."""
    axes = [a.ax for a in getattr(display, "axes", {}).values()]
    fig = axes[0].figure if axes else display.frame_axes.figure
    cax = getattr(display, "_colorbar_ax", None)
    return Plot(kind, fig, axes, [cax] if cax is not None else [], display, values)


def _nilearn_target(axes, figure):
    """nilearn needs axes owned by the top-level figure; map axes inside a SubFigure to a
    rectangle in top-level figure coordinates instead."""
    if axes is None:
        return None, figure
    from matplotlib.figure import SubFigure

    owner = axes.figure
    root = _clear_subfigure_backgrounds(owner)
    _freeze_layout(root)
    if owner is root:
        return axes, root
    corners = owner.transSubfigure.transform(axes.get_position().get_points())
    (x0, y0), (x1, y1) = root.transFigure.inverted().transform(corners)
    axes.remove()
    return [x0, y0, x1 - x0, y1 - y0], root


def plot_brain_glass(values, atlas: Atlas, display_mode: str = "lzry", cmap="YlOrRd", vmin=None, vmax=None,
                     threshold: Optional[float] = None, colorbar: bool = True, title: Optional[str] = None,
                     atlas_img=None, data_dir: Optional[str] = None, ax=None, fig=None):
    """Glass-brain projections of the painted ROI volume (shows subcortex and cerebellum).

    Draws into the area of ``ax``, or ``fig``, or a new figure. Returns a
    :class:`~brainfig.Plot` whose ``artist`` is the nilearn display; ``colorbars`` holds the
    colorbar axes.
    """
    from nilearn import plotting

    img = paint(values, atlas, atlas_img, data_dir)
    v = np.asarray(values, float)
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    axes, figure = _nilearn_target(ax, fig)
    # a tiny threshold keeps voxels outside every ROI transparent
    display = plotting.plot_glass_brain(
        img, display_mode=display_mode, cmap=cmap, colorbar=colorbar, title=title, plot_abs=False,
        threshold=threshold if threshold is not None else 1e-12, vmin=vmin, vmax=vmax,
        resampling_interpolation="nearest", axes=axes, figure=figure, black_bg=False)
    cax = getattr(display, "_colorbar_ax", None)
    if colorbar and cax is not None and threshold is None:
        ticks = np.linspace(vmin, vmax, 5)  # replace nilearn's tick at the 1e-12 threshold
        cax.set_yticks(ticks)
        cax.set_yticklabels([f"{t:.2g}" for t in ticks])
    return _display_plot("brain_glass", display, {"image": img})


def plot_brain_nodes(values, atlas: Atlas, cmap="YlOrRd", threshold: Optional[float] = None,
                     node_size=None, display_mode: str = "lzry", colorbar: bool = True,
                     title: Optional[str] = None, ax=None, fig=None):
    """ROI values as markers at ROI centroids on a glass brain; needs no labels volume.

    Draws like :func:`plot_brain_glass` and returns a :class:`~brainfig.Plot`.
    """
    _require()
    from nilearn import plotting

    if atlas.coords is None:
        raise ValueError(f"{atlas.name} has no ROI coordinates")
    v = np.asarray(values, float)
    keep = np.isfinite(v) if threshold is None else np.abs(v) >= threshold
    if node_size is None:
        lo, hi = np.nanmin(v[keep]), np.nanmax(v[keep])
        node_size = 10 + 60 * ((v[keep] - lo) / (hi - lo) if hi > lo else np.ones(keep.sum()))
    axes, figure = _nilearn_target(ax, fig)
    display = plotting.plot_markers(v[keep], np.asarray(atlas.coords)[keep], node_cmap=cmap, node_size=node_size,
                                    display_mode=display_mode, colorbar=colorbar, title=title, axes=axes,
                                    figure=figure)
    return _display_plot("brain_nodes", display, {"shown": keep})


def plot_brain_edges(W, atlas: Atlas, top_pct: Optional[float] = 2.0, threshold: Optional[float] = None,
                     max_edges: Optional[int] = None, absolute: bool = False, node_values=None,
                     node_size=None, all_nodes: bool = False, edge_cmap=None, edge_vmin=None, edge_vmax=None,
                     edge_width: float = 1.5, arrow_scale: float = 0.5, display_mode: str = "lzry",
                     colorbar: bool = True, title: Optional[str] = None, ax=None, fig=None):
    """The strongest connections drawn on a glass brain between ROI centroids.

    Keeps the top ``top_pct`` percent of edges, or those ``>= threshold`` (by ``|W|`` with
    ``absolute``, e.g. for differences or NBS t values), at most ``max_edges``. A symmetric
    ``W`` gives one line per pair; a directed one (asymmetric, or a :class:`~brainfig.Connectivity`
    loaded as directed) gives arrows, ``arrow_scale`` times nilearn's width. Nodes are coloured by network and sized by ``node_values``
    if given; only ROIs with a drawn edge are shown unless ``all_nodes``.

    Draws like :func:`plot_brain_glass`. Returns a :class:`~brainfig.Plot` whose ``artist`` is
    the nilearn display, with ``values["edges"]`` (rows, cols, weights).
    """
    _require()
    from nilearn import plotting

    from .connectivity import is_directed

    if atlas.coords is None:
        raise ValueError(f"{atlas.name} has no ROI coordinates")
    directed = getattr(W, "directed", None)
    W = atlas.check(W).astype(float)
    directed = is_directed(W) if directed is None else directed
    n = atlas.n_rois
    rows, cols = np.triu_indices(n, 1) if not directed else np.nonzero(~np.eye(n, dtype=bool))
    vals = W[rows, cols]
    score = np.abs(vals) if absolute else vals
    ok = np.isfinite(score)
    cut = threshold if threshold is not None else np.percentile(score[ok], 100 - top_pct)
    keep = np.flatnonzero(ok & (score >= cut) & (vals != 0))
    keep = keep[np.argsort(-score[keep], kind="stable")][:max_edges]
    r, c, w = rows[keep], cols[keep], vals[keep]

    nodes = np.arange(n) if all_nodes else np.unique(np.concatenate([r, c]))
    if len(nodes) == 0:
        raise ValueError("no edges pass the threshold")
    pos = -np.ones(n, int)
    pos[nodes] = np.arange(len(nodes))
    A = np.zeros((len(nodes), len(nodes)))
    A[pos[r], pos[c]] = w
    if not directed:
        A[pos[c], pos[r]] = w
    if node_size is None:
        if node_values is not None:
            v = np.asarray(node_values, float)[nodes]
            lo, hi = np.nanmin(v), np.nanmax(v)
            node_size = 10 + 60 * ((v - lo) / (hi - lo) if hi > lo else np.ones(len(v)))
        else:
            node_size = 18
    signed = (w < 0).any() and (w > 0).any()
    if edge_cmap is None:  # one sign: a colormap without its near-white end
        edge_cmap = "RdBu_r" if signed else _part("Blues_r", 0, 0.7) if (w < 0).all() else _part("YlOrRd", 0.3, 1)
    if edge_vmin is None and edge_vmax is None:  # nilearn's default is symmetric around 0
        m = np.abs(w).max()
        if signed:
            edge_vmin, edge_vmax = -m, m
        else:  # at least 10% of the largest weight: nilearn's rounded colorbar needs some range
            edge_vmin, edge_vmax = w.min(), w.max()
            if w.max() > 0:
                edge_vmin = min(edge_vmin, 0.9 * w.max())
            else:
                edge_vmax = max(edge_vmax, 0.9 * w.min())
    axes, figure = _nilearn_target(ax, fig)
    with warnings.catch_warnings():  # nilearn warns that an asymmetric matrix is drawn as directed
        warnings.filterwarnings("ignore", message=".*not symmetric.*")
        display = plotting.plot_connectome(
            A, np.asarray(atlas.coords, float)[nodes],
            node_color=[atlas.network_colors[k] for k in atlas.networks[nodes]], node_size=node_size,
            edge_cmap=edge_cmap, edge_vmin=edge_vmin, edge_vmax=edge_vmax,
            edge_kwargs={"linewidth": 0 if directed else edge_width}, display_mode=display_mode,
            colorbar=colorbar, title=title, axes=axes, figure=figure,
            node_kwargs={"edgecolors": "0.3", "linewidths": 0.3})
    if directed:  # nilearn makes arrows 1-3 mm wide with heads three times that; thin them
        from matplotlib.patches import FancyArrow

        for a in getattr(display, "axes", {}).values():
            for patch in a.ax.patches:
                if isinstance(patch, FancyArrow) and getattr(patch, "_width", 0):
                    wd = patch._width * arrow_scale
                    patch.set_data(width=wd, head_width=3 * wd, head_length=4 * wd)
    return _display_plot("brain_edges", display, {"edges": (r, c, w)})


def _part(cmap, lo: float, hi: float):
    """The ``lo``-``hi`` stretch of a colormap."""
    from matplotlib.colors import ListedColormap

    return ListedColormap(plt.get_cmap(cmap)(np.linspace(lo, hi, 256)), name=f"{cmap}_{lo}_{hi}")


def _exposed_faces(mask: np.ndarray, affine: np.ndarray, stride: int = 1):
    """Quads (n, 4, 3) in world coordinates on the outer faces of a voxel mask, and their
    outward normals. ``stride`` > 1 first max-pools the mask to coarser voxels."""
    if stride > 1:
        s = stride
        shp = [int(np.ceil(d / s)) * s for d in mask.shape]
        pad = np.zeros(shp, bool)
        pad[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
        mask = pad.reshape(shp[0] // s, s, shp[1] // s, s, shp[2] // s, s).any(axis=(1, 3, 5))
        affine = affine.copy()
        affine[:3, :3] = affine[:3, :3] * s
        affine[:3, 3] = affine[:3, 3] + affine[:3, :3] @ np.full(3, (1 - 1 / s) / 2)
    padded = np.pad(mask, 1)
    quads, normals = [], []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for sign in (-1, 1):
            nb = np.roll(padded, -sign, axis=axis)[1:-1, 1:-1, 1:-1]
            idx = np.argwhere(mask & ~nb).astype(float)
            if not len(idx):
                continue
            c = idx.copy()
            c[:, axis] += 0.5 * sign
            corners = []
            for du, dv in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                q = c.copy()
                q[:, others[0]] += du
                q[:, others[1]] += dv
                corners.append(q)
            vox = np.stack(corners, 1)
            quads.append(vox @ affine[:3, :3].T + affine[:3, 3])
            n = np.zeros(3)
            n[axis] = sign
            n = affine[:3, :3] @ n
            normals.append(np.repeat((n / np.linalg.norm(n))[None], len(idx), 0))
    if not quads:
        return np.zeros((0, 4, 3)), np.zeros((0, 3))
    return np.concatenate(quads), np.concatenate(normals)


def _is_cortical(atlas: Atlas, network: int, atlas_img, data_dir, mesh) -> bool:
    members = set(atlas.members(network).tolist())
    on_surface = set()
    for hemi in ("left", "right"):
        on_surface |= set(np.unique(vertex_rois(atlas, hemi, atlas_img, data_dir, mesh)).tolist())
    return len(members & on_surface) >= 0.5 * len(members)


def plot_network_thumbnail(ax, atlas: Atlas, network: int, view: Optional[str] = None, atlas_img=None,
                           data_dir: Optional[str] = None, mesh: str = "fsaverage5", color=None):
    """Small 3D view of one network's ROIs in the network colour, on a 3D axes ``ax``.

    Cortical networks are painted on the left-hemisphere surface; ``view`` defaults to the
    lateral or medial view, whichever shows more of the network. Networks that barely reach
    the cortex (subcortex, cerebellum) are drawn as voxel surfaces inside a faint brain outline.
    """
    from matplotlib.colors import ListedColormap, to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    color = color or atlas.network_colors[network]
    if _is_cortical(atlas, network, atlas_img, data_dir, mesh):
        coords, faces, _, _, sulc = _mesh("left", "pial", mesh)
        roi = vertex_rois(atlas, "left", atlas_img, data_dir, mesh)
        member = np.isin(roi, atlas.members(network))
        if view is None:
            mid = np.median(coords[:, 0])
            lateral = np.count_nonzero(member & (coords[:, 0] < mid))
            view = "lateral_left" if lateral >= np.count_nonzero(member) - lateral else "medial_left"
        hemi, elev, azim = VIEWS[view]
        if hemi != "left":
            coords, faces, _, _, sulc = _mesh(hemi, "pial", mesh)
            member = np.isin(vertex_rois(atlas, hemi, atlas_img, data_dir, mesh), atlas.members(network))
        face_vals = np.where(member[faces].all(1), 1.0, np.nan)
        _render(ax, coords, faces, sulc, face_vals, ListedColormap([color]), Normalize(0, 1), elev, azim, 1.0)
        return Plot("network_thumbnail", ax.figure, [ax], values={"view": view, "cortical": True})

    img = atlas_image(atlas, atlas_img, data_dir)
    lab = np.asarray(img.dataobj).astype(np.int64)
    codes = _codes(atlas)
    brain_q, brain_n = _exposed_faces(lab > 0, img.affine, stride=3)
    roi_q, roi_n = _exposed_faces(np.isin(lab, codes[atlas.members(network)]), img.affine, stride=2)
    _, elev, azim = VIEWS[view or "lateral_left"]
    e, a = np.radians(elev), np.radians(azim)
    light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    shade_b = 0.6 + 0.4 * np.clip(brain_n @ light, 0, 1)
    shade_r = 0.45 + 0.55 * np.clip(roi_n @ light, 0, 1)
    rgb = np.array(to_rgb(color))
    colors = np.r_[np.c_[np.outer(shade_b, [0.62, 0.62, 0.62]), np.full(len(brain_q), 0.16)],
                   np.c_[np.outer(shade_r, rgb), np.ones(len(roi_q))]]
    # one collection so faces are depth-sorted together
    ax.add_collection3d(Poly3DCollection(np.concatenate([brain_q, roi_q]), facecolors=colors,
                                         edgecolors="none", linewidths=0))
    pts = brain_q.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    try:
        ax.set_box_aspect(hi - lo, zoom=1.2)
    except TypeError:
        ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_axis_off()
    return Plot("network_thumbnail", ax.figure, [ax], values={"view": view or "lateral_left", "cortical": False})
