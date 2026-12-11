"""ROI values on the brain: cortical surface views, glass brain and node markers.

Needs ``nilearn`` (and ``nibabel``): ``pip install brainfig[brain]``. The surface uses
nilearn's bundled fsaverage5 meshes, so no surface download is needed. Atlases with
``volume="nilearn:aal_spm12"`` fetch the AAL volume through nilearn on first use;
pass ``atlas_img`` (a path or image) to use a local copy.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from .atlas import Atlas

VIEWS = {  # (hemisphere, elevation, azimuth)
    "lateral_left": ("left", 0, 180), "medial_left": ("left", 0, 0),
    "lateral_right": ("right", 0, 0), "medial_right": ("right", 0, 180),
    "dorsal_left": ("left", 90, -90), "dorsal_right": ("right", 90, -90),
    "ventral_left": ("left", -90, 90), "ventral_right": ("right", -90, 90),
}
_CACHE: dict = {}


def atlas_image(atlas: Atlas, atlas_img=None, data_dir: Optional[str] = None):
    """The labels volume of ``atlas`` as a nibabel image."""
    import nibabel as nib

    if atlas_img is not None:
        return nib.load(str(atlas_img)) if isinstance(atlas_img, (str, os.PathLike)) else atlas_img
    if atlas.volume is None:
        raise ValueError(f"{atlas.name} has no labels volume; pass atlas_img=")
    if atlas.volume == "nilearn:aal_spm12":
        from nilearn import datasets
        maps = datasets.fetch_atlas_aal(version="SPM12", data_dir=data_dir).maps
        return nib.load(maps) if isinstance(maps, (str, os.PathLike)) else maps
    return nib.load(atlas.volume)


def _codes(atlas: Atlas) -> np.ndarray:
    return np.asarray(atlas.codes) if atlas.codes is not None else np.arange(1, atlas.n_rois + 1)


def paint(values, atlas: Atlas, atlas_img=None, data_dir: Optional[str] = None, background: float = 0.0):
    """Volume with each ROI's voxels set to its value (``background`` elsewhere)."""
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
               ncols: int = 2, fig=None, cmap="YlOrRd", vmin=None, vmax=None,
               threshold: Optional[float] = None, colorbar: bool = True, cbar_label: Optional[str] = None,
               title: Optional[str] = None, atlas_img=None, data_dir: Optional[str] = None,
               surface: str = "pial", mesh: str = "fsaverage5", panel_size: float = 2.4):
    """ROI values painted on the cortical surface, one panel per view.

    ROIs with ``|value| < threshold`` (or NaN) are left grey. Subcortical and cerebellar
    ROIs do not reach the cortical surface; show them with :func:`plot_brain_glass` or
    :func:`plot_brain_nodes`. Returns ``(fig, axes)``.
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
    if fig is None:
        fig = plt.figure(figsize=(panel_size * ncols * 1.25 + (0.8 if colorbar else 0), panel_size * nrows))
    # ``fig`` may also be a SubFigure, so the brain can sit inside a larger figure
    _clear_subfigure_backgrounds(fig)
    gs = fig.add_gridspec(nrows, ncols + (1 if colorbar else 0),
                          width_ratios=[1] * ncols + ([0.08] if colorbar else []),
                          left=0, right=0.86 if colorbar else 1, bottom=0, top=0.9 if title else 1, wspace=-0.05, hspace=-0.1)
    axes = []
    for i, view in enumerate(views):
        hemi, elev, azim = VIEWS[view]
        coords, faces, _, _, sulc = _mesh(hemi, surface, mesh)
        roi = vertex_rois(atlas, hemi, atlas_img, data_dir, mesh)
        vert = np.where(roi >= 0, shown[np.clip(roi, 0, None)], np.nan)
        fv = vert[faces]
        # a face takes a value only when all three corners do, so borders follow the ROI
        face_vals = np.where(np.isfinite(fv).all(1), np.nanmean(np.where(np.isfinite(fv), fv, 0), 1), np.nan)
        ax = fig.add_subplot(gs[i // ncols, i % ncols], projection="3d")
        _render(ax, coords, faces, sulc, face_vals, cmap, norm, elev, azim, 1.0)
        axes.append(ax)
    if colorbar:
        cax = fig.add_subplot(gs[:, -1])
        cax.set_box_aspect(14)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=cbar_label)
    if title:
        fig.suptitle(title)
    return fig, axes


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


def _nilearn_target(axes, figure):
    """nilearn needs axes owned by the top-level figure; map axes inside a SubFigure to a
    rectangle in top-level figure coordinates instead."""
    if axes is None:
        return None, figure
    from matplotlib.figure import SubFigure

    owner = axes.figure
    root = _clear_subfigure_backgrounds(owner)
    if owner is root:
        return axes, root
    corners = owner.transSubfigure.transform(axes.get_position().get_points())
    (x0, y0), (x1, y1) = root.transFigure.inverted().transform(corners)
    axes.remove()
    return [x0, y0, x1 - x0, y1 - y0], root


def plot_brain_glass(values, atlas: Atlas, display_mode: str = "lzry", cmap="YlOrRd", vmin=None, vmax=None,
                     threshold: Optional[float] = None, colorbar: bool = True, title: Optional[str] = None,
                     atlas_img=None, data_dir: Optional[str] = None, axes=None, figure=None):
    """Glass-brain projections of the painted ROI volume (shows subcortex and cerebellum)."""
    from nilearn import plotting

    img = paint(values, atlas, atlas_img, data_dir)
    v = np.asarray(values, float)
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    axes, figure = _nilearn_target(axes, figure)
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
    return display


def plot_brain_nodes(values, atlas: Atlas, cmap="YlOrRd", threshold: Optional[float] = None,
                     node_size=None, display_mode: str = "lzry", colorbar: bool = True,
                     title: Optional[str] = None, axes=None, figure=None):
    """ROI values as markers at ROI centroids on a glass brain; needs no labels volume."""
    from nilearn import plotting

    if atlas.coords is None:
        raise ValueError(f"{atlas.name} has no ROI coordinates")
    v = np.asarray(values, float)
    keep = np.isfinite(v) if threshold is None else np.abs(v) >= threshold
    if node_size is None:
        lo, hi = np.nanmin(v[keep]), np.nanmax(v[keep])
        node_size = 10 + 60 * ((v[keep] - lo) / (hi - lo) if hi > lo else np.ones(keep.sum()))
    axes, figure = _nilearn_target(axes, figure)
    return plotting.plot_markers(v[keep], np.asarray(atlas.coords)[keep], node_cmap=cmap, node_size=node_size,
                                 display_mode=display_mode, colorbar=colorbar, title=title, axes=axes,
                                 figure=figure)
