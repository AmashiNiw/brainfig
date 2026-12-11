"""Labels volumes that brainfig assembles itself.

``harvard_oxford``: Harvard-Oxford lateralized cortex (codes 1-96, as in FSL and nilearn's
``cortl-maxprob`` maps) plus the 14 deep grey structures of the subcortical atlas (code
100 + their FSL value). ``spheres``: one sphere per coordinate, e.g. the Power et al.
(2011) ROIs. Used both by the table build scripts and by the brain views, so the codes
always agree.
"""
from __future__ import annotations

import numpy as np

# Harvard-Oxford subcortical values kept as ROIs: thalamus, caudate, putamen, pallidum,
# hippocampus, amygdala and accumbens of each hemisphere. Left out: cerebral white matter,
# cerebral cortex (covered by the cortical atlas), lateral ventricles and brain stem.
HO_SUBCORTICAL = (4, 5, 6, 7, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21)
HO_SUB_OFFSET = 100

# FSL MNI152 1 mm grid
MNI_1MM_AFFINE = np.array([[-1.0, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])
MNI_1MM_SHAPE = (182, 218, 182)


def harvard_oxford(cortl_img, sub_img):
    """Combine the lateralized cortical and the subcortical max-probability maps.

    Both images must share a grid (as nilearn returns them). The deep grey structures take
    precedence where they overlap a cortical label.
    """
    import nibabel as nib

    cort = np.asarray(cortl_img.dataobj).astype(np.int16)
    sub = np.asarray(sub_img.dataobj).astype(np.int16)
    if cort.shape != sub.shape or not np.allclose(cortl_img.affine, sub_img.affine):
        raise ValueError("cortical and subcortical Harvard-Oxford maps are on different grids")
    out = cort.copy()
    deep = np.isin(sub, HO_SUBCORTICAL)
    out[deep] = sub[deep] + HO_SUB_OFFSET
    return nib.Nifti1Image(out, cortl_img.affine)


def spheres(coords, radius: float = 5.0, codes=None, affine=None, shape=None):
    """A labels volume with a sphere of ``radius`` mm around each MNI coordinate.

    Sphere ``i`` gets ``codes[i]`` (default ``i + 1``). A voxel within reach of two
    centres goes to the nearer one. The grid defaults to FSL's MNI152 1 mm.
    """
    import nibabel as nib

    affine = MNI_1MM_AFFINE if affine is None else np.asarray(affine)
    shape = MNI_1MM_SHAPE if shape is None else tuple(shape)
    coords = np.asarray(coords, float)
    codes = np.arange(1, len(coords) + 1) if codes is None else np.asarray(codes)
    out = np.zeros(shape, np.int16)
    best = np.full(shape, np.inf)
    inv = np.linalg.inv(affine)
    reach = int(np.ceil(radius / np.abs(np.diag(affine)[:3]).min())) + 1
    for c, xyz in zip(codes, coords):
        centre = np.rint(inv[:3, :3] @ xyz + inv[:3, 3]).astype(int)
        lo = np.maximum(centre - reach, 0)
        hi = np.minimum(centre + reach + 1, shape)
        if np.any(hi <= lo):
            continue
        ijk = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)
        d = np.linalg.norm(ijk @ affine[:3, :3].T + affine[:3, 3] - xyz, axis=-1)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        take = (d <= radius) & (d < best[box])
        out[box][take] = c
        best[box][take] = d[take]
    return nib.Nifti1Image(out, affine)
