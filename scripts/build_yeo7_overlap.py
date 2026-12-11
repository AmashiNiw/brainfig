"""Build Yeo-7 network tables for Harvard-Oxford and Power-264 from volume overlap.

Same method as scripts/build_aal116_yeo7.py: every 1 mm voxel of the Yeo et al. (2011)
7-network MNI152 volume (liberal mask) is looked up in the atlas labels volume. Each ROI
gets the Yeo network holding most of its voxels inside the Yeo cortical mask, or Sub
(subcortex + cerebellum) when less than --min-coverage of it lies inside that mask.

  python scripts/build_yeo7_overlap.py harvardoxford --nilearn-data ~/nilearn_data \
      --yeo $FREESURFER_HOME/average/Yeo_JNeurophysiol11_MNI152 --out src/brainfig/data/harvardoxford110.csv
  python scripts/build_yeo7_overlap.py power --nilearn-data ... --yeo ... --out src/brainfig/data/power264.csv

harvardoxford: lateralized cortex (96) + 14 deep grey structures, the labels volume of
brainfig.volumes.harvard_oxford at the 25% threshold. Left/right pairs are pooled so both
hemispheres get the same network. Coverage separates them cleanly (deep grey < 0.1,
cortex > 0.7).

power: 5 mm spheres around the 264 coordinates bundled with nilearn
(brainfig.volumes.spheres); spheres are not paired, so each is assigned alone. Coverage
does not separate cortex from subcortex for small spheres (a lingual-gyrus sphere can sit
mostly outside the Yeo mask while a putamen sphere sits 4 mm from it), so a sphere with
coverage below the cut-off is placed by anatomy instead: it is Sub when the AAL-116 region
holding most of its voxels (or nearest to its centre) is Sub in data/aal116.csv; otherwise
it takes the Yeo network of its in-mask voxels, or of the Yeo voxel nearest its centre.
"""
from __future__ import annotations

import argparse
import os
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
from build_aal116_yeo7 import YEO_NAMES, assign, centroids, overlap_counts  # noqa: E402

from brainfig import volumes  # noqa: E402


def _img(maps):
    return nib.load(maps) if isinstance(maps, (str, os.PathLike)) else maps


def harvard_oxford(data_dir):
    from nilearn import datasets

    cort = datasets.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-1mm", data_dir=data_dir)
    sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=data_dir)
    img = volumes.harvard_oxford(_img(cort.maps), _img(sub.maps))
    names = {i: n for i, n in enumerate(cort.labels) if i > 0}
    names.update({volumes.HO_SUB_OFFSET + v: sub.labels[v] for v in volumes.HO_SUBCORTICAL})
    codes = sorted(names)
    labels = [names[c] for c in codes]
    present = set(np.unique(np.asarray(img.dataobj))) - {0}
    missing = [names[c] for c in codes if c not in present]
    if missing:
        raise SystemExit(f"labels without voxels: {missing}")
    header = ("# Harvard-Oxford cortical (lateralized, 96) and subcortical (14 deep grey structures) atlases,\n"
              "# max-probability maps thresholded at 25%, 1 mm, as distributed with FSL and fetched by nilearn.\n"
              "# Desikan et al. 2006; Frazier et al. 2005; Makris et al. 2006; Goldstein et al. 2007.\n"
              "# Codes 1-96: cortical (FSL lateralized order); 100 + FSL value: subcortical (they win overlaps).\n"
              "# Labels volume: brainfig.volumes.harvard_oxford. x,y,z: MNI centroid (mm) of the region.\n")
    pairs = _pairs(labels, "Left ", "Right ")
    return img, codes, labels, None, pairs, header


def power():
    import nilearn

    path = os.path.join(os.path.dirname(nilearn.__file__), "datasets", "data", "power_2011.csv")
    t = np.genfromtxt(path, delimiter=",", names=True)
    codes = t["ROI"].astype(int).tolist()
    xyz = np.column_stack([t["X"], t["Y"], t["Z"]])
    img = volumes.spheres(xyz, 5.0, codes)
    labels = [f"Power_{c}" for c in codes]
    header = ("# Power et al. (2011) 264 ROIs (Neuron 72:665-678), MNI coordinates as bundled with nilearn.\n"
              "# x,y,z: the published centre. Networks from 5 mm spheres (brainfig.volumes.spheres) on the\n"
              "# FSL MNI152 1 mm grid; spheres are not paired, so each is assigned on its own.\n")
    return img, codes, labels, xyz, [], header


def place_by_anatomy(img, codes, xyz, raw, yeo_img, low, data_dir):
    """Network for each ROI in ``low`` (indices): Sub if its AAL region is Sub, else Yeo."""
    from nilearn import datasets
    from scipy import ndimage

    import brainfig as bf

    aal = bf.Atlas.load("aal116")
    aal_net = dict(zip(aal.codes.tolist(), aal.networks.tolist()))
    aal_img = _img(datasets.fetch_atlas_aal(version="SPM12", data_dir=data_dir).maps)
    a = np.asarray(aal_img.dataobj).astype(int)
    _, a_near = ndimage.distance_transform_edt(a == 0, return_indices=True)
    y = np.asarray(yeo_img.dataobj).squeeze().astype(int)
    _, y_near = ndimage.distance_transform_edt(y == 0, return_indices=True)
    lab = np.asarray(img.dataobj)

    def vox(im, pts):
        return np.rint(nib.affines.apply_affine(np.linalg.inv(im.affine), pts)).astype(int)

    out = {}
    for i in low:
        pts = nib.affines.apply_affine(img.affine, np.argwhere(lab == codes[i]))
        hits = a[tuple(vox(aal_img, pts).T)]
        hits = hits[hits > 0]
        if len(hits):
            region = np.bincount(hits).argmax()
        else:
            region = a[tuple(a_near[(slice(None),) + tuple(vox(aal_img, xyz[i:i + 1])[0])])]
        if aal_net[int(region)] == 0:
            out[i] = (0, aal.labels[aal.codes.tolist().index(region)])
        elif raw[i, 1:].sum():
            out[i] = (int(raw[i, 1:].argmax()) + 1, aal.labels[aal.codes.tolist().index(region)])
        else:
            c = vox(yeo_img, xyz[i:i + 1])[0]
            out[i] = (int(y[tuple(y_near[(slice(None),) + tuple(c)])]), aal.labels[aal.codes.tolist().index(region)])
    return out


def _pairs(labels, left, right):
    index = {n: i for i, n in enumerate(labels)}
    return [(i, index[right + n[len(left):]]) for i, n in enumerate(labels)
            if n.startswith(left) and right + n[len(left):] in index]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", choices=["harvardoxford", "power"])
    p.add_argument("--yeo", required=True, help="Yeo_JNeurophysiol11_MNI152 directory")
    p.add_argument("--nilearn-data", help="nilearn data directory holding Harvard-Oxford and AAL")
    p.add_argument("--min-coverage", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    if a.atlas == "harvardoxford":
        img, codes, labels, xyz, pairs, header = harvard_oxford(a.nilearn_data)
    else:
        img, codes, labels, xyz, pairs, header = power()
    yeo_img = nib.load(os.path.join(a.yeo, "Yeo2011_7Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz"))
    raw = overlap_counts(img, codes, yeo_img)
    cov_raw = raw[:, 1:].sum(1) / np.maximum(raw.sum(1), 1)
    counts = raw.copy()
    for i, j in pairs:
        counts[i] = counts[j] = raw[i] + raw[j]
    net, cov, pur, sec, sec_share = assign(counts, a.min_coverage)
    by = np.array(["overlap"] * len(codes), dtype=object)
    if a.atlas == "power":
        low = np.where(cov < a.min_coverage)[0]
        for i, (k, region) in place_by_anatomy(img, codes, xyz, raw, yeo_img, low, a.nilearn_data).items():
            net[i], by[i] = k, "anatomy"
            print(f"   {labels[i]:10s} coverage {cov[i]:.2f} AAL {region:18s} -> {YEO_NAMES[k]}")
    frac = counts[:, 1:] / np.maximum(counts[:, 1:].sum(1, keepdims=True), 1)
    if xyz is None:
        xyz = centroids(img, codes)

    with open(a.out, "w") as f:
        f.write(header)
        f.write("# yeo7: Yeo et al. (2011) 7 networks (MNI152 liberal mask), majority vote over 1 mm voxels"
                f"{', left/right pairs pooled' if pairs else ''};\n")
        f.write(f"#   0 = Sub, used when coverage (share of region inside the Yeo cortical mask) < {a.min_coverage}.\n")
        if a.atlas == "power":
            f.write(f"#   assigned_by=anatomy: coverage < {a.min_coverage}, so Sub when the sphere's AAL-116 region is Sub,\n"
                    "#   otherwise the Yeo network of its in-mask voxels (or of the nearest Yeo voxel).\n")
        f.write("#   frac_*: share of the region's in-mask voxels in each network. Built by scripts/build_yeo7_overlap.py.\n")
        f.write("index,label,code,x,y,z,yeo7,coverage,purity,runner_up,runner_up_share,"
                + ",".join("frac_" + n for n in YEO_NAMES[1:]) + ",assigned_by\n")
        for i, (c, name) in enumerate(zip(codes, labels)):
            name = f'"{name}"' if "," in name else name  # e.g. "Cingulate Gyrus, anterior division"
            f.write(f"{i},{name},{c},{xyz[i,0]:.1f},{xyz[i,1]:.1f},{xyz[i,2]:.1f},{net[i]},"
                    f"{cov[i]:.3f},{pur[i]:.3f},{sec[i]},{sec_share[i]:.3f},"
                    + ",".join(f"{v:.3f}" for v in frac[i]) + f",{by[i]}\n")

    print(f"wrote {a.out}: {len(codes)} ROIs")
    print("networks: " + ", ".join(f"{YEO_NAMES[k]}={int((net == k).sum())}" for k in range(8)))
    print("coverage (unpooled) histogram:", np.histogram(cov_raw, bins=[0, .1, .2, .3, .4, .5, .7, 1.01])[0].tolist())
    for i in np.where((cov_raw > 0.1) & (cov_raw < 0.5))[0]:
        print(f"   {labels[i]:38s} coverage {cov_raw[i]:.2f} -> {YEO_NAMES[net[i]]}  xyz {np.round(xyz[i]).astype(int).tolist()}")
    print(f"purity < 0.5: {int(((net > 0) & (pur < 0.5)).sum())}")


if __name__ == "__main__":
    main()
