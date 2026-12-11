"""Build data/schaefer{N}.csv from a Schaefer et al. (2018) 7-network parcellation.

  python scripts/build_schaefer.py \
      --labels Schaefer2018_100Parcels_7Networks_order.txt \
      --volume Schaefer2018_100Parcels_7Networks_order_FSLMNI152_1mm.nii.gz \
      --out src/brainfig/data/schaefer100.csv

Both files come from the CBIG repository (stable_projects/brain_parcellation/
Schaefer2018_LocalGlobal) or ``nilearn.datasets.fetch_atlas_schaefer_2018``. Every parcel
already carries its Yeo network in its name (``7Networks_LH_Vis_1``), so no overlap mapping
is needed. Coordinates are parcel centres of mass in MNI space (mm), moved to the nearest voxel of the
parcel when the centre of mass falls outside it.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

# Schaefer network names -> brainfig short names (same order and colours as the AAL table)
NETWORKS = {"Vis": "VS", "SomMot": "SM", "DorsAttn": "dAtt", "SalVentAttn": "vAtt",
            "Limbic": "LM", "Cont": "FP", "Default": "DMN"}


def read_labels(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            code, name = int(parts[0]), parts[1]
            prefix, hemi, net = name.split("_")[:3]
            if prefix != "7Networks":
                raise SystemExit(f"{path}: expected the 7-network order, got {name}")
            rows.append((code, name[len(prefix) + 1:], hemi, NETWORKS[net]))
    return rows


def centroids(volume, codes):
    import nibabel as nib

    img = nib.load(volume)
    lab = np.asarray(img.dataobj).astype(np.int64)
    present = set(np.unique(lab)) - {0}
    if present != set(codes):
        raise SystemExit(f"volume labels {len(present)} do not match the {len(codes)} parcels")
    ijk = np.argwhere(lab > 0)
    vals = lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    xyz = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
    out = np.zeros((max(codes) + 1, 3))
    counts = np.bincount(vals, minlength=len(out))
    for d in range(3):
        out[:, d] = np.bincount(vals, weights=xyz[:, d], minlength=len(out)) / np.maximum(counts, 1)
    # a curved parcel's centre of mass can fall outside it; then use its nearest voxel instead
    inv = np.linalg.inv(img.affine)
    for c in codes:
        v = np.rint(inv[:3, :3] @ out[c] + inv[:3, 3]).astype(int)
        if lab[tuple(v)] != c:
            pts = xyz[vals == c]
            out[c] = pts[np.argmin(np.linalg.norm(pts - out[c], axis=1))]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True)
    p.add_argument("--volume", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = read_labels(a.labels)
    xyz = centroids(a.volume, [r[0] for r in rows])
    n = len(rows)
    with open(a.out, "w") as f:
        f.write(f"# Schaefer et al. (2018) {n}-parcel cortical parcellation, 7-network order.\n"
                "# Schaefer A, Kong R, Gordon EM, et al. Local-global parcellation of the human cerebral cortex\n"
                "# from intrinsic functional connectivity MRI. Cereb Cortex 2018;28:3095-3114.\n"
                "# Networks are Yeo et al. (2011) 7 networks, as named by the parcellation itself.\n"
                "# Parcellation files: github.com/ThomasYeoLab/CBIG (MIT licence).\n"
                f"# Built by scripts/build_schaefer.py from {os.path.basename(a.labels)} and\n"
                f"# {os.path.basename(a.volume)}; x, y, z are centres of mass in MNI mm\n"
                "# (nearest parcel voxel when the centre falls outside the parcel).\n")
        f.write("index,label,code,hemi,x,y,z,network\n")
        for i, (code, label, hemi, net) in enumerate(rows):
            x, y, z = xyz[code]
            f.write(f"{i},{label},{code},{hemi},{x:.1f},{y:.1f},{z:.1f},{net}\n")
    print(f"wrote {a.out}: {n} parcels")


if __name__ == "__main__":
    main()
