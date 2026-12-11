"""Build the AAL-116 -> Yeo-7 (+ subcortex/cerebellum) network table from volume overlap.

Every 1 mm voxel of the Yeo et al. (2011) 7-network MNI152 volume is looked up in the
AAL-116 volume (nearest neighbour, world coordinates). For each AAL region this gives
the number of its voxels in each Yeo network and outside the Yeo cortical mask.

  coverage = fraction of the region's voxels inside the Yeo cortical mask
  network  = Yeo network holding most of the region's in-mask voxels
  purity   = share of the in-mask voxels that fall in that network

Regions with coverage < --min-coverage get network 0 ("Sub": subcortex + cerebellum),
because the Yeo atlas only covers cerebral cortex. With the liberal mask, every subcortical,
cerebellar, hippocampal and amygdala region has coverage <= 0.17 and every cortical region
>= 0.43, so the default cut-off of 0.3 sits in that gap; the script checks this.

By default the counts of each left/right pair are pooled so both hemispheres get the same
network (--no-symmetric turns this off). The frac_* columns keep the full soft assignment.

Usage (needs nibabel; nilearn only to read its cached AAL atlas):
  python build_aal116_yeo7.py --aal-dir ~/.cache/ppmi_loni_fc/nilearn_data/aal_SPM12/aal \
      --yeo $FREESURFER_HOME/average/Yeo_JNeurophysiol11_MNI152 --out aal116.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np

YEO_NAMES = ["Sub", "VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN"]


def load_aal(aal_dir):
    nii = glob.glob(os.path.join(aal_dir, "**", "AAL.nii"), recursive=True)
    xml = glob.glob(os.path.join(aal_dir, "**", "AAL.xml"), recursive=True)
    if not nii or not xml:
        raise SystemExit(f"AAL.nii / AAL.xml not found under {aal_dir}")
    img = nib.load(nii[0])
    labels = []
    for lab in ET.parse(xml[0]).getroot().iter("label"):
        labels.append((int(lab.find("index").text), lab.find("name").text.strip()))
    # nilearn's NiftiLabelsMasker returns regions sorted by label value
    labels.sort()
    if len(labels) != 116:
        raise SystemExit(f"expected 116 AAL labels, got {len(labels)}")
    return img, labels


def overlap_counts(aal_img, codes, yeo_img):
    aal = np.asarray(aal_img.dataobj).astype(np.int64)
    yeo = np.asarray(yeo_img.dataobj).squeeze().astype(np.int64)
    ijk = np.indices(yeo.shape).reshape(3, -1).T
    xyz = nib.affines.apply_affine(yeo_img.affine, ijk)
    a_ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(aal_img.affine), xyz)).astype(np.int64)
    inside = np.all((a_ijk >= 0) & (a_ijk < np.array(aal.shape)), axis=1)
    lab = np.zeros(len(ijk), dtype=np.int64)
    lab[inside] = aal[tuple(a_ijk[inside].T)]
    code_to_row = {c: i for i, c in enumerate(codes)}
    keep = lab > 0
    rows = np.array([code_to_row[c] for c in lab[keep]])
    counts = np.zeros((len(codes), 8), dtype=np.int64)  # col 0 = outside Yeo mask
    np.add.at(counts, (rows, yeo.ravel()[keep]), 1)
    return counts


def centroids(aal_img, codes):
    aal = np.asarray(aal_img.dataobj)
    return np.array([nib.affines.apply_affine(aal_img.affine, np.argwhere(aal == c).mean(0)) for c in codes])


def pool_hemispheres(counts, names):
    """Sum the counts of each *_L/*_R pair; unpaired regions (vermis) are unchanged."""
    pooled = counts.copy()
    index = {n: i for i, n in enumerate(names)}
    for i, n in enumerate(names):
        if n.endswith("_L") and n[:-2] + "_R" in index:
            j = index[n[:-2] + "_R"]
            pooled[i] = pooled[j] = counts[i] + counts[j]
    return pooled


def assign(counts, min_coverage):
    total = counts.sum(1)
    cortical = counts[:, 1:]
    in_mask = cortical.sum(1)
    coverage = in_mask / np.maximum(total, 1)
    best = cortical.argmax(1) + 1
    order = np.argsort(-cortical, axis=1)
    second = order[:, 1] + 1
    purity = cortical.max(1) / np.maximum(in_mask, 1)
    second_share = np.take_along_axis(cortical, order[:, 1:2], 1)[:, 0] / np.maximum(in_mask, 1)
    net = np.where(coverage >= min_coverage, best, 0)
    return net, coverage, purity, second, second_share


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aal-dir", required=True)
    p.add_argument("--yeo", required=True, help="Yeo_JNeurophysiol11_MNI152 directory")
    p.add_argument("--min-coverage", type=float, default=0.3)
    p.add_argument("--no-symmetric", action="store_true", help="assign each hemisphere separately")
    p.add_argument("--compare", help="optional .npy with an existing 116-length assignment")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    aal_img, labels = load_aal(a.aal_dir)
    codes = [c for c, _ in labels]
    names = [n for _, n in labels]
    # The liberal mask is meant for volumetric overlap; the thin one is a 1-voxel cortical ribbon.
    yeo_img = nib.load(os.path.join(a.yeo, "Yeo2011_7Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz"))

    raw = overlap_counts(aal_img, codes, yeo_img)
    raw_cov = raw[:, 1:].sum(1) / np.maximum(raw.sum(1), 1)
    below, above = raw_cov[raw_cov < a.min_coverage], raw_cov[raw_cov >= a.min_coverage]
    print(f"coverage gap: max below cut-off {below.max():.3f}, min above {above.min():.3f} (cut-off {a.min_coverage})")
    counts = raw if a.no_symmetric else pool_hemispheres(raw, names)
    net, cov, pur, sec, sec_share = assign(counts, a.min_coverage)
    frac = counts[:, 1:] / np.maximum(counts[:, 1:].sum(1, keepdims=True), 1)
    xyz = centroids(aal_img, codes)
    old = np.load(a.compare) if a.compare else None

    with open(a.out, "w") as f:
        f.write("# AAL-116, SPM12 release (Tzourio-Mazoyer et al., 2002), as distributed by nilearn; rows sorted by label code.\n")
        f.write("# x,y,z: MNI centroid (mm) of the region in that volume.\n")
        f.write("# yeo7: Yeo et al. (2011) 7 networks (MNI152 liberal mask), majority vote over 1 mm voxels"
                f"{'' if a.no_symmetric else ', left/right pairs pooled'};\n")
        f.write(f"#   0 = Sub, used when coverage (share of region inside the Yeo cortical mask) < {a.min_coverage}.\n")
        f.write("#   frac_*: share of the region's in-mask voxels in each network. Built by scripts/build_aal116_yeo7.py.\n")
        f.write("index,label,code,x,y,z,yeo7,coverage,purity,runner_up,runner_up_share,"
                + ",".join("frac_" + n for n in YEO_NAMES[1:]) + "\n")
        for i, (c, name) in enumerate(labels):
            f.write(f"{i},{name},{c},{xyz[i,0]:.1f},{xyz[i,1]:.1f},{xyz[i,2]:.1f},{net[i]},"
                    f"{cov[i]:.3f},{pur[i]:.3f},{sec[i]},{sec_share[i]:.3f},"
                    + ",".join(f"{v:.3f}" for v in frac[i]) + "\n")

    print(f"networks: " + ", ".join(f"{YEO_NAMES[k]}={int((net == k).sum())}" for k in range(8)))
    weak = np.where((net > 0) & (pur < 0.5))[0]
    print(f"cortical regions with purity < 0.5: {len(weak)}")
    for i in weak:
        print(f"   {labels[i][1]:22s} {YEO_NAMES[net[i]]:4s} {pur[i]:.2f}  (next {YEO_NAMES[sec[i]]} {sec_share[i]:.2f})")
    border = np.where((cov > 0.2) & (cov < 0.8))[0]
    print("regions with partial cortical coverage (0.2-0.8):")
    for i in border:
        print(f"   {labels[i][1]:22s} coverage {cov[i]:.2f} -> {YEO_NAMES[net[i]]}")
    if old is not None:
        diff = np.where(old != net)[0]
        print(f"differs from {os.path.basename(a.compare)} for {len(diff)}/116 regions:")
        for i in diff:
            print(f"   {labels[i][1]:22s} {YEO_NAMES[old[i]]:4s} -> {YEO_NAMES[net[i]]:4s} (purity {pur[i]:.2f}, coverage {cov[i]:.2f})")


if __name__ == "__main__":
    main()
