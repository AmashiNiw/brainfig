"""Rebuild the GM-SSFuse interaction figures (fig2, fig2b, fig4, chords) with brainfig.

Checks the numbers against the original notebook code
(brain-fc-sc/res/interaction_analysis_all_datasets.ipynb), then renders each figure twice:
with the hand-built yeo8 assignment the paper used, and with the bundled data-driven one.

  python reproduce_brain_fc_sc.py --root ~/brain-fc-sc/res --legacy ~/brain-fc-sc/res/yeo8_aal116.npy --out out/
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import brainfig as bf  # noqa: E402

DATASETS = {"HCP": (None, "Fluid Cognition"), "PPMI": ("PD", "Parkinson's Disease"),
            "ADNI": ("AD", "Alzheimer's Disease"), "COBRE": ("SZ", "Schizophrenia")}
NAMES = ["Sub", "VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN"]


# --- original notebook code, kept verbatim for the comparison --------------------------
def nb_network_coupling_matrix(W_norm, module_assign):
    P = len(module_assign)
    C = np.zeros((P, P))
    for p, src in enumerate(module_assign):
        for q, tgt in enumerate(module_assign):
            if len(src) and len(tgt):
                C[p, q] = W_norm[np.ix_(src, tgt)].mean()
    return C


def load(root, ds):
    folder = os.path.join(root, f"interaction_analysis_{ds}")
    out = {}
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if f.endswith(".npy"):
            out[f[:-4]] = np.load(os.path.join(folder, f))
    return out


def check(mats, legacy_assign, atlas):
    module_assign = [np.where(legacy_assign == k)[0] for k in range(8)]
    roi_module = np.zeros(116, int)
    for k, idx in enumerate(module_assign):
        roi_module[idx] = k
    nb_order = np.argsort(roi_module)
    lines = [f"  notebook sort order == brainfig order: {np.array_equal(nb_order, atlas.order)}"
             + ("" if np.array_equal(nb_order, atlas.order) else
                f" (same network blocks: {np.array_equal(roi_module[nb_order], roi_module[atlas.order])})")]
    for key in ("W_diag_n", "W_attn_n", "W_ssm_n"):
        if key in mats:
            W = mats[key]
            d = np.abs(nb_network_coupling_matrix(W, module_assign) - bf.network_matrix(W, atlas)).max()
            r = np.abs(W[np.ix_(nb_order, nb_order)] - bf.reorder(W, atlas)).max() \
                if np.array_equal(nb_order, atlas.order) else float("nan")
            lines.append(f"  {key}: network matrix max|diff| = {d:.2e}; reordered matrix max|diff| = {r:.2e}")
    return lines


def figures(mats, ds, atlas, tag, out):
    dk, dlabel = DATASETS[ds]
    trio = [(mats.get(k), t) for k, t in (("W_diag_n", "Simple"), ("W_attn_n", "Attention"),
                                          ("W_ssm_n", "Proposed SSM"))]
    if all(W is not None for W, _ in trio):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
        for ax, (W, t) in zip(axes, trio):
            bf.plot_matrix(W, atlas, ax=ax, vmin=0, vmax=1, title=t, cbar_label="|w_ij|",
                           xlabel="FC region (by network)", ylabel="SC region (by network)", fontsize=14)
        fig.suptitle(ds, fontsize=20)
        bf.savefig(fig, f"{out}/{tag}/fig2_coupling_{ds}", formats=("png",), dpi=150)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        for ax, (W, t) in zip(axes, trio):
            bf.plot_network_matrix(W, atlas, ax=ax, title=t, cbar_label="mean |w_ij|",
                                   xlabel="Target FC network", ylabel="Source SC network")
        fig.suptitle(ds, fontsize=20)
        bf.savefig(fig, f"{out}/{tag}/fig2b_network_{ds}", formats=("png",), dpi=150)
    if dk and f"W_ctrl_{dk}" in mats and f"W_patient_{dk}" in mats:
        fig, axes, _ = bf.plot_group_difference(mats[f"W_ctrl_{dk}"], mats[f"W_patient_{dk}"], atlas,
                                                labels=("Healthy Controls", "Patients"),
                                                diff_label="Difference (Patient − HC)", title=dlabel,
                                                xlabel="FC region (by network)", ylabel="SC region (by network)")
        bf.savefig(fig, f"{out}/{tag}/fig4_disruption_{dk}_{ds}", formats=("png",), dpi=150)
    plt.close("all")


def chords(all_mats, atlas, tag, out, top_pct):
    avail = [ds for ds in DATASETS if "W_ssm_n" in all_mats[ds]]
    fig, axes = plt.subplots(1, len(avail), figsize=(5 * len(avail), 5.6))
    for i, (ax, ds) in enumerate(zip(np.atleast_1d(axes), avail)):
        bf.plot_chord(all_mats[ds]["W_ssm_n"], atlas, ax=ax, top_pct=top_pct,
                      title=f"({'abcd'[i]}) {DATASETS[ds][1]}", fontsize=9)
    bf.savefig(fig, f"{out}/{tag}/chords_ssm_top{top_pct:g}pct", formats=("png", "pdf"), dpi=200)
    plt.close("all")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--legacy", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top-pct", type=float, default=2.0)
    a = p.parse_args()

    legacy_assign = np.load(a.legacy).astype(int)
    legacy = bf.Atlas.from_assignment(legacy_assign, NAMES, bf.GMSSFUSE_COLORS, name="AAL-116 / hand yeo8")
    new = bf.Atlas.load("aal116")
    print("legacy:", legacy)
    print("data-driven:", new)

    all_mats = {}
    for ds in DATASETS:
        mats = load(a.root, ds)
        bad = [k for k, v in mats.items() if v.shape != (116, 116)]
        for k in bad:
            print(f"  {ds}/{k}: shape {mats.pop(k).shape}, skipped")
        all_mats[ds] = mats
        print(f"{ds}: {sorted(mats)}")
        print("\n".join(check(mats, legacy_assign, legacy)))
        figures(mats, ds, legacy, "legacy_mapping", a.out)
        figures(mats, ds, new, "data_driven_mapping", a.out)
    chords(all_mats, legacy, "legacy_mapping", a.out, a.top_pct)
    chords(all_mats, new, "data_driven_mapping", a.out, a.top_pct)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
