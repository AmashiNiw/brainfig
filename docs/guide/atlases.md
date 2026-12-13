# Atlases

| `Atlas.load(...)` | ROIs | Networks | Source |
|---|---|---|---|
| `"aal116"` | 116 | Sub + Yeo-7 (8) | AAL-116 SPM12, mapped onto Yeo-7 by voxel overlap (below) |
| `"schaefer100"` | 100 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"schaefer200"` | 200 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"schaefer400"` | 400 | Yeo-7 | Schaefer et al. (2018), 7-network order |
| `"harvardoxford110"` | 110 | Sub + Yeo-7 (8) | Harvard-Oxford cortex (96, lateralized) + 14 deep grey structures, 25% maps, by voxel overlap |
| `"power264"` | 264 | Sub + Yeo-7 (8) | Power et al. (2011) ROIs as 5 mm spheres, by voxel overlap |

All use the same network names (`VS`, `SM`, `dAtt`, `vAtt`, `LM`, `FP`, `DMN`) and colours, so merges, orders and palettes carry over between atlases. Schaefer parcels name their own network (`LH_Vis_1`), so their tables need no mapping; `scripts/build_schaefer.py` writes them from the parcellation's label list and volume, with each parcel's centre of mass (moved inside the parcel when it falls outside) as its coordinate. Rows follow the label codes, which is the ROI order of `NiftiLabelsMasker` time series. Brain views fetch the labels volume through nilearn on first use.

Harvard-Oxford and Power get their networks the same way as AAL (below), with `scripts/build_yeo7_overlap.py`. Harvard-Oxford codes 1–96 are FSL's lateralized cortical labels and 100 + value the subcortical ones (thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens; they win where they overlap cortex), so `bf.brain.atlas_image(atlas)` is the volume to give `NiftiLabelsMasker`. Power ROIs have no volume of their own: brain views draw 5 mm spheres around the published coordinates, and small spheres that lie mostly outside the Yeo mask are placed by the AAL region they fall in (cerebellum, thalamus, striatum → `Sub`; e.g. a lingual-gyrus sphere → `VS`). The `assigned_by` column says which rule placed each sphere.

Any other parcellation works through {meth}`Atlas.from_assignment <brainfig.Atlas.from_assignment>` (see {doc}`plots`).

## Atlases you build yourself: Brainnetome, HCP-MMP

Some atlases come with terms that keep them out of an MIT package, so brainfig ships the method instead of the table. Download the atlas yourself, under its own terms, and build the same kind of table from its labels volume and a list of `code name` lines (a FreeSurfer-style LUT, CSV or TSV):

```bash
python scripts/build_yeo7_overlap.py volume --volume BN_Atlas_246_1mm.nii.gz --labels BN_Atlas_246_LUT.txt \
    --name Brainnetome-246 --yeo $FREESURFER_HOME/average/Yeo_JNeurophysiol11_MNI152 --out brainnetome246.csv
```

```python
atlas = bf.Atlas.from_table("brainnetome246.csv", volume="BN_Atlas_246_1mm.nii.gz")
```

- **Brainnetome 246** (Fan et al., 2016): `BN_Atlas_246_1mm.nii.gz` and `BN_Atlas_246_LUT.txt` from [atlas.brainnetome.org](https://atlas.brainnetome.org/download.html), after registering; non-commercial use, attribution and share-alike.
- **HCP-MMP 360** (Glasser et al., 2016) is a surface parcellation. Its MNI volume ([Horn, figshare](https://figshare.com/articles/dataset/HCP-MMP1_0_projected_on_MNI2009a_GM_volumetric_in_NIfTI_format/3501911)) is an approximation its author asks to be used with care. If a volume gives both hemispheres the same code, add `--split-hemispheres --out-volume hcpmmp_split.nii.gz`, which splits every label at x = 0 into `L_`/`R_` regions, and pass that volume to `from_table`.

Left/right pairs are found from the names (`L_x`/`R_x`, `x_L`/`x_R`, `Left x`/`Right x`, `lh.x`/`rh.x`) and share a network. The build reproduces the bundled AAL and Harvard-Oxford tables exactly from their volumes. Splitting the unsplit Harvard-Oxford map at x = 0 gives FSL's lateralized networks for all 96 regions. Neither Brainnetome nor HCP-MMP was built here, so check the coverage summary the script prints.

## The AAL-116 network table

`src/brainfig/data/aal116.csv` is built by `scripts/build_aal116_yeo7.py` from voxel overlap between the AAL-116 SPM12 volume (as fetched by `nilearn.datasets.fetch_atlas_aal`) and the Yeo et al. (2011) 7-network MNI152 volume (liberal mask, shipped with FreeSurfer):

- each region gets the Yeo network holding most of its 1 mm voxels; left/right pairs are pooled so both hemispheres agree;
- regions with less than 30% of their voxels in the Yeo cortical mask are `Sub`. Every subcortical, cerebellar, hippocampal and amygdala region has coverage ≤ 0.17 and every cortical region ≥ 0.43, so the cut-off is not sensitive;
- `purity`, `runner_up` and the `frac_*` columns record how clear each assignment is. Twelve cortical regions have purity below 0.5 (e.g. precuneus 0.37 DMN vs 0.31 dAtt), which is a limit of mapping a coarse anatomical atlas onto functional networks.
