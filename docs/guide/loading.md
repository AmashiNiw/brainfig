# Loading matrices

{func}`~brainfig.load_matrix` replaces the loading code at the top of each notebook.
It checks the size against the atlas and says whether the matrix is directed:

```python
fc = bf.load_matrix("sub-01_AAL116_correlation_matrix.mat", atlas)
# <Connectivity 116 x 116, undirected (symmetric), AAL-116 / Yeo-7; from sub-01_AAL116_correlation_matrix.mat:data>

pd = bf.load_matrix("patients/sub-*/sub-*_AAL116_correlation_matrix.mat", atlas)   # one file per subject
pd.subjects                  # ("sub-01", "sub-02", ...) from the BIDS sub- entity, else the file names
pd.subject("sub-02")         # one subject
ctrl = bf.load_matrix("dataset_FC/Control/X.npy", atlas)                       # (subjects, N, N) stack

A = bf.load_matrix("A_fc_to_sc_mean.npy", atlas)
A.directed                   # True: plot_circle_chord then draws both directions
```

| Source | Notes |
|---|---|
| `.mat` | Needs scipy (`pip install "brainfig[mat]"`); MATLAB v7.3 files also need h5py. A file with several variables needs `key=`, unless only one has the atlas size. Cell arrays of matrices become stacks. |
| `.npy`, `.npz` | An `.npz` with several arrays is handled as `.mat` is. |
| `.csv`, `.tsv`, `.txt` | Comma, tab or space separated. ROI labels are allowed as a header row and/or first column. If the labels are the atlas labels in another order, rows and columns are put in atlas order. |
| list of files or glob pattern | Loaded as a stack of subjects. |
| array | `(N, N)`, `(subjects, N, N)`, or `(N, N, subjects)` as MATLAB stores stacks. |
| nilearn `ConnectivityMeasure` | Its output, square or `vectorize=True` (unpacked using `measure=cm` or the atlas size), or the fitted measure itself for its `mean_`. |

The result, a {class}`~brainfig.Connectivity`, works wherever an array does (`np.asarray(fc)`, `fc.mean(0)`, `ctrl - pd`).
- `directed=False` requires a symmetric matrix and raises otherwise.
- `directed=True` treats a symmetric matrix as directed.
- `fc.notes` lists what the loader changed or found: moved axes, reordered labels, NaNs.

Two mistakes raise with a hint:
- A matrix of the wrong size names the bundled atlas it would fit.
- A time series (time × ROIs) points to `ConnectivityMeasure`.

The symmetry check scales with the values ({func}`~brainfig.is_directed`). So a matrix of tiny asymmetric values, such as 1e-9 coupling differences, is not mistaken for a symmetric one, which `np.allclose`'s fixed tolerance would do.
