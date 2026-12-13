"""Load connectivity matrices from the usual sources.

:func:`load_matrix` reads a ``.mat``, ``.csv``/``.tsv``/``.txt``, ``.npy`` or ``.npz`` file, an
array, nilearn's ``ConnectivityMeasure`` output (square or vectorized) or a fitted
``ConnectivityMeasure``, or many single-subject files (a list or a glob pattern) as a stack of
subjects. It checks the size against the atlas and says whether the matrix is directed.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from .atlas import Atlas

TEXT_SUFFIXES = (".csv", ".tsv", ".txt")
SUFFIXES = (".mat", ".npy", ".npz") + TEXT_SUFFIXES


@dataclass(eq=False, repr=False)
class Connectivity(NDArrayOperatorsMixin):
    """A loaded matrix, or a stack of subjects' matrices.

    Use it wherever brainfig or numpy expects an array: ``np.asarray(m)`` is ``m.data``,
    indexing, arithmetic and array methods (``m.mean(0)``, ``m.T``) give plain arrays.

    ``data``
        ``(N, N)``, or ``(n_subjects, N, N)`` for a stack
    ``directed``
        False when every matrix is symmetric (up to rounding)
    ``atlas``
        the atlas the size was checked against, if any
    ``subjects``
        subject names of a stack loaded from files, else None
    ``source``
        where it came from
    ``notes``
        what the loader changed or noticed (axis moves, reordering, NaNs)
    """

    data: np.ndarray
    directed: bool
    atlas: Optional[Atlas] = None
    subjects: Optional[tuple] = None
    source: str = ""
    notes: tuple = ()

    @property
    def is_stack(self) -> bool:
        return self.data.ndim == 3

    @property
    def n_subjects(self) -> int:
        return self.data.shape[0] if self.is_stack else 1

    @property
    def n_rois(self) -> int:
        return self.data.shape[-1]

    def subject(self, k) -> "Connectivity":
        """One subject of a stack, by position or by name."""
        if not self.is_stack:
            raise ValueError("not a stack of subjects")
        if isinstance(k, str):
            if not self.subjects or k not in self.subjects:
                raise KeyError(f"no subject {k!r}")
            k = self.subjects.index(k)
        name = self.subjects[k] if self.subjects else str(k)
        W = self.data[k]
        return Connectivity(W, is_directed(W), self.atlas, None, f"{self.source} [{name}]", self.notes)

    def __array__(self, dtype=None, copy=None):
        return self.data if dtype is None else self.data.astype(dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        inputs = tuple(x.data if isinstance(x, Connectivity) else x for x in inputs)
        return getattr(ufunc, method)(*inputs, **kw)

    def __getitem__(self, key):
        return self.data[key]

    def __getattr__(self, name):  # array attributes and methods: shape, dtype, mean, T, ...
        if name.startswith("__") or name in ("data", "directed"):
            raise AttributeError(name)
        return getattr(self.data, name)

    def __repr__(self):
        n = self.n_rois
        size = (f"{self.n_subjects} subjects x {n} x {n}" if self.is_stack else f"{n} x {n}")
        parts = [size, "directed" if self.directed else "undirected (symmetric)"]
        if self.atlas is not None:
            parts.append(self.atlas.name)
        out = f"<Connectivity {', '.join(parts)}; from {self.source}>"
        return out + "".join(f"\n  note: {s}" for s in self.notes)


def is_directed(W, rtol: float = 1e-5) -> bool:
    """True if a square matrix (or any matrix of a stack) is not symmetric, up to rounding."""
    W = np.asarray(W, float)
    if W.ndim < 2 or W.shape[-1] != W.shape[-2]:
        raise ValueError(f"not a square matrix or stack: shape {W.shape}")
    finite = np.isfinite(W)
    scale = np.abs(W[finite]).max() if finite.any() else 0.0
    return not np.allclose(W, np.swapaxes(W, -1, -2), rtol=rtol, atol=1e-6 * scale, equal_nan=True)


def load_matrix(source, atlas: Optional[Atlas] = None, key: Optional[str] = None,
                directed: Optional[bool] = None, measure=None, subjects=None) -> Connectivity:
    """Load a connectivity matrix, or a stack of subjects, and check it against ``atlas``.

    ``source`` is one of

    * a file: ``.mat`` (MATLAB, including v7.3 with h5py), ``.npy``, ``.npz``, or a ``.csv``,
      ``.tsv`` or whitespace-separated ``.txt`` table, optionally with ROI labels as a header
      row and/or first column. A file with several arrays needs ``key=``, unless only one has
      the atlas size.
    * several single-subject files, as a list of paths or a glob pattern such as
      ``"sub-*/sub-*_AAL116_correlation_matrix.mat"``, loaded as a stack. Subject names come
      from the BIDS ``sub-`` entity, else from the file names (see ``.subjects``).
    * an array: ``(N, N)``, a stack ``(n_subjects, N, N)`` (subjects last, as MATLAB stores
      them, is moved first), or nilearn's vectorized ``ConnectivityMeasure`` output
      (``vectorize=True``), which is unpacked using ``measure=`` or the atlas size.
    * a fitted nilearn ``ConnectivityMeasure``: its ``mean_`` matrix.

    The ROI count must match ``atlas``. When a text table's labels are the atlas labels in
    another order, rows and columns are put in atlas order. ``directed`` is detected (any
    asymmetry beyond rounding); pass ``directed=False`` to require a symmetric matrix, or
    ``directed=True`` to treat a symmetric one as directed. Returns a :class:`Connectivity`.
    """
    n = atlas.n_rois if atlas is not None else None
    labels, notes, names = None, [], None
    paths = _paths(source)
    if paths is not None:
        arrays = []
        for p in paths:
            a, _, src = _read_file(p, key, n)
            a = _as_matrices(a, n, measure, notes=[], what=src)
            if a.ndim != 2:
                raise ValueError(f"{src} holds a stack {a.shape}; load it on its own")
            if arrays and a.shape != arrays[0].shape:
                raise ValueError(f"{src} is {a.shape}, but {paths[0]} is {arrays[0].shape}")
            arrays.append(a)
        data = np.stack(arrays)
        names = tuple(subjects) if subjects is not None else _subject_names(paths)
        src = f"{len(paths)} files ({source if isinstance(source, str) else paths[0] + ', ...'})"
    elif _is_path(source):
        a, labels, src = _read_file(os.fspath(source), key, n)
        data = _as_matrices(a, n, measure, notes, src)
    elif _is_measure(source):
        if not hasattr(source, "mean_"):
            raise ValueError("the ConnectivityMeasure is not fitted; call fit or fit_transform first")
        measure = measure or source
        src = f"ConnectivityMeasure(kind={getattr(source, 'kind', '?')!r}).mean_"
        data = _as_matrices(np.asarray(source.mean_), n, measure, notes, src)
    else:
        src = "array"
        data = _as_matrices(np.asarray(source), n, measure, notes, src)

    if data.ndim == 3 and subjects is not None and names is None:
        names = tuple(subjects)
    if names is not None and len(names) != len(data):
        raise ValueError(f"{len(names)} subject names for {len(data)} matrices")
    if atlas is not None:
        if data.shape[-1] != n:
            raise ValueError(f"{src}: {data.shape[-1]} x {data.shape[-1]} matrix does not match "
                             f"{atlas.name} ({n} ROIs). {_size_hint(data.shape[-1])}")
        if labels is not None:
            data = _to_atlas_order(data, labels, atlas, notes)
    n_nan = int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
    if n_nan:
        notes.append(f"{n_nan} NaN values")

    asym = is_directed(data)
    if directed is False and asym:
        d = np.nanmax(np.abs(data - np.swapaxes(data, -1, -2)))
        raise ValueError(f"{src} is not symmetric (largest |W - W.T| = {d:.3g}); "
                         "it is directed, or needs symmetrizing, e.g. (W + W.T) / 2")
    return Connectivity(data, asym if directed is None else bool(directed), atlas, names, src, tuple(notes))


# ---------------------------------------------------------------------- sources
def _is_path(x) -> bool:
    return isinstance(x, (str, os.PathLike))


def _is_measure(x) -> bool:
    return any(c.__name__ == "ConnectivityMeasure" for c in type(x).__mro__)


def _paths(source):
    """The file list for a multi-file source (list of paths or glob pattern), else None."""
    if isinstance(source, (list, tuple)) and source and all(_is_path(p) for p in source):
        paths = [os.fspath(p) for p in source]
    elif isinstance(source, str) and any(c in source for c in "*?[") and not os.path.exists(source):
        paths = sorted(glob.glob(source))
        if not paths:
            raise FileNotFoundError(f"no files match {source!r}")
    else:
        return None
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"no such file: {missing[0]}")
    return paths


def _subject_names(paths) -> tuple:
    ids = [re.search(r"sub-[A-Za-z0-9]+", p) for p in paths]
    if all(ids) and len({m.group() for m in ids}) == len(paths):
        return tuple(m.group() for m in ids)
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    if len(set(stems)) < len(stems):  # same file name in per-subject folders
        return tuple(os.path.basename(os.path.dirname(os.path.abspath(p))) for p in paths)
    if len(stems) > 1:  # drop the shared tail, from a separator on: "_AAL116_fc"
        tail = os.path.commonprefix([s[::-1] for s in stems])[::-1]
        cuts = [tail.find(c) for c in "_-." if c in tail]
        if cuts:
            tail = tail[min(cuts):]
            if all(len(s) > len(tail) for s in stems):
                stems = [s[:-len(tail)] for s in stems]
    return tuple(stems)


def _read_file(path: str, key, n):
    """``(array, labels or None, description)`` for one file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False), None, path
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            k = _pick({f: z[f] for f in z.files}, key, path, n)
            return z[k], None, f"{path}:{k}"
    if ext == ".mat":
        arrays = _read_mat(path)
        k = _pick(arrays, key, path, n)
        return arrays[k], None, f"{path}:{k}"
    if ext in TEXT_SUFFIXES:
        a, labels = _read_text(path)
        return a, labels, path
    raise ValueError(f"cannot read {path}: expected one of {', '.join(SUFFIXES)}")


def _read_mat(path: str) -> dict:
    try:
        from scipy.io import loadmat
    except ImportError as e:
        raise ImportError("reading .mat files needs scipy (pip install scipy)") from e
    try:
        d = loadmat(path)
    except NotImplementedError:  # MATLAB v7.3 is HDF5
        try:
            import h5py
        except ImportError as e:
            raise ImportError(f"{path} is a MATLAB v7.3 file; reading it needs h5py (pip install h5py)") from e
        with h5py.File(path, "r") as f:  # h5py gives MATLAB's axes reversed
            return {k: np.asarray(f[k]).T for k in f if isinstance(f[k], h5py.Dataset)}
    out = {}
    for k, v in d.items():
        if k.startswith("__") or not isinstance(v, np.ndarray):
            continue
        if v.dtype == object:  # cell array of per-subject matrices
            cells = [np.asarray(c) for c in v.ravel()]
            if cells and all(c.dtype != object and c.shape == cells[0].shape for c in cells):
                v = np.stack(cells)
            else:
                continue
        if np.issubdtype(v.dtype, np.number) or v.dtype == bool:
            out[k] = v
    return out


def _pick(arrays: dict, key, path, n):
    if key is not None:
        if key not in arrays:
            raise KeyError(f"{path} has no array {key!r}; it has {_describe(arrays)}")
        return key
    if not arrays:
        raise ValueError(f"{path} holds no numeric arrays")
    if len(arrays) == 1:
        return next(iter(arrays))
    if n is not None:
        fits = [k for k, v in arrays.items() if v.ndim >= 2 and list(v.shape).count(n) >= 2]
        if len(fits) == 1:
            return fits[0]
    raise ValueError(f"{path} holds several arrays ({_describe(arrays)}); choose one with key=")


def _describe(arrays: dict) -> str:
    return ", ".join(f"{k} {tuple(v.shape)}" for k, v in arrays.items())


def _number(s: str):
    s = s.strip()
    if s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return None


def _read_text(path: str):
    """A matrix from a delimited text table, with optional header row and label column."""
    with open(path, newline="") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path} is empty")
    first = lines[0]
    delim = "," if "," in first else "\t" if "\t" in first else None
    rows = list(csv.reader(lines, delimiter=delim)) if delim else [ln.split() for ln in lines]
    rows = [[c.strip() for c in r] for r in rows]
    header = None
    if any(_number(c) is None for c in rows[0][1:]) or (len(rows[0]) == 1 and _number(rows[0][0]) is None):
        header, rows = rows[0], rows[1:]
    index = None
    if rows and any(_number(r[0]) is None for r in rows):
        index, rows = [r[0] for r in rows], [r[1:] for r in rows]
    if header is not None and rows and len(header) == len(rows[0]) + 1:
        header = header[1:]  # the corner cell above the label column
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"{path}: rows have different numbers of values ({sorted(widths)})")
    values = [[_number(c) for c in r] for r in rows]
    bad = next(((i, c) for i, r in enumerate(values) for c, v in zip(rows[i], r) if v is None), None)
    if bad:
        raise ValueError(f"{path}: cannot read {bad[1]!r} as a number")
    return np.array(values, float), header or index


# ---------------------------------------------------------------------- shapes
def _as_matrices(a: np.ndarray, n, measure, notes: list, what: str) -> np.ndarray:
    """``(N, N)`` or ``(S, N, N)`` from a square, stacked or vectorized array."""
    if a.dtype == object:
        raise ValueError(f"{what} is not a numeric array")
    if a.ndim == 3:
        if a.shape[1] == a.shape[2] and (n is None or a.shape[1] == n):
            return a
        if a.shape[0] == a.shape[1] and (n is None or a.shape[0] == n):
            notes.append(f"subjects were on the last axis {a.shape}; moved first")
            return np.moveaxis(a, -1, 0)
        raise ValueError(f"{what}: cannot find two ROI axes of equal size in shape {a.shape}"
                         + (f" for {n} ROIs. {_size_hint(None, a.shape)}" if n else ""))
    if a.ndim == 2 and a.shape[0] == a.shape[1]:
        return a
    if a.ndim in (1, 2):
        out = _unvectorize(a, n, measure, what)
        if out is not None:
            notes.append(f"unpacked from nilearn's vectorized form {a.shape}")
            return out
        if a.ndim == 2:
            t, r = a.shape
            raise ValueError(f"{what}: a {t} x {r} array is not a connectivity matrix. If it is a "
                             f"time series ({t} time points x {r} ROIs), compute connectivity first, "
                             "e.g. with nilearn's ConnectivityMeasure, and load its output")
    raise ValueError(f"{what}: expected a square matrix or a stack, got shape {a.shape}")


def _unvectorize(v: np.ndarray, n, measure, what):
    """Undo nilearn's ``sym_matrix_to_vec`` (lower triangle, row by row, diagonal / sqrt 2)."""
    k = v.shape[-1]
    sizes = {}  # with diagonal -> n
    for with_diag in (True, False):
        m = (np.sqrt(8 * k + 1) - 1) / 2 if with_diag else (np.sqrt(8 * k + 1) + 1) / 2
        if abs(m - round(m)) < 1e-9 and round(m) > 1:
            sizes[with_diag] = int(round(m))
    if not sizes:
        return None
    if measure is not None and hasattr(measure, "discard_diagonal"):
        with_diag = not measure.discard_diagonal
    elif n is not None:
        matches = [d for d, m in sizes.items() if m == n]
        if not matches:
            return None
        with_diag = matches[0]
    else:
        raise ValueError(f"{what}: shape {v.shape} looks like nilearn's vectorized output; pass "
                         "atlas= or measure= (the ConnectivityMeasure) to unpack it")
    if with_diag not in sizes:
        return None
    m = sizes[with_diag]
    rows, cols = np.tril_indices(m, 0 if with_diag else -1)
    vals = np.array(v, float)
    if with_diag:
        vals[..., rows == cols] *= np.sqrt(2)
    out = np.zeros(v.shape[:-1] + (m, m))
    out[..., rows, cols] = vals
    out[..., cols, rows] = vals
    return out


def _to_atlas_order(data, labels, atlas: Atlas, notes: list):
    labels = list(labels)
    want = list(atlas.labels)
    if labels == want or len(labels) != len(want) or len(set(labels)) != len(labels) \
            or set(labels) != set(want):
        return data
    perm = [labels.index(lab) for lab in want]
    notes.append("rows and columns put in atlas order (the file's labels were in another order)")
    return data[..., perm, :][..., :, perm]


def _size_hint(n, shape=None) -> str:
    if shape is not None:
        return "Expected (N, N), (subjects, N, N) or (N, N, subjects)."
    fits = [a for a in Atlas.available() if Atlas.load(a).n_rois == n]
    if fits:
        return f"It matches {' or '.join(fits)}."
    return f"No bundled atlas has {n} ROIs; see Atlas.from_table for your own."
