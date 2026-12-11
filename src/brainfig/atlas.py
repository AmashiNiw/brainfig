"""Atlases: ROI labels, coordinates and network assignments, so plots never hard-code them."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .style import YEO7_COLORS, SUB_COLOR

_DATA = os.path.join(os.path.dirname(__file__), "data")

YEO8_NAMES = ("Sub", "VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN")
YEO8_FULLNAMES = ("Subcortical/Cerebellar", "Visual", "Somatomotor", "Dorsal Attention",
                  "Ventral Attention", "Limbic", "Frontoparietal", "Default Mode")


SCHAEFER_SIZES = (100, 200, 400)


def _read_table(key: str) -> list:
    path = os.path.join(_DATA, f"{key}.csv")
    if not os.path.exists(path):
        raise ValueError(f"the {key} table is not bundled in this install")
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


@dataclass(frozen=True)
class Atlas:
    """A parcellation with one network label per ROI.

    ``networks[i]`` is the index into ``network_names`` of ROI ``i``. Rows and columns of
    every matrix passed to a plot are assumed to follow the atlas ROI order.
    """

    name: str
    labels: tuple
    networks: np.ndarray
    network_names: tuple
    network_colors: tuple
    network_fullnames: Optional[tuple] = None
    coords: Optional[np.ndarray] = None
    network_fractions: Optional[np.ndarray] = field(default=None, repr=False)
    codes: Optional[np.ndarray] = field(default=None, repr=False)  # label value of each ROI in the volume
    volume: Optional[str] = field(default=None, repr=False)        # labels NIfTI path, or "nilearn:..."

    def __post_init__(self):
        n = len(self.labels)
        nets = np.asarray(self.networks)
        if nets.shape != (n,):
            raise ValueError(f"networks has shape {nets.shape}, expected ({n},)")
        if not np.issubdtype(nets.dtype, np.integer):
            raise ValueError("networks must be integer indices")
        if nets.min() < 0 or nets.max() >= len(self.network_names):
            raise ValueError("network index out of range of network_names")
        if len(self.network_colors) != len(self.network_names):
            raise ValueError("need one colour per network")
        if self.coords is not None and np.asarray(self.coords).shape != (n, 3):
            raise ValueError("coords must have shape (n_rois, 3)")
        if self.codes is not None and np.asarray(self.codes).shape != (n,):
            raise ValueError("codes must have one label value per ROI")

    # ---------------------------------------------------------------- construction
    @classmethod
    def available(cls) -> tuple:
        """Names of the bundled atlases, for :meth:`load`."""
        names = ("aal116",) + tuple(f"schaefer{n}" for n in SCHAEFER_SIZES)
        return tuple(n for n in names if os.path.exists(os.path.join(_DATA, f"{n}.csv")))

    @classmethod
    def load(cls, name: str = "aal116", networks: str = "yeo7") -> "Atlas":
        """Load a bundled atlas; see :meth:`available`.

        ``"aal116"``: AAL-116 with a network table built from voxel overlap with the Yeo et al.
        (2011) 7-network atlas, plus a ``Sub`` network for subcortex and cerebellum; see
        ``scripts/build_aal116_yeo7.py`` and the header of ``data/aal116.csv``.

        ``"schaefer100"``, ``"schaefer200"``, ``"schaefer400"``: Schaefer et al. (2018)
        cortical parcellations in their 7-network order, where each parcel names its own Yeo
        network; see ``scripts/build_schaefer.py``. Network names and colours match the AAL
        table (without ``Sub``), so the same code works for both.
        """
        key = name.lower().replace("-", "").replace("_", "")
        if networks != "yeo7" or key not in cls.available():
            raise ValueError(f"no bundled atlas {name!r} with networks {networks!r}; "
                             f"have {', '.join(cls.available())} with yeo7")
        rows = _read_table(key)
        if key.startswith("schaefer"):
            names = YEO8_NAMES[1:]
            return cls(
                name=f"Schaefer-{len(rows)} / Yeo-7",
                labels=tuple(r["label"] for r in rows),
                networks=np.array([names.index(r["network"]) for r in rows]),
                network_names=names,
                network_colors=YEO7_COLORS,
                network_fullnames=YEO8_FULLNAMES[1:],
                coords=np.array([[float(r[k]) for k in "xyz"] for r in rows]),
                codes=np.array([int(r["code"]) for r in rows]),
                volume=f"nilearn:schaefer_2018:{len(rows)}:7",
            )
        frac_cols = [f"frac_{n}" for n in YEO8_NAMES[1:]]
        return cls(
            name="AAL-116 / Yeo-7",
            labels=tuple(r["label"] for r in rows),
            networks=np.array([int(r["yeo7"]) for r in rows]),
            network_names=YEO8_NAMES,
            network_colors=(SUB_COLOR,) + YEO7_COLORS,
            network_fullnames=YEO8_FULLNAMES,
            coords=np.array([[float(r[k]) for k in "xyz"] for r in rows]),
            network_fractions=np.array([[float(r[c]) for c in frac_cols] for r in rows]),
            codes=np.array([int(r["code"]) for r in rows]),
            volume="nilearn:aal_spm12",
        )

    @classmethod
    def from_assignment(cls, assignment, network_names: Sequence[str],
                        network_colors: Optional[Sequence[str]] = None,
                        labels: Optional[Sequence[str]] = None, coords=None,
                        network_fullnames: Optional[Sequence[str]] = None,
                        codes=None, volume: Optional[str] = None,
                        name: str = "custom") -> "Atlas":
        """Build an atlas from a per-ROI network index array (e.g. a saved ``.npy``)."""
        if isinstance(assignment, (str, os.PathLike)):
            assignment = np.load(assignment)
        assignment = np.asarray(assignment).astype(int)
        if network_colors is None:
            from .style import categorical
            network_colors = categorical(len(network_names))
        if labels is None:
            labels = [f"ROI-{i}" for i in range(len(assignment))]
        return cls(name=name, labels=tuple(labels), networks=assignment,
                   network_names=tuple(network_names), network_colors=tuple(network_colors),
                   network_fullnames=tuple(network_fullnames) if network_fullnames else None,
                   coords=None if coords is None else np.asarray(coords, float),
                   codes=None if codes is None else np.asarray(codes, int), volume=volume)

    def with_networks(self, assignment, network_names: Sequence[str],
                      network_colors: Optional[Sequence[str]] = None,
                      network_fullnames: Optional[Sequence[str]] = None) -> "Atlas":
        """Same ROIs, labels, coordinates and volume with a different network assignment."""
        if isinstance(assignment, (str, os.PathLike)):
            assignment = np.load(assignment)
        if network_colors is None:
            from .style import categorical
            network_colors = categorical(len(network_names))
        if network_fullnames is None and tuple(network_names) == self.network_names:
            network_fullnames = self.network_fullnames
        from dataclasses import replace
        return replace(self, networks=np.asarray(assignment).astype(int),
                       network_names=tuple(network_names), network_colors=tuple(network_colors),
                       network_fullnames=tuple(network_fullnames) if network_fullnames else None,
                       network_fractions=None)

    def merge_networks(self, groups: dict, colors: Optional[dict] = None,
                       fullnames: Optional[dict] = None) -> "Atlas":
        """Merge networks, e.g. ``{"Att": ["dAtt", "vAtt"]}``.

        The merged network takes the place of its first member; its colour is that member's
        unless given in ``colors``.
        """
        names = list(self.network_names)
        target = {}
        for new, members in groups.items():
            missing = [m for m in members if m not in names]
            if missing:
                raise ValueError(f"unknown networks {missing}; have {names}")
            for m in members:
                target[m] = new
        new_names, new_colors, new_full = [], [], []
        old_full = self.network_fullnames or self.network_names
        for i, n in enumerate(names):
            t = target.get(n, n)
            if t in new_names:
                continue
            new_names.append(t)
            new_colors.append((colors or {}).get(t, self.network_colors[i]))
            new_full.append((fullnames or {}).get(t, old_full[i] if t == n else t))
        index = {n: new_names.index(target.get(n, n)) for n in names}
        assign = np.array([index[names[k]] for k in self.networks])
        return self.with_networks(assign, new_names, new_colors, new_full)

    def reorder_networks(self, order: Sequence[str]) -> "Atlas":
        """Put networks in the given order (all names must be listed)."""
        names = list(self.network_names)
        if sorted(order) != sorted(names):
            raise ValueError(f"order must list exactly {names}")
        perm = [names.index(n) for n in order]
        inv = np.argsort(perm)
        full = self.network_fullnames
        return self.with_networks(inv[self.networks], list(order), [self.network_colors[i] for i in perm],
                                  [full[i] for i in perm] if full else None)

    def with_colors(self, colors: Sequence[str]) -> "Atlas":
        """Same atlas with a different network palette."""
        from dataclasses import replace
        return replace(self, network_colors=tuple(colors))

    # ---------------------------------------------------------------- derived layout
    @property
    def n_rois(self) -> int:
        return len(self.labels)

    @property
    def present(self) -> np.ndarray:
        """Indices of networks that have at least one ROI, in network order."""
        return np.unique(self.networks)

    @property
    def order(self) -> np.ndarray:
        """ROI permutation that groups ROIs by network (stable within a network)."""
        return np.argsort(self.networks, kind="stable")

    def members(self, network: int) -> np.ndarray:
        return np.flatnonzero(self.networks == network)

    @property
    def blocks(self):
        """``(network, start, stop)`` for each present network, in ordered ROI space."""
        sizes = np.bincount(self.networks, minlength=len(self.network_names))
        out, start = [], 0
        for k in self.present:
            out.append((int(k), start, start + int(sizes[k])))
            start += int(sizes[k])
        return out

    def check(self, W) -> np.ndarray:
        """Return ``W`` as an array, raising if it does not match the atlas size."""
        W = np.asarray(W)
        if W.ndim != 2 or W.shape != (self.n_rois, self.n_rois):
            raise ValueError(f"matrix of shape {W.shape} does not match {self.name} "
                             f"({self.n_rois} ROIs)")
        return W

    def __repr__(self):
        sizes = ", ".join(f"{self.network_names[k]}={int((self.networks == k).sum())}" for k in self.present)
        return f"Atlas({self.name!r}, {self.n_rois} ROIs: {sizes})"
