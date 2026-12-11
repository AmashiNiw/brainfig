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

    # ---------------------------------------------------------------- construction
    @classmethod
    def load(cls, name: str = "aal116", networks: str = "yeo7") -> "Atlas":
        """Load a bundled atlas. Available: ``"aal116"`` with ``networks="yeo7"``.

        The AAL-116 network table is built from voxel overlap with the Yeo et al. (2011)
        7-network atlas, with a ``Sub`` network for subcortex and cerebellum; see
        ``scripts/build_aal116_yeo7.py`` and the header of ``data/aal116.csv``.
        """
        if name.lower() != "aal116" or networks != "yeo7":
            raise ValueError(f"no bundled atlas {name!r} with networks {networks!r}")
        with open(os.path.join(_DATA, "aal116.csv")) as f:
            rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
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
        )

    @classmethod
    def from_assignment(cls, assignment, network_names: Sequence[str],
                        network_colors: Optional[Sequence[str]] = None,
                        labels: Optional[Sequence[str]] = None, coords=None,
                        network_fullnames: Optional[Sequence[str]] = None,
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
                   coords=None if coords is None else np.asarray(coords, float))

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
