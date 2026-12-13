"""Synthetic connectomes for trying brainfig without data (used by the examples and docs)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Union

import numpy as np

from .atlas import Atlas


def synthetic(atlas: Union[str, Atlas] = "aal116", n_subjects: int = 20, effect: float = 0.12,
              network: str = "DMN", seed: int = 0) -> SimpleNamespace:
    """Seeded synthetic connectomes with network structure, for examples and tests.

    Returns a namespace with

    ``atlas``
        the :class:`~brainfig.Atlas`
    ``fc``
        ``(N, N)`` correlation-like FC: stronger inside networks and between nearby ROIs
    ``sc``
        ``(N, N)`` sparse non-negative SC that follows FC, about a third of entries zero
    ``coupling``
        ``(N, N)`` directed, non-negative SC -> FC coupling weights, max 1
    ``controls``, ``patients``
        ``(n_subjects, N, N)`` symmetric stacks; patients have connections inside
        ``network`` weaker by ``effect``
    ``importance``
        ``(N,)`` node values in ``[0, 1]``, high around the precuneus and occipital cortex

    None of it is real data; the effect sizes are made up to make the plots readable.
    """
    atlas = Atlas.load(atlas) if isinstance(atlas, str) else atlas
    if atlas.coords is None:
        raise ValueError(f"{atlas.name} has no ROI coordinates")
    rng = np.random.default_rng(seed)
    n = atlas.n_rois
    xyz = np.asarray(atlas.coords, float)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    same = atlas.networks[:, None] == atlas.networks[None]

    def sym(x):
        return (x + np.swapaxes(x, -1, -2)) / 2

    fc = sym(0.15 + 0.35 * same + 0.4 * np.exp(-d / 35) + 0.08 * rng.normal(size=(n, n)))
    fc = np.clip(fc, -1, 1)
    np.fill_diagonal(fc, 1)

    keep = np.triu(rng.random((n, n)) > 0.35, 1)
    sc = sym(np.abs(fc) * rng.gamma(2.0, 0.5, (n, n))) * (keep | keep.T)

    u = rng.random((n, 3))
    coupling = u @ rng.random((3, n)) * (0.6 + 0.4 * same) + 0.05 * rng.random((n, n))
    coupling /= coupling.max()

    base = 0.5 * fc + 0.2
    controls = sym(base + 0.1 * rng.normal(size=(n_subjects, n, n)))
    patients = sym(base + 0.1 * rng.normal(size=(n_subjects, n, n)))
    if network in atlas.network_names:
        m = atlas.members(list(atlas.network_names).index(network))
        patients[:, m[:, None], m[None, :]] -= effect

    importance = np.exp(-np.linalg.norm(xyz - [0, -55, 30], axis=1) / 45)
    importance += 0.6 * np.exp(-np.linalg.norm(xyz - [0, -85, 5], axis=1) / 25)
    return SimpleNamespace(atlas=atlas, fc=fc, sc=sc, coupling=coupling, controls=controls, patients=patients,
                           importance=importance / importance.max())
