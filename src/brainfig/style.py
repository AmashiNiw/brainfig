"""Palettes, paper presets and saving."""
from __future__ import annotations

import contextlib
import os
from typing import Iterable, Sequence

import matplotlib as mpl
import numpy as np
from matplotlib.colors import to_hex, to_rgb

# Yeo et al. (2011) network colours (from Yeo2011_7Networks_ColorLUT.txt).
YEO7_COLORS = ("#781286", "#4682B4", "#00760E", "#C43AFA", "#DCF8A4", "#E69422", "#CD3E4E")
SUB_COLOR = "#8C8C8C"

# Palette of the GM-SSFuse (MICCAI 2026) figures, for the 8-network AAL layout.
GMSSFUSE_COLORS = ("#C0392B", "#8E44AD", "#2980B9", "#27AE60", "#A8D8A8", "#F39C12", "#E67E22", "#922B21")

# Text widths in inches.
VENUES = {
    "lncs": {"single": 4.8, "double": 4.8, "font": 8},        # MICCAI / Springer LNCS, 12.2 cm
    "ieee": {"single": 3.5, "double": 7.16, "font": 8},       # TMI, JBHI, TCBB, ICASSP
    "elsevier": {"single": 3.54, "double": 7.48, "font": 8},  # Computers in Biology and Medicine
    "neurips": {"single": 5.5, "double": 5.5, "font": 9},
    "thesis": {"single": 6.0, "double": 6.0, "font": 10},
}


def categorical(n: int) -> tuple:
    """``n`` distinguishable colours (tab10, then tab20)."""
    cmap = mpl.colormaps["tab10" if n <= 10 else "tab20"]
    return tuple(to_hex(cmap(i % cmap.N)) for i in range(n))


def lighten(color, amount: float = 0.4) -> str:
    """Blend ``color`` towards white by ``amount`` (0 = unchanged, 1 = white)."""
    rgb = np.array(to_rgb(color))
    return to_hex(rgb + (1 - rgb) * amount)


def figsize(venue: str = "lncs", width: str = "double", aspect: float = 0.4) -> tuple:
    """``(width, height)`` in inches for a venue's single or double column."""
    w = VENUES[venue][width]
    return (w, w * aspect)


@contextlib.contextmanager
def paper(venue: str = "lncs", font: str = "sans-serif"):
    """Context manager with font sizes and line widths that print well at the venue's size."""
    size = VENUES[venue]["font"]
    rc = {
        "font.family": font, "font.size": size, "axes.titlesize": size + 1,
        "axes.labelsize": size, "xtick.labelsize": size - 1, "ytick.labelsize": size - 1,
        "legend.fontsize": size - 1, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.dpi": 300,
    }
    with mpl.rc_context(rc):
        yield


def savefig(fig, stem: str, formats: Iterable[str] = ("pdf", "png"), dpi: int = 300, **kw) -> list:
    """Save ``fig`` as ``stem.pdf``, ``stem.png`` ...; creates the folder. Returns the paths."""
    folder = os.path.dirname(stem)
    if folder:
        os.makedirs(folder, exist_ok=True)
    kw.setdefault("bbox_inches", "tight")
    paths = []
    for ext in formats:
        path = f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, **kw)
        paths.append(path)
    return paths


def shared_limits(arrays: Sequence, symmetric: bool = False, percentile: float = 100.0) -> tuple:
    """Common ``(vmin, vmax)`` over several arrays, so panels share one colour scale."""
    vals = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if symmetric:
        m = np.percentile(np.abs(vals), percentile)
        return (-m, m)
    return (np.percentile(vals, 100 - percentile), np.percentile(vals, percentile))
