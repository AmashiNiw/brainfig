"""What every plot returns, and multi-panel paper figures.

Every plot function draws into ``ax=`` (or makes its own figure) and returns a :class:`Plot`.
Functions that draw several panels (group differences, brain views) fill the area of the
``ax`` they are given (through a SubFigure), so any plot can go in any panel of :func:`panels`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import matplotlib.pyplot as plt


@dataclass(eq=False, repr=False)
class Plot:
    """The result of a brainfig plot.

    ``fig``
        the Figure (or SubFigure) drawn on
    ``axes``
        the axes the plot drew into; ``ax`` is the first
    ``colorbars``
        colorbars added, in panel order; ``colorbar`` is the first
    ``artist``
        the main artist: the image, the ribbon collection, the bars, or the nilearn display
    ``values``
        what the plot computed, e.g. ``"matrix"``, ``"edges"``, ``"diff"``; also ``plot[key]``
    """

    kind: str
    fig: Any
    axes: list
    colorbars: list = field(default_factory=list)
    artist: Any = None
    values: dict = field(default_factory=dict)

    @property
    def ax(self):
        return self.axes[0] if self.axes else None

    @property
    def colorbar(self):
        return self.colorbars[0] if self.colorbars else None

    def __getitem__(self, key):
        return self.values[key]

    def save(self, stem: str, formats=("pdf", "png"), **kw) -> list:
        """Save the whole figure (see :func:`brainfig.savefig`). Returns the paths."""
        from .style import savefig

        return savefig(_root(self.fig), stem, formats, **kw)

    def __repr__(self):
        return f"<Plot {self.kind}: {len(self.axes)} axes; values: {', '.join(self.values) or '-'}>"


def _root(fig):
    from matplotlib.figure import SubFigure

    while isinstance(fig, SubFigure):
        fig = fig._parent
    return fig


def _cell(ax, nrows: int, ncols: int, **kw):
    """Grid of ``nrows x ncols`` filling the area of ``ax``.

    The grid lives in a transparent SubFigure over ``ax``'s cell, so constrained layout
    spaces its panels without disturbing the rest of the figure. ``ax`` stays as a hidden
    placeholder outside the layout; its panel label moves to the SubFigure. Returns
    ``(subfigure, gridspec)``, or ``(figure, gridspec)`` for an axes placed by hand.
    """
    fig = ax.figure
    spec = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
    ax.axis("off")
    ax.patch.set_visible(False)
    if spec is None:  # axes placed by hand (add_axes): a plain gridspec over its rectangle
        x0, y0, w, h = ax.get_position().bounds
        kw.update(left=x0 + w * kw.get("left", 0), right=x0 + w * kw.get("right", 1),
                  bottom=y0 + h * kw.get("bottom", 0), top=y0 + h * kw.get("top", 1))
        return fig, fig.add_gridspec(nrows, ncols, **kw)
    ax.set_in_layout(False)
    sf = fig.add_subfigure(spec)
    sf.set_facecolor("none")  # matplotlib < 3.8 paints SubFigures white
    ax._brainfig_cell = sf
    label = ax.get_title(loc="left")
    if label:
        ax.set_title("", loc="left")
        _label_subfigure(sf, label, None, "bold")
    for k in ("left", "right", "bottom", "top"):
        kw.pop(k, None)
    return sf, sf.add_gridspec(nrows, ncols, **kw)


def _label_subfigure(sf, text, fontsize, fontweight):
    sf.text(0, 1, text, ha="left", va="top", transform=sf.transSubfigure,
            fontsize=fontsize or plt.rcParams["axes.titlesize"], fontweight=fontweight)


def label_panels(axes, fmt: str = "({})", fontsize=None, fontweight: str = "bold"):
    """Write panel labels, (a), (b), ..., at the top left of each axes.

    ``axes`` is a dict from :func:`panels` (single-letter keys are used as the labels) or a
    sequence (labelled a, b, c in order). The label is the axes' left-aligned title, so it
    does not clash with a plot title.
    """
    if isinstance(axes, dict):
        keys = list(axes)
        names = [k.lower() if isinstance(k, str) and len(k) == 1 else chr(97 + i) for i, k in enumerate(keys)]
        items = [axes[k] for k in keys]
    else:
        items = list(getattr(axes, "flat", axes))
        names = [chr(97 + i) for i in range(len(items))]
    fontsize = fontsize or plt.rcParams["axes.titlesize"]  # same size as plot titles
    for ax, name in zip(items, names):
        cell = getattr(ax, "_brainfig_cell", None)  # filled by a multi-panel plot
        if cell is not None:
            _label_subfigure(cell, fmt.format(name), fontsize, fontweight)
        else:
            ax.set_title(fmt.format(name), loc="left", fontsize=fontsize, fontweight=fontweight)
    return axes


def panels(mosaic, venue: Optional[str] = None, width: str = "double", height: Optional[float] = None,
           figsize=None, labels: bool = True, label_fmt: str = "({})", **kw):
    """A figure with named panels, e.g. ``fig, ax = bf.panels("AB;CC", venue="ieee")``.

    ``mosaic`` follows :meth:`matplotlib.figure.Figure.subplot_mosaic` (``"AB;CC"`` or nested
    lists). The width is the venue's single or double column (see :func:`brainfig.figsize`);
    the height defaults to a square panel per row. Panels are labelled (a), (b), ... unless
    ``labels=False``. Uses constrained layout. Returns ``(fig, axes_dict)``.
    """
    from .style import VENUES

    if figsize is None:
        w = VENUES[venue][width] if venue else 7.0
        rows = mosaic.split(";") if isinstance(mosaic, str) else mosaic
        ncols = max(len(r) for r in rows)
        figsize = (w, height if height is not None else w * len(rows) / ncols)
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    axd = fig.subplot_mosaic(mosaic, **kw)
    if labels:
        label_panels(axd, label_fmt)
    return fig, axd
