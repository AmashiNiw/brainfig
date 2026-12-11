"""Interactive brainfig figures in Jupyter: adjust with controls, save, and get the code.

Needs ``ipywidgets`` (``pip install "brainfig[interactive]"``)::

    from brainfig import interactive as bfi
    bfi.chord(W, atlas)                 # circle or split chord
    bfi.matrix(W, atlas)                # ROI or network level
    bfi.brain(values, atlas)            # ROI values on the cortex (needs the brain extra)
    bfi.group(W_ctrl, W_pd, atlas, p=pvalues)

Each call shows the figure with its controls. "Save" writes the figure; "Show code" prints
brainfig code that rebuilds exactly the figure on screen. The preview and the printed code
come from the same specification, so they cannot drift apart.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex

from .atlas import Atlas

PALETTES = ("atlas", "tab10", "Set2", "Dark2", "Paired")
CMAPS = ("viridis", "magma", "YlOrRd", "RdBu_r", "coolwarm", "winter_r", "Blues", "Reds")


def _w():
    try:
        import ipywidgets
    except ImportError as e:  # pragma: no cover
        raise ImportError('interactive figures need ipywidgets: pip install "brainfig[interactive]"') from e
    return ipywidgets


class Expr:
    """A Python expression: evaluated in the data namespace for the preview, printed as-is in code."""

    def __init__(self, src: str):
        self.src = src

    def __repr__(self):
        return self.src

    def __eq__(self, other):
        return isinstance(other, Expr) and other.src == self.src


def _value(v, ns):
    if isinstance(v, Expr):
        import brainfig as bf
        return eval(v.src, {"np": np, "bf": bf}, ns)  # our own expressions only, never user text
    if isinstance(v, (list, tuple)):
        return type(v)(_value(x, ns) for x in v)
    return v


# --------------------------------------------------------------------------- networks
def parse_networks(spec: str) -> Tuple[Dict[str, List[str]], List[str]]:
    """``"Sub, VS, Att=dAtt+vAtt, DMN"`` -> merges ``{"Att": ["dAtt", "vAtt"]}`` and order."""
    groups, order = {}, []
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        if "=" in item:
            name, members = (x.strip() for x in item.split("=", 1))
            groups[name] = [m.strip() for m in members.split("+") if m.strip()]
            order.append(name)
        else:
            order.append(item)
    return groups, order


def apply_networks(atlas: Atlas, spec: str, palette: str = "atlas"):
    """Atlas after the merges, order and palette, plus what was changed (for the code)."""
    groups, order = parse_networks(spec)
    a = atlas.merge_networks(groups) if groups else atlas
    unknown = [n for n in order if n not in a.network_names]
    if unknown:
        raise ValueError(f"unknown network(s) {unknown}; available: {list(a.network_names)}")
    full_order = order + [n for n in a.network_names if n not in order]
    if full_order != list(a.network_names):
        a = a.reorder_networks(full_order)
    else:
        full_order = None
    colors = None
    if palette != "atlas":
        cmap = mpl.colormaps[palette]
        colors = [to_hex(cmap(i % cmap.N)) for i in range(len(a.network_names))]
        a = a.with_networks(a.networks, a.network_names, colors)
    return a, groups, full_order, colors


def _atlas_code(groups, order, colors) -> Optional[str]:
    if not (groups or order or colors):
        return None
    expr = "atlas"
    if groups:
        expr += f".merge_networks({groups!r})"
    if order:
        expr += f".reorder_networks({order!r})"
    lines = [f"atlas_fig = {expr}"]
    if colors:
        lines.append(f"atlas_fig = atlas_fig.with_networks(atlas_fig.networks, atlas_fig.network_names, {colors!r})")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figure spec
@dataclass
class Spec:
    """What to draw: one brainfig call on a fresh figure."""

    func: str                    # e.g. "bf.plot_circle_chord"
    args: List[str]              # data names, e.g. ["W", "atlas_fig"]
    kwargs: Dict[str, object]
    figsize: Tuple[float, float]
    layout: str = "ax"           # "ax": one axes, "row3": 1x3 axes, "fig": the function fills the figure
    extra: List[str] = field(default_factory=list)  # code lines after the call (e.g. ax.set_title)


def _resolve(func: str):
    import brainfig as bf
    return eval(func, {"bf": bf})


def _defaults(func: str) -> dict:
    sig = inspect.signature(_resolve(func))
    return {k: p.default for k, p in sig.parameters.items() if p.default is not inspect.Parameter.empty}


def _accepted(func: str) -> set:
    return set(inspect.signature(_resolve(func)).parameters)


def _clean_kwargs(func: str, kwargs: dict) -> dict:
    """Keep only parameters the function takes and that differ from its defaults."""
    ok, dflt = _accepted(func), _defaults(func)
    out = {}
    for k, v in kwargs.items():
        if k not in ok:
            continue
        d = dflt.get(k, inspect.Parameter.empty)
        same = False
        if d is not inspect.Parameter.empty and not isinstance(v, Expr):
            try:
                same = bool(np.all(d == v)) if not isinstance(d, (list, tuple)) else list(d) == list(v)
            except Exception:
                same = False
        if not same:
            out[k] = v
    return out


def draw(spec: Spec, ns: dict):
    """Run a spec on a new figure (made with pyplot so nilearn can use it; not auto-shown)."""
    with plt.ioff():
        if spec.layout == "ax":
            fig, ax = plt.subplots(figsize=spec.figsize)
            ns = dict(ns, ax=ax)
        elif spec.layout == "row3":
            fig, axes = plt.subplots(1, 3, figsize=spec.figsize, constrained_layout=True)
            ns = dict(ns, axes=axes)
        else:
            fig = plt.figure(figsize=spec.figsize)
            ns = dict(ns, fig=fig)
        func = _resolve(spec.func)
        func(*[_value(Expr(a), ns) for a in spec.args], **{k: _value(v, ns) for k, v in spec.kwargs.items()})
        for line in spec.extra:
            exec(line, {"np": np, "plt": plt}, ns)
    return fig


def code(spec: Spec, atlas_code: Optional[str], stem: str, formats: Tuple[str, ...], data_note: str) -> str:
    lines = ["import matplotlib.pyplot as plt", "import brainfig as bf", "", f"# {data_note}"]
    if atlas_code:
        lines.append(atlas_code)
    else:
        lines.append("atlas_fig = atlas")
    w, h = spec.figsize
    if spec.layout == "ax":
        lines.append(f"fig, ax = plt.subplots(figsize=({w:g}, {h:g}))")
    elif spec.layout == "row3":
        lines.append(f"fig, axes = plt.subplots(1, 3, figsize=({w:g}, {h:g}), constrained_layout=True)")
    else:
        lines.append(f"fig = plt.figure(figsize=({w:g}, {h:g}))")
    args = list(spec.args) + [f"{k}={v!r}" for k, v in spec.kwargs.items()]
    call = f"{spec.func}({', '.join(args)})"
    if len(call) > 100:
        call = f"{spec.func}(\n    " + ",\n    ".join(args) + ",\n)"
    lines.append(call)
    lines += spec.extra
    lines.append(f"bf.savefig(fig, {stem!r}, formats={tuple(formats)!r})")
    return "\n".join(lines)


# --------------------------------------------------------------------------- explorer
class Explorer:
    """Controls + live figure + save + code for one kind of brainfig figure."""

    def __init__(self, name: str, atlas: Atlas, data: dict, controls: Dict[str, object],
                 build: Callable[[dict, Atlas], Spec], data_note: str, fixed: Optional[dict] = None):
        w = _w()
        self.name, self.atlas, self.data, self.fixed = name, atlas, dict(data), {}
        for k, v in (fixed or {}).items():
            if v is None or isinstance(v, (str, int, float, bool)):
                self.fixed[k] = v
            else:  # e.g. a nibabel image: refer to it by name in the generated code
                self.data[k] = v
                self.fixed[k] = Expr(k)
                data_note += f"; {k}: as passed to brainfig.interactive"
        self._build = build
        self.data_note = data_note
        self.controls = dict(controls)
        self.controls["networks"] = w.Text(value=", ".join(atlas.network_names), description="networks",
                                           continuous_update=False, layout=w.Layout(width="98%"),
                                           tooltip="reorder, or merge with Name=a+b")
        self.controls["palette"] = w.Dropdown(options=PALETTES, value="atlas", description="palette")
        self.controls["title"] = w.Text(value="", description="title", continuous_update=False)
        self.out = w.Output()
        self.status = w.HTML()
        self.stem = w.Text(value=f"figures/{name}", description="save as", layout=w.Layout(width="320px"))
        self.formats = {f: w.Checkbox(value=f in ("pdf", "png"), description=f, indent=False,
                                      layout=w.Layout(width="55px")) for f in ("pdf", "png", "svg")}
        save_btn = w.Button(description="Save", icon="save", button_style="primary")
        code_btn = w.Button(description="Show code", icon="code")
        save_btn.on_click(lambda _: self.save())
        code_btn.on_click(lambda _: self._show_code())
        self.code_out = w.Output()
        for c in self.controls.values():
            c.observe(self.redraw, names="value")
        help_ = w.HTML("<small>networks: reorder, or merge with <code>Att=dAtt+vAtt</code></small>")
        panel = w.VBox(list(self.controls.values()) + [help_], layout=w.Layout(width="360px"))
        actions = w.HBox([self.stem, *self.formats.values(), save_btn, code_btn])
        self.ui = w.HBox([panel, w.VBox([self.out, self.status, actions, self.code_out])])
        self.fig = None
        self.spec = None
        self.redraw()

    # values of all controls
    @property
    def params(self) -> dict:
        return {k: c.value for k, c in self.controls.items()}

    def set(self, **values):
        """Set several controls at once (redraws once)."""
        for c in self.controls.values():
            c.unobserve(self.redraw, names="value")
        try:
            for k, v in values.items():
                self.controls[k].value = v
        finally:
            for c in self.controls.values():
                c.observe(self.redraw, names="value")
        self.redraw()
        return self

    def redraw(self, *_):
        from IPython.display import clear_output, display

        p = self.params
        try:
            atlas_fig, groups, order, colors = apply_networks(self.atlas, p["networks"], p["palette"])
            spec = self._build(p, atlas_fig)
            spec.kwargs = _clean_kwargs(spec.func, {**self.fixed, **spec.kwargs})
            fig = draw(spec, {**self.data, "atlas_fig": atlas_fig, "atlas": self.atlas})
        except Exception as e:  # show the problem next to the controls instead of raising in a callback
            self.status.value = f"<span style='color:#b00020'>{type(e).__name__}: {e}</span>"
            return
        if self.fig is not None:
            plt.close(self.fig)
        self.fig, self.spec = fig, spec
        self._atlas_code = _atlas_code(groups, order, colors)
        self.status.value = ""
        with self.out:
            clear_output(wait=True)
            display(fig)

    def code(self) -> str:
        fmts = tuple(f for f, c in self.formats.items() if c.value) or ("pdf",)
        return code(self.spec, self._atlas_code, self.stem.value, fmts, self.data_note)

    def _show_code(self):
        from IPython.display import Markdown, clear_output, display
        with self.code_out:
            clear_output()
            display(Markdown(f"```python\n{self.code()}\n```"))

    def save(self, stem: Optional[str] = None, formats=None) -> list:
        from .style import savefig
        stem = stem or self.stem.value
        formats = formats or tuple(f for f, c in self.formats.items() if c.value) or ("pdf",)
        paths = savefig(self.fig, stem, formats=formats)
        self.status.value = "saved " + ", ".join(paths)
        return paths

    def _ipython_display_(self):
        from IPython.display import display
        display(self.ui)


def _num_range(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = float(x.min()), float(x.max())
    return (lo, hi) if hi > lo else (lo - 1, hi + 1)


def _slider_step(lo, hi):
    return float(10 ** np.floor(np.log10((hi - lo) / 200))) if hi > lo else 0.01


# --------------------------------------------------------------------------- kinds
def chord(W, atlas: Atlas, node_values=None, layout: str = "circle", **fixed) -> Explorer:
    """Circle or split chord of ``W``. ``fixed`` kwargs (e.g. ``data_dir=``) go to every call."""
    w = _w()
    try:
        import nilearn  # noqa: F401
        has_brain = True
    except ImportError:
        has_brain = False
    c = {
        "layout": w.ToggleButtons(options=["circle", "split"], value=layout, description="layout"),
        "top_pct": w.FloatSlider(value=2.0, min=0.1, max=20, step=0.1, description="top %", continuous_update=False),
        "ribbon_color": w.Dropdown(options=[("grey", "#B4B4B4"), ("by network", "network")], value="#B4B4B4",
                                   description="ribbons"),
        "fontsize": w.FloatSlider(value=9, min=5, max=16, step=0.5, description="font size", continuous_update=False),
        "legend": w.Checkbox(value=False, description="legend"),
        "start_deg": w.IntSlider(value=90, min=0, max=360, step=5, description="start (circle)", continuous_update=False),
        "pad_deg": w.FloatSlider(value=2.5, min=0, max=10, step=0.5, description="gap (deg)", continuous_update=False),
        "thumbnails": w.Checkbox(value=False, description="thumbnails (circle)", disabled=not has_brain),
        "row_label": w.Text(value="Structure", description="rows (split)", continuous_update=False),
        "col_label": w.Text(value="Function", description="cols (split)", continuous_update=False),
        "width": w.FloatSlider(value=6, min=3, max=14, step=0.25, description="width (in)", continuous_update=False),
        "height": w.FloatSlider(value=6, min=3, max=14, step=0.25, description="height (in)", continuous_update=False),
    }
    data = {"W": np.asarray(W, float)}
    if node_values is not None:
        c["node_values"] = w.Checkbox(value=True, description="shade ROI boxes by node values")
        data["node_values"] = np.asarray(node_values, float)

    def build(p, atlas_fig):
        circle = p["layout"] == "circle"
        kw = {k: p[k] for k in ("top_pct", "ribbon_color", "fontsize", "legend", "pad_deg")}
        if circle:
            kw.update(start_deg=p["start_deg"], thumbnails=p["thumbnails"])
            if p.get("node_values"):
                kw["node_values"] = Expr("node_values")
        else:
            kw.update(row_label=p["row_label"], col_label=p["col_label"])
            if kw["ribbon_color"] == "#B4B4B4":
                kw["ribbon_color"] = "#A0A0A0"  # split default
        if p["title"]:
            kw["title"] = p["title"]
        func = "bf.plot_circle_chord" if circle else "bf.plot_chord"
        return Spec(func, ["W", "atlas_fig"], dict(kw, ax=Expr("ax")), (p["width"], p["height"]))

    note = "W: your ROI x ROI matrix" + ("; node_values: one value per ROI" if node_values is not None else "")
    return Explorer("chord", atlas, data, c, build, note, fixed)


def matrix(W, atlas: Atlas, **fixed) -> Explorer:
    """ROI x ROI matrix grouped by network, or the network x network summary."""
    w = _w()
    lo, hi = _num_range(W)
    step = _slider_step(lo, hi)
    c = {
        "level": w.ToggleButtons(options=["ROI", "network"], value="ROI", description="level"),
        "cmap": w.Dropdown(options=CMAPS, value="viridis", description="colour map"),
        "limits": w.FloatRangeSlider(value=(lo, hi), min=lo, max=hi, step=step, description="limits",
                                     continuous_update=False, readout_format=".3g"),
        "center0": w.Checkbox(value=False, description="diverging around 0 (ROI)"),
        "strips": w.Checkbox(value=False, description="network colour strips (ROI)"),
        "reduce": w.Dropdown(options=["mean", "sum", "median", "absmean"], value="mean", description="reduce (net)"),
        "annot": w.Checkbox(value=True, description="numbers (network)"),
        "cbar_label": w.Text(value="", description="colour label", continuous_update=False),
        "width": w.FloatSlider(value=5.5, min=3, max=12, step=0.25, description="width (in)", continuous_update=False),
        "height": w.FloatSlider(value=4.8, min=3, max=12, step=0.25, description="height (in)", continuous_update=False),
    }

    def build(p, atlas_fig):
        kw = {"cmap": p["cmap"], "ax": Expr("ax")}
        if p["cbar_label"]:
            kw["cbar_label"] = p["cbar_label"]
        if p["title"]:
            kw["title"] = p["title"]
        if p["level"] == "ROI":
            if p["center0"]:
                kw["center"] = 0.0
            kw.update(vmin=round(p["limits"][0], 6), vmax=round(p["limits"][1], 6), strips=p["strips"])
            return Spec("bf.plot_matrix", ["W", "atlas_fig"], kw, (p["width"], p["height"]))
        kw.update(reduce=p["reduce"], annot=p["annot"])
        return Spec("bf.plot_network_matrix", ["W", "atlas_fig"], kw, (p["width"], p["height"]))

    return Explorer("matrix", atlas, {"W": np.asarray(W, float)}, c, build, "W: your ROI x ROI matrix", fixed)


def brain(values, atlas: Atlas, **fixed) -> Explorer:
    """ROI values on the cortical surface. ``fixed`` may hold ``atlas_img=`` or ``data_dir=``."""
    w = _w()
    from .brain import VIEWS

    lo, hi = _num_range(values)
    step = _slider_step(lo, hi)
    c = {
        "views": w.SelectMultiple(options=list(VIEWS), value=("lateral_left", "lateral_right", "medial_left",
                                                              "medial_right"), description="views", rows=5),
        "ncols": w.IntSlider(value=2, min=1, max=4, description="columns", continuous_update=False),
        "cmap": w.Dropdown(options=CMAPS, value="YlOrRd", description="colour map"),
        "limits": w.FloatRangeSlider(value=(lo, hi), min=lo, max=hi, step=step, description="limits",
                                     continuous_update=False, readout_format=".3g"),
        "use_threshold": w.Checkbox(value=False, description="hide |value| below threshold"),
        "threshold": w.FloatSlider(value=lo + (hi - lo) / 2, min=lo, max=hi, step=step, description="threshold",
                                   continuous_update=False, readout_format=".3g"),
        "surface": w.ToggleButtons(options=["pial", "inflated"], value="pial", description="surface"),
        "cbar_label": w.Text(value="", description="colour label", continuous_update=False),
        "width": w.FloatSlider(value=6, min=3, max=14, step=0.25, description="width (in)", continuous_update=False),
        "height": w.FloatSlider(value=4.8, min=2, max=12, step=0.25, description="height (in)", continuous_update=False),
    }

    def build(p, atlas_fig):
        surface = "infl" if p["surface"] == "inflated" else "pial"
        kw = {"fig": Expr("fig"), "views": list(p["views"]) or ["lateral_left"], "ncols": p["ncols"],
              "cmap": p["cmap"], "vmin": round(p["limits"][0], 6), "vmax": round(p["limits"][1], 6),
              "surface": surface}
        if p["use_threshold"]:
            kw["threshold"] = round(p["threshold"], 6)
        if p["cbar_label"]:
            kw["cbar_label"] = p["cbar_label"]
        if p["title"]:
            kw["title"] = p["title"]
        return Spec("bf.brain.plot_brain", ["values", "atlas_fig"], kw, (p["width"], p["height"]), layout="fig")

    return Explorer("brain", atlas, {"values": np.asarray(values, float)}, c, build,
                    "values: one value per ROI", fixed)


def group(W_a, W_b, atlas: Atlas, p=None, **fixed) -> Explorer:
    """Group A, group B and B - A; with ``p`` (edgewise p-values) the difference can be masked."""
    w = _w()
    c = {
        "label_a": w.Text(value="Healthy controls", description="group A", continuous_update=False),
        "label_b": w.Text(value="Patients", description="group B", continuous_update=False),
        "normalize": w.Checkbox(value=False, description="scale each group to max 1"),
        "cmap": w.Dropdown(options=CMAPS, value="viridis", description="groups cmap"),
        "diff_cmap": w.Dropdown(options=CMAPS, value="RdBu_r", description="diff cmap"),
        "width": w.FloatSlider(value=15, min=6, max=20, step=0.5, description="width (in)", continuous_update=False),
        "height": w.FloatSlider(value=4.6, min=2.5, max=8, step=0.1, description="height (in)", continuous_update=False),
    }
    data = {"W_a": np.asarray(W_a, float), "W_b": np.asarray(W_b, float)}
    if p is not None:
        c["mask"] = w.Checkbox(value=True, description="mask difference by p")
        c["alpha"] = w.FloatLogSlider(value=0.05, base=10, min=-4, max=-1, step=0.1, description="p <",
                                      continuous_update=False, readout_format=".2g")
        c["fdr"] = w.Checkbox(value=False, description="FDR instead of raw p")
        data["p"] = np.asarray(p, float)

    def build(prm, atlas_fig):
        kw = {"axes": Expr("axes"), "labels": (prm["label_a"], prm["label_b"]), "normalize": prm["normalize"],
              "cmap": prm["cmap"], "diff_cmap": prm["diff_cmap"]}
        if prm["title"]:
            kw["title"] = prm["title"]
        if prm.get("mask"):
            a = float(f"{prm['alpha']:.2g}")
            kw["mask"] = Expr(f"bf.fdr(p, q={a})" if prm["fdr"] else f"p < {a}")
        return Spec("bf.plot_group_difference", ["W_a", "W_b", "atlas_fig"], kw, (prm["width"], prm["height"]),
                    layout="row3")

    note = "W_a, W_b: group-mean matrices" + ("; p: edgewise p-values" if p is not None else "")
    return Explorer("group", atlas, data, c, build, note, fixed)
