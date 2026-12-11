import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import brainfig as bf  # noqa: E402

bfi = pytest.importorskip("brainfig.interactive")
pytest.importorskip("ipywidgets")


def pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def run_code(ex, ns):
    """Execute the explorer's code (without saving) and return the figure it draws."""
    src = "\n".join(line for line in ex.code().splitlines() if not line.startswith("bf.savefig"))
    env = dict(ns)
    exec(src, env)
    return env["fig"]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.random((116, 116))
    return bf.Atlas.load("aal116"), X + X.T, rng


def teardown_function():
    plt.close("all")


def test_parse_networks():
    groups, order = bfi.parse_networks("Sub, VS , Att=dAtt+vAtt,DMN")
    assert groups == {"Att": ["dAtt", "vAtt"]} and order == ["Sub", "VS", "Att", "DMN"]


@pytest.mark.parametrize("settings", [
    {},
    {"networks": "Sub, VS, SM, Att=dAtt+vAtt, LM, FP, DMN", "top_pct": 1.0, "palette": "Set2", "title": "t"},
    {"networks": "DMN, FP", "ribbon_color": "network", "legend": True, "start_deg": 0},
    {"layout": "split", "top_pct": 3.0, "row_label": "SC", "col_label": "FC"},
])
def test_chord_code_reproduces_figure(data, settings):
    atlas, S, _ = data
    ex = bfi.chord(S, atlas, node_values=S.sum(0)).set(**settings)
    assert ex.status.value == ""
    fig = run_code(ex, {"W": S, "node_values": S.sum(0), "atlas": atlas})
    assert np.array_equal(pixels(fig), pixels(ex.fig))


@pytest.mark.parametrize("settings", [
    {},
    {"center0": True, "cmap": "RdBu_r", "strips": True, "cbar_label": "FC"},
    {"level": "network", "reduce": "sum", "annot": False, "networks": "DMN, VS"},
])
def test_matrix_code_reproduces_figure(data, settings):
    atlas, S, _ = data
    ex = bfi.matrix(S, atlas).set(**settings)
    assert ex.status.value == ""
    assert np.array_equal(pixels(run_code(ex, {"W": S, "atlas": atlas})), pixels(ex.fig))


def test_group_code_reproduces_figure(data):
    atlas, S, rng = data
    p = rng.random((116, 116))
    ex = bfi.group(S, S * 1.2, atlas, p=p).set(alpha=0.01, label_b="PD", normalize=True)
    assert "mask=p < 0.01" in ex.code()
    fig = run_code(ex, {"W_a": S, "W_b": S * 1.2, "p": p, "atlas": atlas})
    assert np.array_equal(pixels(fig), pixels(ex.fig))
    ex.set(fdr=True)
    assert "bf.fdr(p, q=0.01)" in ex.code() and ex.status.value == ""


def test_bad_network_spec_is_reported(data):
    atlas, S, _ = data
    ex = bfi.chord(S, atlas)
    before = ex.fig
    ex.set(networks="Nope, VS")
    assert "unknown network" in ex.status.value and ex.fig is before


def test_save(data, tmp_path):
    atlas, S, _ = data
    ex = bfi.matrix(S, atlas)
    paths = ex.save(str(tmp_path / "m"), formats=("png", "svg"))
    assert all((tmp_path / f"m.{e}").exists() for e in ("png", "svg")) and len(paths) == 2


def test_brain_code_reproduces_figure():
    from test_brainfig import _synthetic_volume
    img, atlas = _synthetic_volume()
    ex = bfi.brain([0.2, 0.9], atlas, atlas_img=img).set(views=("lateral_left", "medial_right"), ncols=1,
                                                         use_threshold=True, threshold=0.5)
    assert ex.status.value == "" and "atlas_img=atlas_img" in ex.code()
    fig = run_code(ex, {"values": np.array([0.2, 0.9]), "atlas": atlas, "atlas_img": img})
    assert np.array_equal(pixels(fig), pixels(ex.fig))
