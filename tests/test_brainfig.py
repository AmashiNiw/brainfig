import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import brainfig as bf  # noqa: E402


@pytest.fixture
def aal():
    return bf.Atlas.load("aal116")


@pytest.fixture
def small():
    # 6 ROIs, networks interleaved so ordering matters
    return bf.Atlas.from_assignment([1, 0, 1, 2, 0, 2], ["A", "B", "C"])


def teardown_function():
    plt.close("all")


def test_aal116_table(aal):
    assert aal.n_rois == 116
    assert aal.labels[0] == "Precentral_L" and aal.labels[-1] == "Vermis_10"
    sizes = np.bincount(aal.networks, minlength=8)
    assert sizes.sum() == 116 and (sizes > 0).all()
    # subcortex, cerebellum, hippocampus and amygdala are all in Sub
    for name in ("Thalamus_L", "Caudate_R", "Hippocampus_L", "Amygdala_R", "Cerebelum_6_L", "Vermis_3"):
        assert aal.networks[aal.labels.index(name)] == 0
    # left/right homologues share a network
    for i, name in enumerate(aal.labels):
        if name.endswith("_L"):
            assert aal.networks[i] == aal.networks[aal.labels.index(name[:-2] + "_R")]
    # left hemisphere has negative x
    left = [i for i, n in enumerate(aal.labels) if n.endswith("_L")]
    assert (aal.coords[left, 0] < 0).all()
    assert np.allclose(aal.network_fractions[aal.networks > 0].sum(1), 1, atol=0.01)


def test_assignment_length_is_checked():
    with pytest.raises(ValueError):
        bf.Atlas.from_assignment([0, 1, 5], ["A", "B"])
    atlas = bf.Atlas.from_assignment([0, 1, 1], ["A", "B"])
    with pytest.raises(ValueError):
        bf.plot_matrix(np.zeros((4, 4)), atlas)


def test_order_and_blocks(small):
    assert small.order.tolist() == [1, 4, 0, 2, 3, 5]
    assert small.blocks == [(0, 0, 2), (1, 2, 4), (2, 4, 6)]
    W = np.arange(36.0).reshape(6, 6)
    R = bf.reorder(W, small)
    assert R[0, 0] == W[1, 1] and R[0, 1] == W[1, 4] and R[5, 5] == W[5, 5]


def test_network_matrix_matches_loop(aal):
    rng = np.random.default_rng(0)
    W = rng.random((116, 116))
    C = bf.network_matrix(W, aal)
    nets = aal.present
    for p, a in enumerate(nets):
        for q, b in enumerate(nets):
            ref = W[np.ix_(np.where(aal.networks == a)[0], np.where(aal.networks == b)[0])].mean()
            assert C[p, q] == pytest.approx(ref)
    assert bf.network_matrix(W, aal, reduce="sum").sum() == pytest.approx(W.sum())


def test_network_strength(small):
    W = np.ones((6, 6))
    assert bf.network_strength(W, small).tolist() == [12, 12, 12]


def test_top_edges():
    W = np.arange(100.0).reshape(10, 10)
    r, c, w = bf.top_edges(W, top_pct=5)
    assert len(w) == 5 and w[0] == 99 and (np.diff(w) <= 0).all()
    r, c, w = bf.top_edges(W, threshold=97)
    assert w.tolist() == [99, 98, 97]


def test_plots_render(aal):
    rng = np.random.default_rng(1)
    W = rng.random((116, 116))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    bf.plot_matrix(W, aal, ax=axes[0, 0], strips=True)
    bf.plot_matrix(W - 0.5, aal, ax=axes[0, 1], cmap="RdBu_r", center=0)
    bf.plot_network_matrix(W, aal, ax=axes[0, 2])
    n = bf.plot_chord(W, aal, ax=axes[1, 0], top_pct=2, ribbon_color="network", legend=True)
    assert n == int(np.ceil(0.02 * W.size))
    bf.plot_network_strength(W, aal, ax=axes[1, 1])
    fig.canvas.draw()


def test_group_difference_and_stats(aal):
    rng = np.random.default_rng(2)
    A = rng.normal(size=(12, 116, 116))
    B = rng.normal(size=(10, 116, 116))
    B[:, 3, 4] += 3.0
    diff, p = bf.permutation_test(A, B, n_perm=200, seed=0)
    assert p[3, 4] < 0.01 and p.min() >= 1 / 201
    # 200 permutations cannot pass FDR over 13,456 edges (min p = 1/201), so mask by p directly
    sig = p < 0.01
    assert sig[3, 4]
    fig, axes, D = bf.plot_group_difference(A.mean(0) ** 2, B.mean(0) ** 2, aal, mask=sig)
    assert np.count_nonzero(D) == sig.sum()
    fig.canvas.draw()


def test_fdr_symmetric():
    p = np.full((4, 4), 0.9)
    p[0, 1] = p[1, 0] = 1e-4
    sig = bf.fdr(p, symmetric=True)
    assert sig[0, 1] and sig[1, 0] and sig.sum() == 2


def test_paper_and_savefig(tmp_path):
    with bf.paper("ieee"):
        fig, ax = plt.subplots(figsize=bf.figsize("ieee", "single"))
        ax.plot([0, 1])
        paths = bf.savefig(fig, str(tmp_path / "sub" / "fig"))
    assert [p.split(".")[-1] for p in paths] == ["pdf", "png"]
    assert all((tmp_path / "sub" / f"fig.{e}").exists() for e in ("pdf", "png"))


def xia_atlas():
    a = bf.Atlas.load("aal116").merge_networks({"Att": ["dAtt", "vAtt"]}, fullnames={"Att": "Attention"})
    return a.reorder_networks(["Sub", "VS", "SM", "Att", "LM", "FP", "DMN"])


def test_merge_and_reorder_networks(aal):
    a = xia_atlas()
    assert a.network_names == ("Sub", "VS", "SM", "Att", "LM", "FP", "DMN")
    att = aal.members(aal.network_names.index("dAtt")).tolist() + aal.members(aal.network_names.index("vAtt")).tolist()
    assert sorted(a.members(3).tolist()) == sorted(att)
    assert a.network_fullnames[3] == "Attention" and a.network_fullnames[0] == aal.network_fullnames[0]
    assert a.labels == aal.labels and a.codes is not None
    with pytest.raises(ValueError):
        aal.merge_networks({"X": ["nope"]})
    with pytest.raises(ValueError):
        aal.reorder_networks(["Sub", "VS"])


def test_circle_chord(aal):
    rng = np.random.default_rng(3)
    X = rng.random((116, 116))
    S = X + X.T
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    n = bf.plot_circle_chord(S, xia_atlas(), ax=axes[0], top_pct=2, legend=True)
    m = 116 * 115 // 2
    assert n == int(np.ceil(0.02 * m))  # undirected: each pair once
    n2 = bf.plot_circle_chord(X, aal, ax=axes[1], top_pct=1)  # directed: ordered pairs
    assert n2 == int(np.ceil(0.01 * 116 * 115))
    bf.plot_circle_chord(S, aal, ax=axes[2], max_edges=20, node_values=S.sum(0))
    with pytest.raises(ValueError):
        bf.plot_circle_chord(S, aal, node_values=np.ones(5))
    fig.canvas.draw()


def _synthetic_volume():
    nib = pytest.importorskip("nibabel")
    pytest.importorskip("nilearn")
    aff = np.array([[-2, 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]], float)
    ijk = np.indices((91, 109, 91)).reshape(3, -1).T
    xyz = ijk @ aff[:3, :3].T + aff[:3, 3]
    lab = np.zeros(len(ijk), np.int16)
    lab[xyz[:, 0] < 0] = 7      # left hemisphere
    lab[xyz[:, 0] > 0] = 9      # right hemisphere
    atlas = bf.Atlas.from_assignment([0, 1], ["L", "R"], labels=["Left", "Right"], codes=[7, 9],
                                     coords=[[-40, 0, 10], [40, 0, 10]])
    return nib.Nifti1Image(lab.reshape(91, 109, 91), aff), atlas


def test_paint_and_vertex_rois():
    img, atlas = _synthetic_volume()
    painted = np.asarray(bf.brain.paint([0.25, 0.75], atlas, atlas_img=img).dataobj)
    assert set(np.unique(painted)) == {0.0, 0.25, 0.75}
    left = bf.brain.vertex_rois(atlas, "left", atlas_img=img)
    right = bf.brain.vertex_rois(atlas, "right", atlas_img=img)
    assert (left == 0).mean() > 0.95 and (right == 1).mean() > 0.95


def test_plot_brain_renders():
    img, atlas = _synthetic_volume()
    fig, axes = bf.brain.plot_brain([0.2, 0.9], atlas, atlas_img=img, threshold=0.5, cbar_label="v")
    assert len(axes) == 4
    fig.canvas.draw()
    with pytest.raises(ValueError):
        bf.brain.plot_brain([1.0], atlas, atlas_img=img)


def test_exposed_faces_single_voxel():
    pytest.importorskip("nilearn")
    mask = np.zeros((3, 3, 3), bool)
    mask[1, 1, 1] = True
    quads, normals = bf.brain._exposed_faces(mask, np.diag([2.0, 2.0, 2.0, 1.0]))
    assert quads.shape == (6, 4, 3) and normals.shape == (6, 3)
    assert np.allclose(np.abs(normals).sum(0), [2, 2, 2])          # one face per side
    assert np.allclose(quads.reshape(-1, 3).min(0), 1) and np.allclose(quads.reshape(-1, 3).max(0), 3)


def test_circle_chord_thumbnails():
    img, atlas = _synthetic_volume()
    fig, ax = plt.subplots(figsize=(5, 5))
    bf.plot_circle_chord(np.array([[0, 1.0], [1.0, 0]]), atlas, ax=ax, top_pct=100, thumbnails=True,
                         atlas_img=img)
    # one thumbnail per network: inset axes of the chord, or figure axes on older matplotlib
    assert len(getattr(ax, "child_axes", [])) + len(fig.axes) - 1 == 2
    fig.canvas.draw()


def test_spread_keeps_order_and_gap():
    from brainfig.matrix import _spread
    pos = np.array([1.0, 2.0, 2.5, 3.0, 20.0])
    out = _spread(pos, 2.0, -0.5, 30)
    assert (np.diff(out) >= 2.0 - 1e-9).all() and out[-1] == 20.0   # order and gap kept; far label untouched
    assert out[0] >= -0.5 and abs(out[:4].mean() - pos[:4].mean()) < 0.5  # cluster stays near its place
    assert np.array_equal(_spread(np.array([0.0, 50.0]), 2.0, 0, 60), [0.0, 50.0])


def test_matrix_tick_labels_do_not_overlap(aal):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    bf.plot_matrix(np.random.default_rng(0).random((116, 116)), aal, ax=ax)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in ax.get_yticklabels()]
    for a, b in zip(boxes, boxes[1:]):
        assert not a.overlaps(b)
    from brainfig.matrix import _label_gap
    assert (np.diff(ax.get_xticks()) >= 1.4 * _label_gap(ax, 116)).all()  # 45-degree labels need 1/sin(45) room


@pytest.mark.parametrize("n", [100, 200, 400])
def test_schaefer_tables(n):
    a = bf.Atlas.load(f"schaefer{n}")
    assert a.n_rois == n and a.network_names == ("VS", "SM", "dAtt", "vAtt", "LM", "FP", "DMN")
    assert list(a.codes) == list(range(1, n + 1)) and a.volume == f"nilearn:schaefer_2018:{n}:7"
    hemi = np.array([lab[:2] for lab in a.labels])
    assert (a.coords[hemi == "LH", 0] < 0).all() and (a.coords[hemi == "RH", 0] > 0).all()
    # the parcel name carries its network
    short = {"Vis": "VS", "SomMot": "SM", "DorsAttn": "dAtt", "SalVentAttn": "vAtt", "Limbic": "LM",
             "Cont": "FP", "Default": "DMN"}
    assert all(a.network_names[k] == short[lab.split("_")[1]] for lab, k in zip(a.labels, a.networks))
    # same names and colours as the AAL table, so merges and palettes carry over
    aal = bf.Atlas.load("aal116")
    assert a.network_colors == aal.network_colors[1:]
    a.merge_networks({"Att": ["dAtt", "vAtt"]})


def test_load_errors():
    assert "schaefer100" in bf.Atlas.available()
    with pytest.raises(ValueError):
        bf.Atlas.load("schaefer123")
    assert bf.Atlas.load("Schaefer-100").n_rois == 100
