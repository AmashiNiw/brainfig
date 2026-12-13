import matplotlib

matplotlib.use("Agg")
import os  # noqa: E402
import sys  # noqa: E402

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
    p = bf.plot_chord(W, aal, ax=axes[1, 0], top_pct=2, ribbon_color="network", legend=True)
    assert p["n_edges"] == int(np.ceil(0.02 * W.size)) == len(p["edges"][2])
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
    p = bf.plot_group_difference(A.mean(0) ** 2, B.mean(0) ** 2, aal, mask=sig)
    assert np.count_nonzero(p["diff"]) == sig.sum()
    assert len(p.axes) == 3 and len(p.colorbars) == 3
    p.fig.canvas.draw()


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
    p = bf.plot_circle_chord(S, xia_atlas(), ax=axes[0], top_pct=2, legend=True)
    m = 116 * 115 // 2
    assert p["n_edges"] == int(np.ceil(0.02 * m))  # undirected: each pair once
    rows, cols, w = p["edges"]
    assert (rows < cols).all() and (np.diff(w) <= 0).all()
    p2 = bf.plot_circle_chord(X, aal, ax=axes[1], top_pct=1)  # directed: ordered pairs
    assert p2["n_edges"] == int(np.ceil(0.01 * 116 * 115))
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
    p = bf.brain.plot_brain([0.2, 0.9], atlas, atlas_img=img, threshold=0.5, cbar_label="v")
    assert len(p.axes) == 4 and p.colorbar is not None and np.isnan(p["values"][0])
    p.fig.canvas.draw()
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
    p = bf.plot_circle_chord(np.array([[0, 1.0], [1.0, 0]]), atlas, ax=ax, top_pct=100, thumbnails=True,
                             atlas_img=img)
    assert len(p.axes) == 3  # chord + one thumbnail per network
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


def test_every_plot_returns_a_plot(aal, tmp_path):
    rng = np.random.default_rng(4)
    W = rng.random((116, 116))
    fig, axd = bf.panels("AB;CD", figsize=(10, 10))
    results = [bf.plot_matrix(W, aal, ax=axd["A"]), bf.plot_network_matrix(W, aal, ax=axd["B"]),
               bf.plot_circle_chord(W + W.T, aal, ax=axd["C"]), bf.plot_network_strength(W, aal, ax=axd["D"])]
    for p in results:
        assert isinstance(p, bf.Plot) and p.fig is fig and p.ax in axd.values() and p.values
    assert results[0].colorbar is not None and results[0]["matrix"].shape == (116, 116)
    assert results[1]["matrix"].shape == (8, 8) and results[1]["networks"][0] == "Sub"
    assert [axd[k].get_title(loc="left") for k in "ABCD"] == ["(a)", "(b)", "(c)", "(d)"]
    assert results[0].save(str(tmp_path / "f"), formats=("png",)) == [str(tmp_path / "f.png")]


def test_multi_panel_plots_fill_one_panel(aal, tmp_path):
    rng = np.random.default_rng(5)
    A, B = rng.random((116, 116)), rng.random((116, 116))
    fig, axd = bf.panels("AB", figsize=(12, 4))
    bf.plot_matrix(A, aal, ax=axd["A"])
    assert axd["A"].get_title(loc="left") == "(a)"
    p = bf.plot_group_difference(A, B, aal, ax=axd["B"], title="groups")
    assert len(p.axes) == 3 and p.fig in fig.subfigs
    texts = [t.get_text() for t in p.fig.texts]
    assert "groups" in texts and "(b)" in texts   # title and panel label on the cell
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    # the three matrices sit in the right half, and panel A keeps its labels on the page
    assert min(a.get_window_extent(r).x0 for a in p.axes) > fig.bbox.width * 0.45
    assert min(t.get_window_extent(r).x0 for t in axd["A"].get_yticklabels()) >= 0
    with pytest.raises(ValueError):
        bf.plot_group_difference(A, B, aal, ax=[axd["A"], axd["B"]])
    # labels added after plotting also land on the cell
    fig2, axd2 = bf.panels("AB", figsize=(12, 4), labels=False)
    q = bf.plot_group_difference(A, B, aal, ax=axd2["B"])
    bf.label_panels(axd2)
    assert [t.get_text() for t in q.fig.texts] == ["(b)"] and axd2["A"].get_title(loc="left") == "(a)"
    assert q.save(str(tmp_path / "g"), formats=("png",))  # saves the whole figure, not the cell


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


@pytest.mark.parametrize("key,n,n_sub", [("harvardoxford110", 110, 14), ("power264", 264, 21)])
def test_overlap_tables(key, n, n_sub):
    a = bf.Atlas.load(key)
    assert a.n_rois == n and a.network_names == bf.Atlas.load("aal116").network_names
    assert int((a.networks == 0).sum()) == n_sub and a.network_fractions.shape == (n, 7)
    assert len(set(a.codes.tolist())) == n and list(a.codes) == sorted(a.codes)
    if key == "harvardoxford110":
        # left/right pairs share a network; deep grey structures are Sub
        nets = dict(zip(a.labels, [a.network_names[k] for k in a.networks]))
        for lab, net in nets.items():
            if lab.startswith("Left "):
                assert nets["Right " + lab[5:]] == net
        assert nets["Left Thalamus"] == "Sub" and nets["Right Hippocampus"] == "Sub"
        assert "Cingulate Gyrus, anterior division" in " ".join(a.labels)
    else:
        assert a.volume == "spheres:5" and (a.coords[:, 0] < 0).sum() > 100


def test_volumes():
    pytest.importorskip("nibabel")
    import nibabel as nib

    from brainfig import volumes

    img = volumes.spheres([[0, 0, 0], [6, 0, 0], [-40, 20, 10]], radius=5, codes=[3, 7, 9])
    lab = np.asarray(img.dataobj)
    counts = {c: int((lab == c).sum()) for c in (3, 7, 9)}
    assert counts[9] == pytest.approx(4 / 3 * np.pi * 125, rel=0.1)   # a full 5 mm sphere
    assert counts[3] < counts[9] and counts[7] < counts[9] and counts[3] + counts[7] < 2 * counts[9] - 100  # split overlap
    i, j, k = np.rint(np.linalg.inv(img.affine) @ [-40, 20, 10, 1])[:3].astype(int)
    assert lab[i, j, k] == 9
    # Harvard-Oxford: deep grey structures (100 + value) override cortex; white matter is dropped
    cort = np.zeros((4, 4, 4), np.int16); cort[0] = 5; cort[1] = 6
    sub = np.zeros((4, 4, 4), np.int16); sub[1] = 4; sub[2] = 1
    out = np.asarray(volumes.harvard_oxford(nib.Nifti1Image(cort, np.eye(4)), nib.Nifti1Image(sub, np.eye(4))).dataobj)
    assert (out[0] == 5).all() and (out[1] == 104).all() and (out[2] == 0).all()


def test_from_table(tmp_path):
    for key in bf.Atlas.available():  # the bundled tables load the same through from_table
        a, b = bf.Atlas.load(key), bf.Atlas.from_table(os.path.join(os.path.dirname(bf.__file__), "data", f"{key}.csv"))
        assert a.labels == b.labels and (a.networks == b.networks).all() and a.network_names == b.network_names
    t = tmp_path / "mine.csv"
    t.write_text("# my atlas\nlabel,code,x,y,z,network\nA_L,1,-30,0,0,DMN\nA_R,2,30,0,0,DMN\nB,3,0,0,-20,Sub\n")
    a = bf.Atlas.from_table(t, volume="mine.nii.gz", name="Mine")
    assert a.name == "Mine" and a.volume == "mine.nii.gz" and a.network_names[0] == "Sub"
    assert [a.network_names[k] for k in a.networks] == ["DMN", "DMN", "Sub"]
    t.write_text("label,code,network\nA,1,Salience\n")
    with pytest.raises(ValueError):
        bf.Atlas.from_table(t)


def test_build_any_volume(tmp_path):
    nib = pytest.importorskip("nibabel")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import build_yeo7_overlap as b

    lut = tmp_path / "lut.txt"
    lut.write_text('#No. Label R G B A\n0 Unknown 0 0 0 0\n1 A8m_L 255 0 0 0\n2 A8m_R 0 255 0 0\n'
                   '3\tLeft Frontal Pole\n4,"Cingulate Gyrus, anterior division"\n5 Inferior Frontal Gyrus, pars triangularis\n')
    assert b.read_labels(lut) == {1: "A8m_L", 2: "A8m_R", 3: "Left Frontal Pole",
                                  4: "Cingulate Gyrus, anterior division", 5: "Inferior Frontal Gyrus, pars triangularis"}
    names = ["L_V1_ROI", "R_V1_ROI", "A8m_L", "A8m_R", "lh.bankssts", "rh.bankssts", "Vermis_6", "Right Pole"]
    assert b.generic_pairs(names) == [(0, 1), (2, 3), (4, 5)]
    # one code spanning both hemispheres -> L_/R_ codes c and c + 10
    lab = np.zeros((10, 4, 4), np.int16)
    lab[2:8] = 7
    img = nib.Nifti1Image(lab, np.array([[1.0, 0, 0, -5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    split, new = b.split_hemispheres(img, {7: "Insula"})
    out = np.asarray(split.dataobj)
    assert new == {7: "L_Insula", 17: "R_Insula"}
    assert (out[2:5] == 7).all() and (out[5:8] == 17).all() and (out[:2] == 0).all()


# ---------------------------------------------------------------------- loaders
def _fc(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.corrcoef(rng.standard_normal((n, 40)))


def test_load_array_and_directed(aal):
    W = _fc(116)
    m = bf.load_matrix(W, aal)
    assert not m.directed and m.shape == (116, 116) and m.atlas is aal and not m.is_stack
    assert np.asarray(m) is m.data and type(m - m) is np.ndarray and m.T.shape == (116, 116)
    noisy = (W + 1e-9 * np.random.default_rng(1).standard_normal(W.shape)).astype("float32")
    assert not bf.load_matrix(noisy, aal).directed            # rounding is not direction
    A = np.random.default_rng(2).random((116, 116))
    d = bf.load_matrix(A, aal)
    assert d.directed and "directed" in repr(d)
    assert bf.load_matrix(W, aal, directed=True).directed
    with pytest.raises(ValueError, match="not symmetric"):
        bf.load_matrix(A, aal, directed=False)
    # plots take it as an array and use its direction
    assert bf.plot_circle_chord(d, aal)["n_edges"] > bf.plot_circle_chord(A, aal, symmetric=True)["n_edges"] / 2
    bf.plot_matrix(m, aal)


def test_load_checks_size(aal):
    with pytest.raises(ValueError, match="matches schaefer100"):
        bf.load_matrix(_fc(100), aal)
    with pytest.raises(ValueError, match="No bundled atlas has 48"):
        bf.load_matrix(_fc(48), aal)
    with pytest.raises(ValueError, match="time series"):
        bf.load_matrix(np.zeros((200, 116)), aal)
    with pytest.raises(ValueError, match="stack of 3"):
        bf.plot_matrix(np.stack([_fc(116)] * 3), aal)


def test_load_stacks(aal, tmp_path):
    S = np.stack([_fc(116, s) for s in range(3)])
    m = bf.load_matrix(S, aal)
    assert m.is_stack and m.n_subjects == 3 and m.mean(0).shape == (116, 116)
    last = bf.load_matrix(np.moveaxis(S, 0, -1), aal)          # MATLAB order: N x N x subjects
    assert np.array_equal(last.data, S) and "last axis" in last.notes[0]
    np.save(tmp_path / "X.npy", S)
    assert np.array_equal(bf.load_matrix(tmp_path / "X.npy", aal).data, S)
    # one file per subject, BIDS names
    for i, sub in enumerate(["sub-02", "sub-01", "sub-10"]):
        (tmp_path / sub).mkdir()
        np.save(tmp_path / sub / f"{sub}_AAL116_fc.npy", S[i])
    g = bf.load_matrix(str(tmp_path / "sub-*" / "sub-*_AAL116_fc.npy"), aal)
    assert g.subjects == ("sub-01", "sub-02", "sub-10")
    assert np.array_equal(g.subject("sub-02").data, S[0]) and np.array_equal(g[0], S[1])
    # plain file names: the shared tail is dropped
    paths = []
    for i, name in enumerate(["ctrl_a", "ctrl_b"]):
        paths.append(tmp_path / f"{name}_aal116_fc.csv")
        np.savetxt(paths[-1], S[i], delimiter=",")
    assert bf.load_matrix(paths, aal).subjects == ("ctrl_a", "ctrl_b")
    # same file name in per-subject folders
    for name in ("p1", "p2"):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "fc.npy", S[0])
    assert bf.load_matrix(str(tmp_path / "p*" / "fc.npy"), aal).subjects == ("p1", "p2")
    with pytest.raises(FileNotFoundError):
        bf.load_matrix(str(tmp_path / "nothing*.npy"), aal)


def test_load_mat(aal, tmp_path):
    sio = pytest.importorskip("scipy.io")
    W, S = _fc(116), np.stack([_fc(116, s) for s in range(3)])
    sio.savemat(tmp_path / "one.mat", {"data": W})
    m = bf.load_matrix(tmp_path / "one.mat", aal)
    assert np.allclose(m.data, W) and m.source.endswith("one.mat:data")
    sio.savemat(tmp_path / "two.mat", {"fc": np.moveaxis(S, 0, -1), "ts": np.zeros((50, 116))})
    assert np.allclose(bf.load_matrix(tmp_path / "two.mat", aal).data, S)  # the one of atlas size
    with pytest.raises(ValueError, match="key="):
        bf.load_matrix(tmp_path / "two.mat")
    assert bf.load_matrix(tmp_path / "two.mat", key="fc").n_subjects == 3
    cells = np.empty((1, 3), object)
    for i in range(3):
        cells[0, i] = S[i]
    sio.savemat(tmp_path / "cells.mat", {"C": cells})
    assert np.allclose(bf.load_matrix(tmp_path / "cells.mat", aal).data, S)


def test_load_text_tables(aal, tmp_path):
    W = _fc(116)
    np.savetxt(tmp_path / "plain.txt", W)
    np.savetxt(tmp_path / "plain.tsv", W, delimiter="\t")
    for f in ("plain.txt", "plain.tsv"):
        assert np.allclose(bf.load_matrix(tmp_path / f, aal).data, W)
    # labelled table (pandas style) in another order -> atlas order
    perm = np.random.default_rng(3).permutation(116)
    labels = [aal.labels[i] for i in perm]
    with open(tmp_path / "labelled.csv", "w") as f:
        f.write("," + ",".join(f'"{x}"' for x in labels) + "\n")
        for i, lab in zip(perm, labels):
            f.write(f'"{lab}",' + ",".join(repr(float(v)) for v in W[i, perm]) + "\n")
    m = bf.load_matrix(tmp_path / "labelled.csv", aal)
    assert np.allclose(m.data, W) and "atlas order" in m.notes[0]
    with open(tmp_path / "bad.csv", "w") as f:
        f.write("1,2\n3,x\n")
    with pytest.raises(ValueError, match="'x'"):
        bf.load_matrix(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="expected one of"):
        bf.load_matrix(__file__)


def test_load_connectivity_measure(aal):
    pytest.importorskip("nilearn")
    from nilearn.connectome import ConnectivityMeasure

    rng = np.random.default_rng(0)
    ts = [rng.standard_normal((60, 116)) for _ in range(4)]
    square = ConnectivityMeasure(kind="correlation").fit_transform(ts)
    for discard in (False, True):
        cm = ConnectivityMeasure(kind="correlation", vectorize=True, discard_diagonal=discard)
        vec = cm.fit_transform(ts)
        ref = square.copy()
        if discard:
            ref[:, np.arange(116), np.arange(116)] = 0
        assert np.allclose(bf.load_matrix(vec, aal, measure=cm).data, ref)
        assert np.allclose(bf.load_matrix(vec, aal).data, ref)   # the atlas size settles it
        assert np.allclose(bf.load_matrix(vec[0], aal).data, ref[0])
    with pytest.raises(ValueError, match="vectorized"):
        bf.load_matrix(vec)
    assert np.allclose(bf.load_matrix(square, aal).data, square)
    m = bf.load_matrix(cm, aal)
    assert m.shape == (116, 116) and "mean_" in m.source
    with pytest.raises(ValueError, match="not fitted"):
        bf.load_matrix(ConnectivityMeasure(), aal)


def test_directed_check_scales_with_the_values(aal):
    A = np.random.default_rng(4).random((116, 116)) * 1e-9          # tiny but asymmetric
    assert np.allclose(A, A.T) and bf.is_directed(A)                # np.allclose's fixed atol misses it
    assert bf.plot_circle_chord(A, aal, top_pct=1)["n_edges"] == bf.plot_circle_chord(A, aal, top_pct=1, symmetric=False)["n_edges"]


# ---------------------------------------------------------------------- issue 6: more plot types
def _groups(atlas, effect=0.3, n=15, seed=0):
    """Two symmetric stacks; group b has weaker DMN edges."""
    rng = np.random.default_rng(seed)
    base = _fc(atlas.n_rois, seed)

    def stack():
        X = base + 0.1 * rng.standard_normal((n,) + base.shape)
        return (X + X.transpose(0, 2, 1)) / 2

    a, b = stack(), stack()
    dmn = atlas.members(list(atlas.network_names).index("DMN"))
    b[:, dmn[:, None], dmn[None, :]] -= effect
    return a, b, dmn


def test_nbs_finds_the_injected_component(aal):
    a, b, dmn = _groups(aal)
    res = bf.nbs(a, b, threshold=3.0, n_perm=200)
    assert res.p[0] < 0.05 and len(res.components) == res.p.size
    m = res.mask
    assert m.any() and (m == m.T).all() and not m.diagonal().any()
    inside = np.zeros_like(m)
    inside[np.ix_(dmn, dmn)] = True
    assert (m & inside).sum() / m.sum() > 0.9                       # the effect is where it was put
    assert (res.t[np.ix_(dmn, dmn)][m[np.ix_(dmn, dmn)]] < 0).all()  # b < a there
    assert [c[1] for c in res.components] == sorted((c[1] for c in res.components), reverse=True)
    assert "significant" in repr(res)
    assert not bf.nbs(a, a + 0.0, n_perm=50).mask.any()             # no difference, nothing found
    assert not bf.nbs(a, b, tail="greater", n_perm=50).mask.any()    # wrong direction
    with pytest.raises(ValueError, match="undirected"):
        bf.nbs(a + np.triu(np.ones(a.shape[1:]), 1), b, n_perm=5)


def test_component_labels():
    from brainfig.group import _component_sizes

    sizes, lab = _component_sizes(7, np.array([0, 1, 4, 5]), np.array([1, 2, 5, 6]))
    assert sorted(sizes[sizes > 0]) == [2, 2] and lab[0] == lab[1] != lab[2]


def test_bh_adjust_matches_fdr():
    p = np.random.default_rng(0).random(50) ** 3
    q = bf.bh_adjust(p)
    assert (q >= p).all() and np.array_equal(q <= 0.05, bf.fdr(p, 0.05))


def test_graph_metrics(small):
    # two triangles joined by one edge: 0-1-2 and 3-4-5, edge 2-3
    W = np.zeros((6, 6))
    for i, j in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]:
        W[i, j] = W[j, i] = 1.0
    assert np.array_equal(bf.degree(W), [2, 2, 3, 3, 2, 2])
    two = bf.Atlas.from_assignment([0, 0, 0, 1, 1, 1], ["A", "B"])
    P = bf.participation(W, two)
    assert np.allclose(P[[0, 1, 4, 5]], 0) and np.isclose(P[2], 1 - (2 / 3) ** 2 - (1 / 3) ** 2)
    assert np.allclose(bf.within_module_z(W, two), 0)               # equal own-network degree
    D = np.random.default_rng(1).random((6, 6))
    D = D + D.T
    assert (bf.threshold(D, density=0.2) > 0).sum() == 2 * round(0.2 * 15)
    assert (bf.threshold(D, value=1.5) >= 1.5).sum() == (bf.threshold(D, value=1.5) > 0).sum()
    with pytest.raises(ValueError, match="undirected"):
        bf.degree(np.triu(D))
    nm = bf.network_metric(np.stack([W, W]), two, "within")
    assert nm.shape == (2, 2) and np.allclose(nm, 1.0)
    assert np.allclose(bf.network_metric(W, two, "between"), 1 / 9)


def test_degree_and_hub_plots(aal):
    W = _fc(116)
    p = bf.plot_degree(W, aal, density=0.1)
    assert p.kind == "degree" and p["degree"].shape == (116,) and len(p.artist) == 116
    assert all(p["degree"][h] > p["degree"].mean() for h in p["hubs"])
    q = bf.plot_degree(np.arange(116.0), aal)                       # precomputed values
    assert q["hubs"][0] == 115
    h = bf.plot_hubs(W, aal, z_hub=1.0, legend=True)
    assert set(h["connector_hubs"]) | set(h["provincial_hubs"]) == set(h["hubs"])
    assert (h["within_z"][h["hubs"]] >= 1.0).all()


def test_group_distributions(aal):
    a, b, _ = _groups(aal, n=12)
    groups = {"HC": bf.network_metric(a, aal), "PD": bf.network_metric(b, aal)}
    p = bf.plot_group_distributions(groups, aal, n_perm=500)
    k = p["names"].index("DMN")
    assert p["q"][k] < 0.05 and p["q"].shape == (len(aal.present),) and p["means"].shape == (2, 8)
    assert [t.get_text() for t in p.ax.get_xticklabels()] == p["names"]
    v = bf.plot_group_distributions({"x": np.arange(10.0), "y": np.arange(10.0) + 1, "z": np.ones(10)}, kind="violin")
    assert "p" not in v.values                                     # stats only for two groups
    with pytest.raises(ValueError, match="columns"):
        bf.plot_group_distributions({"x": np.ones((5, 2)), "y": np.ones((5, 3))})


def test_sc_fc_coupling(aal):
    rng = np.random.default_rng(0)
    SC = rng.random((116, 116))
    SC = SC + SC.T
    FC = 2 * SC + 1                                                  # perfectly coupled
    assert np.allclose(bf.sc_fc_coupling(SC, FC), 1) and np.allclose(bf.sc_fc_coupling(SC, -FC, "pearson"), -1)
    SC[0, 1:60] = SC[1:60, 0] = 0
    c = bf.sc_fc_coupling(np.stack([SC, SC]), np.stack([FC, FC]))
    assert c.shape == (2, 116) and np.allclose(c, 1)                 # zeros left out
    from brainfig.coupling import _rank
    assert np.array_equal(_rank(np.array([3.0, 1, 3, 2])), [2.5, 0, 2.5, 1])
    p = bf.plot_sc_fc_scatter(SC, FC, aal, rois=["Precuneus_L", 5, "Thalamus_R"], ncols=2)
    assert len(p.axes) == 3 and np.allclose(p["r"], 1) and p["rois"][1] == 5
    q = bf.plot_sc_fc_scatter(SC, FC, aal, log_sc=True)
    assert q["rois"] is None and np.isclose(q["r"][0], 1)
    fig, axd = bf.panels("AB", figsize=(8, 4))
    r = bf.plot_sc_fc_scatter(SC, FC, aal, rois=[0, 1, 2, 3], ax=axd["B"])
    assert r.fig is not fig and all(a.figure is r.fig for a in r.axes)   # fills panel B's SubFigure


def test_brain_edges(aal):
    pytest.importorskip("nilearn")
    W = _fc(116)
    np.fill_diagonal(W, 0)
    p = bf.brain.plot_brain_edges(W, aal, top_pct=1, display_mode="z")
    r, c, w = p["edges"]
    assert len(w) == round(0.01 * 116 * 115 / 2) and (r < c).all() and (np.diff(w) <= 0).all()
    D = np.random.default_rng(3).random((116, 116))
    q = bf.brain.plot_brain_edges(bf.load_matrix(D, aal), aal, max_edges=20, display_mode="z")
    from matplotlib.patches import FancyArrow
    assert len(q["edges"][0]) == 20 and any(isinstance(x, FancyArrow) for x in q.ax.patches)
    s = bf.brain.plot_brain_edges(W - W.mean(), aal, absolute=True, top_pct=1, display_mode="z")
    assert (s["edges"][2] < 0).any() or (s["edges"][2] > 0).all()


def test_synthetic_dataset():
    d = bf.datasets.synthetic("schaefer100", n_subjects=5, seed=1)
    n = d.atlas.n_rois
    assert d.fc.shape == d.sc.shape == d.coupling.shape == (n, n) and d.controls.shape == (5, n, n)
    assert not bf.is_directed(d.fc) and not bf.is_directed(d.sc) and bf.is_directed(d.coupling)
    assert not bf.is_directed(d.controls) and (d.sc >= 0).all() and 0.2 < (d.sc == 0).mean() < 0.5
    dmn = d.atlas.members(list(d.atlas.network_names).index("DMN"))
    gap = (d.controls - d.patients).mean(0)[np.ix_(dmn, dmn)].mean()
    assert np.isclose(gap, 0.12, atol=0.02)
    assert np.array_equal(bf.datasets.synthetic(seed=3).fc, bf.datasets.synthetic(seed=3).fc)
