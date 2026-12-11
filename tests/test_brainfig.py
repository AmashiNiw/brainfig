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
