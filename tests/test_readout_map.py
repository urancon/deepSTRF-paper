import numpy as np
import pytest

from readout import map as rmap


def test_smoothness_of_a_gradient():
    rng = np.random.default_rng(0)
    Y = rng.uniform(0, 1, (500, 2))
    m = np.ones(500, bool)
    assert rmap.smoothness(Y, Y[:, 0], m) > 0.95
    assert abs(rmap.smoothness(Y, rng.permutation(Y[:, 0]), m)) < 0.15
    v = Y[:, 0].copy(); v[:50] = np.nan                     # NaN dropped before the neighbour search
    assert rmap.smoothness(Y, v, m) > 0.95


def test_own_share_two_clusters():
    rng = np.random.default_rng(1)
    W = np.r_[rng.normal(0, .1, (60, 8)) + np.eye(8)[0], rng.normal(0, .1, (40, 8)) + np.eye(8)[1]]
    ds = np.array(["a"] * 60 + ["b"] * 40)
    s = rmap.own_share(W, ds)
    assert s["a"][0] == pytest.approx(1.0) and s["a"][1] == pytest.approx(59 / 99)


def test_label_share_vs_chance():
    Y = np.r_[np.zeros((50, 2)), np.ones((50, 2)) * 10] + np.random.default_rng(2).normal(0, .1, (100, 2))
    lab = np.array(["A1"] * 50 + ["PEG"] * 50)
    share, chance = rmap.label_share(Y, lab, np.ones(100, bool))
    assert share == pytest.approx(1.0) and chance == pytest.approx(0.5)


def test_umap_is_deterministic():
    W = np.random.default_rng(3).standard_normal((120, 16))
    np.testing.assert_array_equal(rmap.umap(W), rmap.umap(W))


def test_umap_runs_in_float32_like_the_paper():
    W = np.random.default_rng(4).standard_normal((120, 16)).astype(np.float32)
    np.testing.assert_array_equal(rmap.umap(W.astype(np.float64)), rmap.umap(W))
    assert rmap.distances(W).dtype == np.float32
