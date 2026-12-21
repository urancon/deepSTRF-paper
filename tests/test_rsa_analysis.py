import numpy as np
import pytest

from rsa import analysis


def test_pearson_matrix_diagonal_nan():
    V = np.random.default_rng(0).standard_normal((20, 5))
    M = analysis.pearson_matrix(V)
    assert M.shape == (5, 5) and np.isnan(np.diag(M)).all()
    np.testing.assert_allclose(M[0, 1], np.corrcoef(V[:, 0], V[:, 1])[0, 1])


def test_gap_temporal_only():
    # same tuning across neurons, different envelopes: identical window means, different time courses
    rng = np.random.default_rng(1)
    gain = rng.uniform(0.5, 2, 40)
    env = rng.standard_normal((6, 30))
    env -= env.mean(1, keepdims=True)
    W = gain[None, :, None] * (1.0 + env[:, None, :])
    W += 0.01 * rng.standard_normal(W.shape)
    g = analysis.gap(W)
    assert g["Id"] > 0.99 and g["gap"] > 0.5 and g["gap"] == pytest.approx(g["Id"] - g["Sq"])


def test_gap_of_flat_time_courses_is_zero():
    # sounds differ in tuning only and every response is flat over the window: the time-resolved code
    # repeats the time-averaged one, so Id = Sq exactly
    rng = np.random.default_rng(2)
    W = np.repeat(rng.uniform(0, 1, (6, 40))[:, :, None], 30, axis=2)
    g = analysis.gap(W)
    assert g["gap"] == pytest.approx(0, abs=1e-12) and g["Id"] < 0.9


def test_gap_ignores_pairs_with_a_flat_code():
    W = np.random.default_rng(3).standard_normal((5, 10, 8))
    W[2] = 0.0                                          # a silent sound: undefined correlations
    g = analysis.gap(W)
    assert np.isfinite([g["Id"], g["Sq"], g["gap"]]).all()


def test_gate_keeps_threshold():
    pred = dict(area=["CN", "CN", "CN", "IC", "CN"], snr=[0.01, 0.00999, float("nan"), 0.5, 0.2])
    np.testing.assert_array_equal(analysis.population(pred, "CN (G)"), [0, 4])
    np.testing.assert_array_equal(analysis.population(pred, "IC (G)"), [3])
    pred = dict(area=["IC", "TH", "IC"], snr=[float("nan")] * 3)          # Bagur: no gate
    np.testing.assert_array_equal(analysis.population(pred, "IC (B)"), [0, 2])


def test_finch_field_l_pools_its_areas():
    pred = dict(area=["L2a", "L", "mld", "L3", "CM", "None"], snr=[1.0] * 6)
    np.testing.assert_array_equal(analysis.population(pred, "Field L"), [0, 1, 3])


def test_populations_cover_panel_b():
    assert list(analysis.POPULATIONS) == ["IC 2p", "TH 2p", "AC 2p", "AC 2p (G)", "CN (G)", "IC (G)",
                                          "IC (B)", "TH (B)", "MLd", "OV", "Field L", "CM"]
    assert set(analysis.SOUND_REFERENCE.values()) == set(analysis.REFERENCES)


def test_panel_a_on_known_matrices():
    rng = np.random.default_rng(4)
    W = rng.standard_normal((4, 12, 10))
    pred = dict(names=["a", "b", "c", "d"], area=["IC"] * 8 + ["TH"] * 4, X=W)
    r = analysis.panel_a(pred, ["a", "c", "d"])
    assert r["Id"].shape == (3, 3)
    g = analysis.gap(W[[0, 2, 3]][:, :8])
    assert r["mean_Id"] == pytest.approx(g["Id"]) and r["gap"] == pytest.approx(g["gap"])
    np.testing.assert_allclose(r["diff"], r["Id"] - r["Sq"])


# ------------------------------------------------------------------ data: Review Focus 4
COUNTS = {"CN (G)": 338, "IC (G)": 174, "AC 2p (G)": 2988, "IC (B)": 442, "TH (B)": 484, "IC 2p": 5936,
          "TH 2p": 3969, "AC 2p": 19414, "MLd": 136, "OV": 59, "Field L": 186, "CM": 36}


@pytest.mark.data
@pytest.mark.slow
def test_population_counts():
    from common import data
    from rsa import predict
    got = {}
    for unit in predict.UNITS:
        nm = predict._neurons(data.build(unit, 0))
        for label, p in analysis.POPULATIONS.items():
            if p["unit"] == unit:
                got[label] = len(analysis.population(nm, label))
    assert got == COUNTS
