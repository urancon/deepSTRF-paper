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


# ------------------------------------------------------------------ natural sounds (Task 6)
def test_source_time_shuffle_and_tempo():
    perm = [3, 1, 0, 2, 6, 5, 4]                       # 120 ms = 24 bins, 7 segments
    src = analysis.source_time("shf120", perm)
    k = np.arange(150)
    want = (np.array(perm)[k // 24] * 24 + k % 24).astype(float)
    want[want > 149] = np.nan                           # segment 6 reaches past the 750-ms excerpt
    np.testing.assert_array_equal(src, want)
    src = analysis.source_time("tmp2", None)
    np.testing.assert_array_equal(src[:75], 2.0 * np.arange(75))
    assert np.isnan(src[75:]).all()                     # past the 750-ms excerpt
    src = analysis.source_time("shf120", [6, 0, 1, 2, 3, 4, 5])   # segment 6 = source bins 144..167
    assert np.isnan(src).sum() == 18 and np.isnan(src[6:24]).all()
    assert analysis.source_time("orig", None) is None


def _lagged_population(lag=4, n=30, clips=6, seed=0):
    rng = np.random.default_rng(seed)
    perms, X, names = {}, [], []
    for c in range(clips):
        z = rng.standard_normal((n, 150))
        perm = list(rng.permutation(7))
        perms[f"S-c{c}"] = {"shf120": perm}
        for v in ("orig", "shf120"):
            R = 0.01 * rng.standard_normal((n, 153))
            src = np.arange(150) if v == "orig" else analysis.source_time(v, perm)
            for k in range(150):
                if 2 + lag + k < 153 and np.isfinite(src[k]):
                    R[:, 2 + lag + k] = z[:, int(src[k])]
            X.append(R)
            names.append(f"S-c{c}__{v}")
    return np.stack(X), names, perms


def test_aligned_permuted_response_is_one():
    # responses that follow the stimulus with no lag: the whole excerpt fits in the window
    X, names, perms = _lagged_population(lag=0)
    r = analysis.natural_curves(X, names, perms, versions=("shf120",), latency=0)
    assert r["Al"]["shf120"] == pytest.approx(1.0, abs=1e-9)
    assert r["Id"]["shf120"] < 0.99


def test_latency_recovers_a_known_lag():
    X, names, perms = _lagged_population(lag=4)
    assert analysis.natural_curves(X, names, perms, versions=("shf120",))["latency_ms"] == 20


def test_crossing_interpolates():
    x = [0.0, 1.0, 2.0]
    assert analysis.crossing(x, [1.0, 0.8, 0.2]) == pytest.approx(1.5)
    assert analysis.crossing(x, [0.4, 0.3, 0.2]) == 0.0
    assert analysis.crossing(x, [1.0, 0.9, 0.6]) is None


def test_breaks_paths():
    curve = {v: 0.9 for v in analysis.NATURAL_VERSIONS if v != "orig"}
    curve.update({"shf30": 0.6, "shf20": 0.4, "tmp2": 0.3})
    b = analysis.breaks(curve, measure="Al")
    assert b["shf"]["x"][0] == pytest.approx(np.log2(375))           # Al starts at 375 ms
    assert 2 ** b["shf"]["break_log2"] == pytest.approx(2 ** (np.log2(30) + 0.5 * np.log2(20 / 30)))
    assert b["tmp_up"]["break_log2"] == pytest.approx(1 / 2 + (0.9 - 0.5) / (0.9 - 0.3) * 1 / 2)
    assert b["tmp_down"]["break_log2"] is None
    assert analysis.breaks(curve, measure="Id")["shf"]["x"][0] == pytest.approx(np.log2(480))
