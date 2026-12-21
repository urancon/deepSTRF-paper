from types import SimpleNamespace

import numpy as np
import pytest
import torch

from readout import properties, strf


def test_lobes_on_a_known_strf():
    cfs = np.geomspace(200, 17700, 32)
    S = np.zeros((2, 32, 25))
    S[0, 10, 3] = 1.0                                   # one excitatory bin
    r = strf.lobes(S, cfs)
    assert r["bf"][0] == pytest.approx(cfs[10]) and r["lat"][0] == pytest.approx(30.0) and r["bal"][0] == 1.0
    assert np.isnan(r["bf"][1]) and np.isnan(r["lat"][1]) and np.isnan(r["bal"][1])     # flat: no lobe
    S[0, 20, 8] = -1.0
    r = strf.lobes(S[:1], cfs)
    assert r["bal"][0] == pytest.approx(0.0, abs=1e-9)


def test_ridge_recovers_a_planted_strf():
    rng = np.random.default_rng(0)
    X = [rng.standard_normal((32, 400)) for _ in range(30)]
    true = np.zeros((32, 25)); true[12, 4] = 1.0; true[13, 5] = -0.5
    def resp(x):
        y = sum(true[:, k] @ np.pad(x, ((0, 0), (k, 0)))[:, :x.shape[1]] for k in range(25))
        return (y + 0.3 * rng.standard_normal(x.shape[1]))[None]
    Y = [[resp(x)] for x in X]                          # one neuron, R = 1
    out = strf.ridge(X, Y, train=list(range(20)), val=list(range(20, 25)), test=list(range(25, 30)), n_neurons=1)
    est = out["strf"][0]
    assert np.unravel_index(np.argmax(est), est.shape) == (12, 4) and out["test_cc"][0] > 0.9


def test_timescale_of_an_ar1_psth():
    rng = np.random.default_rng(0)
    phi = np.exp(-10 / 50)                               # 50-ms decay at 10-ms bins
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    acf = properties.acf([np.stack([x, x])], max_lag=30)
    # discrete sum from lag 10 ms of exp(-t / 50): 10 / (1 - exp(-0.2)) = 55.2 ms
    assert properties.timescale_int(acf) == pytest.approx(10 / (1 - np.exp(-0.2)), rel=0.2)


def test_events_on_a_step():
    z = np.zeros((32, 300)); z[:, 100:200] = 1.0
    ev = properties.events(z)
    assert ev == [(100, "on"), (200, "off")]


def test_onoff_isolation():
    raw = [(0, 100, "on"), (0, 105, "off"), (0, 400, "on")]            # 105: 50 ms after the onset
    assert properties.isolated(raw) == [(0, 400, "on")]


def test_onoff_response():
    p = np.full(600, 1.0); p[401:408] = 3.0             # counts per bin, +2 in [t+10, t+80) ms
    r = SimpleNamespace(responses=[[torch.tensor(np.stack([p, p]), dtype=torch.float32)]], N_neurons=1)
    out = properties.onoff(r, [(0, 400, "on")])
    rate = p.mean() / 0.01
    assert out["on_n"][0] == pytest.approx((3.0 - 1.0) / 0.01 / rate)
    assert np.isnan(out["off_n"][0])


@pytest.mark.data
@pytest.mark.slow
def test_ns1_properties_use_unsmoothed_counts():
    from readout import recordings
    raw, smooth = recordings.load("ns1"), recordings.load("ns1", smoothed=True)
    a, b = properties.snr(raw), properties.snr(smooth)
    assert np.nanmedian(b) > 1.2 * np.nanmedian(a)        # smoothing inflates SNR: the default must be raw
    r = raw.responses[0][0]
    assert torch.equal(r, r.round())                       # counts


@pytest.mark.data
@pytest.mark.slow
def test_cochleagram_matches_wingert_release():
    from scipy.stats import spearmanr
    from common import data, joint
    w = data.load_dataset("wingert", waveform=True)
    spec = data.load_dataset("wingert")
    x = (w.stims[0] / w.stims[0].abs().max())[0].numpy()
    g = strf.cochleagram(x)
    ref = spec.stims[0][0].numpy()
    T = min(g.shape[1], ref.shape[1])
    rs = [spearmanr(g[f, :T], ref[f, :T]).statistic for f in range(32)]
    assert min(rs) >= 0.99


def test_rate_on_a_subset_of_sounds():
    r = SimpleNamespace(responses=[[torch.ones(2, 100)], [torch.full((2, 100), 3.0)]], N_neurons=1)
    assert properties.rate(r)[0] == pytest.approx(200.0)
    assert properties.rate(r, sounds=[0])[0] == pytest.approx(100.0)
