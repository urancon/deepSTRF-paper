import json

import numpy as np
import pytest
import torch

from rsa import frontend, predict


def test_gosselin_ac_frames():
    W, t = predict.frames("gosselin_ac", None)
    assert W.shape == (34, 300) and np.allclose(W.sum(1), 1)
    assert t[0] == pytest.approx(0.0435 - 0.5) and len(t) == 34
    a, b = frontend.window(t)
    assert t[a] < 0 <= t[a + 1] and t[b] > 0.75 >= t[b - 1]


def test_baseline_only_for_5ms_units():
    t5 = frontend.t5()
    P = np.full((2, 3, 300), 0.7)
    for unit in ("bagur_ephys", "gosselin_ephys", "aa2"):
        X, t = predict.finish(unit, P, t5)
        assert X.shape == (2, 3, 153) and np.allclose(X, 0) and len(t) == 153
    _, tg = predict.frames("gosselin_ac", None)
    X, _ = predict.finish("gosselin_ac", np.full((2, 3, 34), 0.7), tg)
    assert np.allclose(X, 0.7)


def test_seed_runs_must_be_real(tmp_path):
    run = tmp_path / "bagur_ephys__statenet__seed0"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(dict(smoke=True, max_epochs=None)))
    with pytest.raises(SystemExit, match="bagur_ephys__statenet__seed0"):
        predict.check_runs("bagur_ephys", tmp_path, [0])
    (run / "config.json").write_text(json.dumps(dict(smoke=False, max_epochs=5)))
    with pytest.raises(SystemExit, match="max_epochs"):
        predict.check_runs("bagur_ephys", tmp_path, [0])
    with pytest.raises(SystemExit, match="seed1"):
        predict.check_runs("bagur_ephys", tmp_path, [1])


# ------------------------------------------------------------------ data
@pytest.mark.data
@pytest.mark.slow
def test_bagur_2p_pooling_matches_the_dataset():
    from common import data
    u = data.build("bagur_2p", 0)
    W, t = predict.frames("bagur_2p", u)
    assert W.shape == (47, 298)
    np.testing.assert_array_equal(W, u.dataset.frame_pool_weights.numpy())
    np.testing.assert_array_equal(t, np.asarray(u.dataset.twop_frame_times_s))
    a, b = frontend.window(t)
    assert (a, b) == (14, 39)


def _fake_runs(root, unit, u, seeds):
    from common import models
    for s in seeds:
        torch.manual_seed(s)
        m = models.build("statenet", u.info.tier, u.F, u.N, u.info.dt_ms, signed=u.info.signed,
                         audio_fs=None, head_bn=False)
        d = root / f"{unit}__statenet__seed{s}"
        d.mkdir(parents=True)
        torch.save(m.state_dict(), d / "best.pt")
        (d / "config.json").write_text(json.dumps(dict(
            model="statenet", tier=u.info.tier, F=u.F, N=u.N, dt_ms=u.info.dt_ms, signed=u.info.signed,
            head_bn=False, audio_fs=None, smoke=False, max_epochs=None)))


@pytest.mark.data
@pytest.mark.slow
def test_seed_mean_on_two_probes(tmp_path):
    from common import data
    from rsa import probes
    unit = "bagur_ephys"
    u = data.build(unit, 0)
    _fake_runs(tmp_path / "runs", unit, u, (0, 1))
    pdir = tmp_path / "probes"
    pdir.mkdir()
    fam = probes.render_family("mouse")
    names = ["spectral_00_tone", "temporal_00_am"]
    for n in names:
        np.save(pdir / f"{n}.npy", fam[n])
    (pdir / "meta.json").write_text(json.dumps(dict(fs=192000, sounds=[dict(name=n) for n in names])))
    kw = dict(runs=tmp_path / "runs", device="cpu", cache=None)
    r = predict.seed_mean(unit, pdir, seeds=(0, 1), **kw)
    assert r["names"] == names and r["X"].shape == (2, u.N, 153) and np.isfinite(r["X"]).all()
    assert len(r["area"]) == len(r["cell_id"]) == len(r["snr"]) == u.N and len(r["t"]) == 153
    r0 = predict.seed_mean(unit, pdir, seeds=(0,), **kw)["X"]
    r1 = predict.seed_mean(unit, pdir, seeds=(1,), **kw)["X"]
    np.testing.assert_allclose(r["X"], (r0 + r1) / 2, atol=1e-5)


def test_batch_keeps_outputs_small():
    # MPS returns wrong values for some batch elements of very large outputs (bagur_2p, 16 x 29319 x 298)
    assert predict.batch_size(29319, 298) == 1
    assert predict.batch_size(926, 300) == 16
    for N, T in ((29319, 298), (4217, 300), (1972, 300), (483, 300)):
        assert predict.batch_size(N, T) * N * T <= 2 ** 24 or predict.batch_size(N, T) == 1


def _cache_for(tmp_path, names):
    runs = tmp_path / "runs"
    d = runs / "aa2__statenet__seed0"
    d.mkdir(parents=True, exist_ok=True)
    (d / "best.pt").write_bytes(b"weights v1")
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    np.save(cache / "X.npy", np.zeros((len(names), 1, 3), np.float32))
    (cache / "meta.json").write_text(json.dumps(dict(
        names=names, t=[0, 1, 2], runs=str(runs), seeds=[0], ckpts=predict.fingerprint("aa2", runs, [0]))))
    return runs, cache


def test_cache_is_not_reused_for_new_weights_or_probes(tmp_path):
    runs, cache = _cache_for(tmp_path, ["a", "b"])
    assert predict._cached("aa2", cache, runs, [0], ["a", "b"]) is not None
    assert predict._cached("aa2", cache, runs, [0], ["a", "c"]) is None          # another probe set
    (runs / "aa2__statenet__seed0" / "best.pt").write_bytes(b"retrained weights")
    assert predict._cached("aa2", cache, runs, [0], ["a", "b"]) is None          # retrained in place


def test_interrupted_prediction_leaves_no_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runs, cache = _cache_for(tmp_path, ["a", "b"])
    def boom(*a, **kw):
        raise KeyboardInterrupt
    monkeypatch.setattr(predict, "_predict", boom)
    u = SimpleNamespace(N=1, name="aa2")
    with pytest.raises(KeyboardInterrupt):
        predict._run("aa2", u, ["a", "b"], [None, None], runs, [0], "cpu", cache)
    assert not (cache / "meta.json").exists()
