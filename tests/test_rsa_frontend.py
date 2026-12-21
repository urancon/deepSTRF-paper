import numpy as np
import pytest

from rsa import frontend


def test_trial_grid():
    t = frontend.t5()
    assert len(t) == 300 and t[0] == pytest.approx(-0.495) and t[-1] == pytest.approx(1.0)
    assert frontend.window(t) == (98, 250)          # 153 bins; index 2 = stimulus [0, 5) ms


def test_trial_places_the_probe_at_the_onset():
    fs = 48000
    x = frontend.trial(np.ones(fs // 10), fs)
    assert len(x) == int(1.52 * fs)
    assert x[:int(0.5 * fs)].sum() == 0 and x[int(0.5 * fs):int(0.6 * fs)].all() and x[int(0.6 * fs):].sum() == 0


def test_aa2_gain_roundtrip():
    pa = np.random.default_rng(0).standard_normal(1000) * 0.02
    np.testing.assert_allclose(frontend.finch_pa_from_raw(frontend.finch_raw_from_pa(pa)), pa)
    # 0 dBFS after the song-anchored gain is 90 dB SPL
    assert frontend.finch_pa_from_raw(10 ** (-15.48016059814345 / 20)) == pytest.approx(20e-6 * 10 ** (90 / 20))


def test_mouse_calibration():
    # Pa = steps x 20 uPa x 10^(-offset / 20): Bagur offset -23.66 dB, Gosselin -9.73 dB
    assert frontend.mouse_steps_from_pa(20e-6 * 10 ** (23.66 / 20), "bagur") == pytest.approx(1.0)
    assert frontend.mouse_steps_from_pa(20e-6 * 10 ** (9.73 / 20), "gosselin") == pytest.approx(1.0)


def test_unit_input_shapes():
    pa = frontend.trial(np.zeros(4800), 48000)
    assert frontend.unit_input("bagur_ephys", pa, 48000).shape[1] == 300
    assert frontend.unit_input("bagur_2p", pa, 48000).shape[1] == 298
    x = frontend.unit_input("aa2", pa, 48000)
    assert x.shape[0] == 32 and x.shape[1] >= 300


# ------------------------------------------------------------------ Review Focus 1: no front-end drift
def _training_pa(unit, ds):
    from common.data import data_paths
    m = ds.stim_meta
    if unit.startswith("bagur"):
        from deepSTRF.datasets.audio import _bagur2025_prepare as bp, _bagur2025_stims as bs
        s = next(i for i, x in enumerate(m) if x["name"] != "blank")
        steps = bs.load_wav_int16(bp.wav_dir(data_paths()["bagur"]), m[s]["name"])
        return s, frontend.mouse_pa_from_steps(steps.astype(np.float64), "bagur"), 192000, 100
    if unit.startswith("gosselin"):
        from deepSTRF.datasets.audio import _gosselin2025_prepare as gp, _gosselin2025_stims as gs
        steps = gs.load_wav_int16(gp.wav_dir(data_paths()["gosselin"]), m[0]["name"])
        return 0, frontend.mouse_pa_from_steps(steps.astype(np.float64), "gosselin"), 192000, \
            int(round(gs.ONSET_SAMPLES / 192000 * 1000 / 5.0))
    from pathlib import Path
    from deepSTRF.utils.audio_io import load_wav
    name = Path(str(m[0]["name"])).stem
    p = next((Path(data_paths()["aa2"]) / "all_stims").rglob(f"{name}.wav"))
    wav, sr = load_wav(str(p))
    return 0, frontend.finch_pa_from_raw(wav[0].numpy().astype(np.float64)), sr, None


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("unit", ["bagur_ephys", "gosselin_ephys", "aa2"])
def test_training_sound_through_probe_path(unit):
    from common import data
    u = data.build(unit, 0)
    s, pa, fs, onset_ref = _training_pa(unit, u.dataset)
    ref = u.dataset.stims[s][0].numpy()
    if onset_ref is None:                       # aa2: the sound from sample 0, no trial
        got = frontend.unit_input(unit, pa, fs) / u.stim_scale
        T = min(ref.shape[-1], got.shape[-1])
        a, b = ref[:, :T], got[:, :T]
    else:                                       # mouse: probe trial onset at bin 100 (0.5 s)
        got = frontend.unit_input(unit, frontend.trial(pa, fs), fs) / u.stim_scale
        T = min(ref.shape[-1] - onset_ref, got.shape[-1] - 100)
        a, b = ref[:, onset_ref:onset_ref + T], got[:, 100:100 + T]
    assert np.abs(a - b).max() < 1e-4 * (ref.max() - ref.min()), np.abs(a - b).max()
