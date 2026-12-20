"""Unit builders: same neurons, split sizes and input scaling as the trained benchmark."""
import json
from pathlib import Path

import pytest

from common import data

REF = json.load(open(Path(__file__).parent / "ref_units.json"))
SMALL = ["ns1", "ac1_wehr", "ac1_asari", "ac1_mgb", "aa2", "le"]
ALL = [u if u in SMALL else pytest.param(u, marks=pytest.mark.slow) for u in sorted(REF)]


def test_unit_table():
    assert sorted(data.UNITS) == sorted(REF) or set(REF) <= set(data.UNITS)
    assert len(data.UNITS) == 15
    for u, ref in REF.items():
        info = data.UNITS[u]
        assert (info.tier, info.batch_size, info.signed, info.chunks) == \
            (ref["tier"], ref["bs"], ref["signed"], ref["chunks"]), u


def test_unknown_unit():
    with pytest.raises(KeyError, match="unknown unit"):
        data.build("nope", 0)


def test_missing_stimulus_raises():
    class DS:
        _iter_idx = [0, 1]
        stim_meta = [{"name": "a"}, {"name": "b"}]
    doc = {"key": ["name"], "test": [["c"]], "seeds": {"0": {"train": [["a"]], "val": [["b"]]}}}
    with pytest.raises(KeyError, match="ns1.*'c'"):
        data._resolve("ns1", DS(), doc, 0)


@pytest.mark.data
@pytest.mark.parametrize("unit", ALL)
def test_build_matches_training(unit):
    ref = REF[unit]
    for seed in (0, 3):
        u = data.build(unit, seed)
        n_tr, n_va, n_te = ref["sizes"][str(seed)]
        n_drop = len(u.dropped)
        assert len(u.train) + len(u.val) + len(u.test) + n_drop == n_tr + n_va + n_te
        if unit != "aa2":
            assert (len(u.train), len(u.val), len(u.test)) == (n_tr, n_va, n_te)
        assert u.N == ref["N"] and u.F == ref["F"]
        # AA2: the training-time std counted the 12 duplicate entries twice (-2 %)
        tol = 0.03 if unit == "aa2" else 1e-5
        assert u.stim_scale == pytest.approx(ref["stim_std"], rel=tol)


@pytest.mark.data
def test_smoke_is_small_and_full_is_full():
    s = data.build("ns1", 0, smoke=True)
    assert len(s.train) <= 4 and len(s.val) <= 2 and len(s.test) <= 2 and 0 < s.N <= 32
    f = data.build("ns1", 0)
    assert (len(f.train), len(f.val), len(f.test)) == (14, 3, 3) and f.N == 119


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("unit", ["gosselin_ac", "bagur_2p"])
def test_imaging_waveforms_cover_the_fine_grid(unit):
    """ICNet on imaging units: waveforms at wav_fs, one hop per fine bin of the pooling matrix."""
    u = data.build(unit, 0, smoke=True, waveform=True)
    hop = round(u.info.wav_fs * u.info.dt_ms / 1000)
    assert {x.shape[-1] for x in u.dataset.stims} == {u.frame_pool.shape[1] * hop}


@pytest.mark.data
def test_builds_of_one_unit_share_the_dataset():
    a, b = data.build("ns1", 0), data.build("ns1", 1)
    assert a.dataset is b.dataset and a.stim_scale == b.stim_scale and a.test == b.test
    s = data.build("ns1", 0, smoke=True)
    assert s.dataset is not a.dataset and s.N <= 32 < data.build("ns1", 2).N


@pytest.mark.data
@pytest.mark.parametrize("unit", ["ac1_wehr", "ac1_mgb",
                                  pytest.param("wingert", marks=pytest.mark.slow)])
def test_smoke_split_stays_valid_when_stimuli_drop_out(unit):
    """Keeping 32 neurons can hide stimuli none of them heard: the split must follow, and every
    split keeps stimuli with data (Wingert: each recording heard only some sounds)."""
    u = data.build(unit, 0, smoke=True)
    n = len(u.dataset)
    assert u.train and u.val and u.test and max(u.train + u.val + u.test) < n
    for i in u.train + u.val + u.test:
        u.dataset[i]


def test_aa2_drops_exactly_the_known_duplicates():
    """Only the 12 duplicate AA2 entries (2 of them test entries) may be dropped; any other
    split key the loader lacks is an error."""
    class DS:
        _iter_idx = [0, 1]
        stim_meta = [{"name": "a", "type": "songrip"}, {"name": "b", "type": "songrip"}]
    doc = {"key": ["name", "type"], "test": [["b", "songrip"]],
           "seeds": {"0": {"train": [["a", "songrip"], ["a", "conspecific"]], "val": []}}}
    with pytest.raises(KeyError, match="aa2.*12"):
        data._resolve("aa2", DS(), doc, 0)
