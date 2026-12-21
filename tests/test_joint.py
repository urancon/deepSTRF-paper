import os
from types import SimpleNamespace

import pytest
import torch

from common import joint

HOP = 441


def _fake(T_bins=(1300, 200, 300), N=3, R=4):
    """Three sequences; neuron 2 never heard sequence 1."""
    g = torch.Generator().manual_seed(0)
    stims = [torch.randn(1, T * HOP, generator=g) for T in T_bins]
    responses = [[torch.rand(R, T, generator=g) if not (s == 1 and n == 2) else torch.full((1, 1), float("nan"))
                  for n in range(N)] for s, T in enumerate(T_bins)]
    meta = [dict(name=f"STIM_seq{s}.wav") for s in range(len(T_bins))]
    return SimpleNamespace(stims=stims, responses=responses, stim_meta=meta, N_neurons=N, audio_fs=44100,
                           dt=10.0, _nrn_masks_cache=None)


def test_chunk_cuts_training_only():
    d = _fake()
    new = joint.chunk(d, [0], chunk_bins=500, min_bins=50)
    assert [d.stim_meta[i]["chunk_bins"] for i in new] == [(0, 500), (500, 1000), (1000, 1300)]
    assert all(d.stim_meta[i]["parent"] == 0 for i in new)
    torch.testing.assert_close(d.stims[new[1]], d.stims[0][..., 500 * HOP:1000 * HOP])
    torch.testing.assert_close(d.responses[new[2]][0], d.responses[0][0][..., 1000:1300])
    assert len(d.stims) == 3 + 3                        # the other sequences are untouched
    d = _fake((1030,))
    assert len(joint.chunk(d, [0], chunk_bins=500, min_bins=50)) == 2     # 30-bin tail dropped


def test_collapse_keeps_absent_slots():
    d = _fake()
    joint.collapse_to_psth(d, [0, 1])
    assert d.responses[0][0].shape == (1, 1300) and tuple(d.responses[1][2].shape) == (1, 1)
    assert d.responses[2][0].shape[0] == 4                # not collapsed


def test_neuron_std_ignores_nan():
    d = _fake()
    d.responses[0][0][0, :10] = float("nan")
    sd = joint.neuron_std(d, [0, 1])
    v = torch.cat([d.responses[0][0].flatten(), d.responses[1][0].flatten()])
    assert sd[0] == pytest.approx(float(v[~v.isnan()].std()), rel=1e-6)
    assert sd[2] == pytest.approx(float(d.responses[0][2].std()), rel=1e-6)


def test_positions_by_name_raises_on_unknown():
    d = _fake()
    assert joint.positions(d, ["seq2", "seq0"]) == [0, 2]
    with pytest.raises(KeyError, match="seq9"):
        joint.positions(d, ["seq9"])


def test_base_rate_is_seeded():
    d = _fake()
    a = joint.base_rate(d, [0, 1, 2], seed=0)
    torch.manual_seed(123)
    assert joint.base_rate(d, [0, 1, 2], seed=0) == a
    assert a[0] > 0 and a[1] >= 4 * 1e-4


@pytest.mark.data
@pytest.mark.slow
def test_joint4_shapes():
    j = joint.build("joint4", seed=0)
    assert {k: s.stop - s.start for k, s in j.slices.items()} == dict(nat4=1116, espejo=540, ns1=119, wingert=2874)
    assert {k: len(v) for k, v in j.test.items()} == dict(nat4=18, espejo=21, ns1=3, wingert=6)
    assert len(j.train) == 17567 and len(j.val) == 254             # the paper run's config.json
    ns1 = j.dataset.stims[j.test["ns1"][0]]
    assert ns1.shape[-1] == 499 * 441
    assert j.base_rate[0] == pytest.approx(0.23825474083423615, rel=1e-6)


def test_arm_batch_and_tier():
    from common import joint
    assert len([a for a in joint.ARMS if len(joint.ARMS[a]) >= 2]) == 11
    for a in ("nat4", "espejo", "ns1"):
        assert joint.TIER[a] == "L"
    assert joint.TIER["wingert"] == "XL" and joint.TIER["joint"] == "XL" and joint.TIER["joint4"] == "XL"
    assert joint.batch_size("ns1") == 1 and joint.batch_size("joint3") == 16 and joint.batch_size("nat4") == 16
    assert joint.batch_size("ns1_wingert") == 32 and joint.batch_size("joint4") == 32


def test_ns1_fold_is_seed():
    import json
    from common import joint
    doc = json.load(open(joint.SPLITS / "scaling" / "joint_arms.json"))
    b = json.load(open(joint.SPLITS / "ns1.json"))
    assert sorted(joint.split_names("nat4_ns1", 0)["ns1"]["test"]) == sorted(t[0] for t in b["test"])
    assert sorted(joint.split_names("nat4_ns1", 2)["ns1"]["test"]) == sorted(doc["splits"]["ns1/1"]["test"])
    assert joint.split_names("joint4", 0)["nat4"] == {k: sorted(v) for k, v in
                                                     json.load(open(joint.SPLITS / "joint4.json"))["nat4"].items()}


def test_every_arm_seed_has_a_split():
    from common import joint
    for arm in joint.ARMS:
        for seed in (0, 1, 2):
            sp = joint.split_names(arm, seed)
            assert set(sp) == set(joint.ARMS[arm]), (arm, seed)
            seen = {}
            for d, s in sp.items():
                for part, names in s.items():
                    for n in names:
                        key = (d, n)
                        assert seen.setdefault(key, part) == part, (arm, seed, key)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("PAPER_DATA_TESTS"), reason="needs data (PAPER_DATA_TESTS=1)")
def test_smoke_combo_ns1_fold(tmp_path):
    from common.train import fit_joint
    cfg = fit_joint("nat4_ns1", "icnet", 1, tmp_path, smoke=True, device="cpu")
    assert cfg["tier"] == "XL" and cfg["batch_size"] == 16 and set(cfg["slices"]) == {"nat4", "ns1"}
