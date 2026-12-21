"""One fit: recipe, folded L1, two-stage LN, outputs on disk."""
import json

import pytest
import torch

from common import l1, models, train


def test_folded_l1_uses_the_batchnorm_scale():
    m = models.build("linear", "S", 6, 3, 10.0, signed=False)
    bn = m.readout.bn
    with torch.no_grad():
        bn.weight.copy_(torch.tensor([1.0, 2.0, -3.0]))
        bn.running_var.copy_(torch.tensor([4.0, 1.0, 9.0]))
    w = m.readout.strf.kernel.weight
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    expected = (w * scale.view(-1, *([1] * (w.dim() - 1)))).abs().mean()
    got = l1.penalty(l1.terms(m))
    assert torch.allclose(got, expected)


def test_folded_l1_strength_is_relative_to_the_response_variance():
    m = models.build("nrf", "S", 6, 3, 10.0, signed=False)
    base = lambda p, g, **kw: torch.zeros(())
    loss_fn, lam = l1.add_to_loss(base, m, lam_rel=0.01, resp_var=2.0)
    p0 = float(l1.penalty(l1.terms(m)).detach())
    assert lam == pytest.approx(0.01 * 2.0 / p0)
    assert float(loss_fn(None, None)) == pytest.approx(lam * p0, rel=1e-5)


def test_l1_rejects_models_without_strf():
    with pytest.raises(ValueError):
        l1.terms(models.build("statenet", "S", 18, 3, 10.0, signed=False))


def test_ln_needs_its_l_run(tmp_path):
    with pytest.raises(ValueError, match="ns1__linear__seed0"):
        train.fit("ns1", "linearnonlinear", 0, tmp_path / "ln", smoke=True)


def test_run_id():
    assert train.run_id("ns1", "statenet", 2) == "ns1__statenet__seed2"


@pytest.mark.data
def test_smoke_fit_writes_outputs(tmp_path):
    cfg = train.fit("ns1", "statenet", 0, tmp_path / "sn", smoke=True, device="cpu")
    for f in ("best.pt", "history.json", "config.json"):
        assert (tmp_path / "sn" / f).exists(), f
    saved = json.load(open(tmp_path / "sn" / "config.json"))
    assert saved == cfg
    assert cfg["tier"] == "S" and cfg["lr"] == 1e-3 and cfg["loss"] == "mse" and cfg["smoke"]


@pytest.mark.data
def test_two_stage_ln_trains_only_the_head(tmp_path):
    train.fit("ns1", "linear", 0, tmp_path / "l", smoke=True, device="cpu")
    train.fit("ns1", "linearnonlinear", 0, tmp_path / "ln", smoke=True, device="cpu",
              warm_from=tmp_path / "l")
    sd_l = torch.load(tmp_path / "l" / "best.pt", map_location="cpu")
    sd_ln = torch.load(tmp_path / "ln" / "best.pt", map_location="cpu")
    assert torch.equal(sd_l["readout.strf.kernel.weight"], sd_ln["readout.strf.kernel.weight"])


def test_waveform_models_never_train_on_mps(monkeypatch):
    """PyTorch's MPS backward of ICNet's long 1-D convolutions is wrong (first encoder layer
    gradient off by ~100% on 15 s of 96 kHz audio), so ICNet trains on CPU on a Mac."""
    from common import train
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train.torch.backends.mps, "is_available", lambda: True)
    assert train.pick_device("auto") == "mps"
    assert train.pick_device("auto", model="statenet") == "mps"
    assert train.pick_device("auto", model="icnet") == "cpu"
    assert train.pick_device("auto", model="icnet_lin") == "cpu"
    with pytest.raises(ValueError, match="MPS"):
        train.pick_device("mps", model="icnet")


@pytest.mark.parametrize("l_cfg,ln_kw", [
    (None, {}),                                                     # L never ran
    (dict(unit="ns1", seed=0, smoke=True, max_epochs=None), {}),    # L was a smoke run
    (dict(unit="ns1", seed=0, smoke=False, max_epochs=60), {}),     # L was capped
    (dict(unit="ns1", seed=1, smoke=False, max_epochs=None), {}),   # another seed
])
def test_ln_refuses_a_missing_or_mismatched_l_run(tmp_path, monkeypatch, l_cfg, ln_kw):
    monkeypatch.setattr(train.data, "build", lambda *a, **kw: pytest.fail("checked too late"))
    l_dir = tmp_path / "l"
    l_dir.mkdir()
    if l_cfg is not None:
        json.dump(l_cfg, open(l_dir / "config.json", "w"))
        torch.save({}, l_dir / "best.pt")
    with pytest.raises(ValueError, match="ns1__linear__seed0"):
        train.fit("ns1", "linearnonlinear", 0, tmp_path / "ln", warm_from=l_dir, **ln_kw)


@pytest.mark.data
def test_a_killed_run_resumes(tmp_path, monkeypatch):
    calls = {"n": 0}
    orig = train.Fitter._train_one_epoch

    def dies_in_epoch_2(self):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return orig(self)
    monkeypatch.setattr(train.Fitter, "_train_one_epoch", dies_in_epoch_2)
    with pytest.raises(KeyboardInterrupt):
        train.fit("ns1", "statenet", 0, tmp_path / "sn", smoke=True, device="cpu")
    first = torch.load(tmp_path / "sn" / "_state.pt", weights_only=False)["history"][0]
    cfg = train.fit("ns1", "statenet", 0, tmp_path / "sn", smoke=True, device="cpu")
    hist = json.load(open(tmp_path / "sn" / "history.json"))
    assert calls["n"] == 3 and cfg["epochs"] == 2           # epoch 0 was not trained again
    assert hist[0]["train_loss"] == pytest.approx(float(first["train_loss"]))
    assert not (tmp_path / "sn" / "_state.pt").exists()


def test_resume_refuses_state_of_another_kind(tmp_path):
    from common import train
    train._check_resume(tmp_path, dict(smoke=True, max_epochs=None))      # fresh folder: records the kind
    (tmp_path / "_state.pt").write_bytes(b"x")                            # killed mid-run
    train._check_resume(tmp_path, dict(smoke=True, max_epochs=None))      # same kind resumes
    with pytest.raises(SystemExit, match="_state.pt"):
        train._check_resume(tmp_path, dict(smoke=False, max_epochs=None))
