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
