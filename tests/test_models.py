"""Model builders: same architectures and sizes as the trained benchmark, causal, signed-aware."""
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from common import models
from common.data import UNITS

REF = json.load(open(Path(__file__).parent / "ref_models.json"))
CELLS = [pytest.param(c, marks=pytest.mark.slow) if r["N"] > 2000 else c
         for c, r in sorted(REF.items())]


def _build(ref):
    return models.build(ref["model"], ref["tier"], ref["F"], ref["N"], ref["dt_ms"],
                        signed=ref["signed"], audio_fs=UNITS[ref["unit"]].wav_fs,
                        head_bn=ref["head_bn"])


@pytest.mark.parametrize("cell", CELLS)
def test_parameter_count_matches_training(cell):
    ref = REF[cell]
    n = sum(p.numel() for p in _build(ref).parameters())
    assert n == ref["params"], (cell, n, ref["params"])


def test_model_set_per_unit():
    assert models.model_for("ac1_wehr", "icnet") == "icnet_lin"
    assert models.model_for("bagur_2p", "icnet") == "icnet_lin"
    assert models.model_for("ns1", "icnet") == "icnet"
    assert models.MODELS == ["linear", "linearnonlinear", "nrf", "wingertcnn",
                             "transformer_windowed", "statenet", "icnet"]


def test_signed_units_get_signed_heads():
    m = models.build("linearnonlinear", "S", 53, 25, 10.0, signed=True)
    heads = [h for h in m.modules() if hasattr(h, "non_negative_output")]
    assert heads and not any(h.non_negative_output for h in heads)
    with pytest.raises(ValueError, match="signed"):
        models.build("icnet", "S", 53, 25, 10.0, signed=True, audio_fs=96000)


def test_statenet_encoder():
    assert models.statenet_encoder(34) == {"kernel_size": 7, "stride": 3}
    assert models.statenet_encoder(18) == {"kernel_size": 5, "stride": 2}
    assert models.statenet_encoder(54) == {"kernel_size": 9, "stride": 4}


def test_balanced_strides():
    assert models.balanced_strides(441, 5) == [7, 7, 3, 3, 1]
    for total in (240, 441, 640, 960):
        s = models.balanced_strides(total, 5)
        assert torch.tensor(s).prod().item() == total and s == sorted(s, reverse=True)


@pytest.mark.parametrize("model", ["linear", "linearnonlinear", "nrf", "wingertcnn",
                                   "transformer_windowed", "statenet"])
def test_causal(model):
    torch.manual_seed(0)
    m = models.build(model, "S", 18, 5, 10.0, signed=False).eval()
    x = torch.randn(1, 1, 18, 60)
    y = m(x)
    x2 = x.clone()
    x2[..., 40:] = torch.randn_like(x2[..., 40:])
    y2 = m(x2)
    assert torch.allclose(y[..., :40], y2[..., :40], atol=1e-5)
    assert y.shape == (1, 5, 1, 60)


def test_head_bn():
    m = models.build("wingertcnn", "S", 31, 7, 5.0, signed=False, head_bn=True)
    assert isinstance(m.dense_to_cells, nn.Sequential)
    assert isinstance(m.dense_to_cells[1], nn.BatchNorm1d)


def test_chunked_matches_full_length_shape():
    m = models.build("statenet", "S", 18, 5, 10.0, signed=False)
    c = models.chunked(m, 4).eval()
    y = c(torch.randn(2, 1, 18, 101))
    assert y.shape == (2, 5, 1, 101)
    assert models.chunked(m, 1) is m


def test_init_output_statenet_and_linear():
    m = models.build("statenet", "S", 18, 5, 10.0, signed=False)
    models.init_output(m, "statenet", base_rate=0.03, resp_std=0.2, signed=False)
    assert torch.allclose(m.readout.fc.bias, torch.full((5,), 0.03))
    m = models.build("linear", "S", 18, 5, 10.0, signed=False)
    models.init_output(m, "linear", base_rate=0.03, resp_std=0.2, signed=False)
    assert torch.allclose(m.readout.bn.weight, torch.full((5,), 0.2))
    m = models.build("statenet", "S", 18, 5, 10.0, signed=True)
    b = m.readout.fc.bias.clone()
    models.init_output(m, "statenet", base_rate=0.03, resp_std=0.2, signed=True)
    assert torch.equal(m.readout.fc.bias, b)        # signed units keep the default init
