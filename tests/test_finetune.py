"""Fine-tuning from a pretrained core (scaling panel E)."""
import os

import pytest
import torch

from common import finetune, models

DATA = pytest.mark.skipif(not os.environ.get("PAPER_DATA_TESTS"), reason="needs data (PAPER_DATA_TESTS=1)")


def _pair():
    torch.manual_seed(0)
    src = models.build("statenet", "S", 8, 5, 5.0, signed=False)
    dst = models.build("statenet", "S", 8, 3, 5.0, signed=False)
    return src, dst


def test_core_loaded_without_readout():
    src, dst = _pair()
    before = {k: v.clone() for k, v in dst.state_dict().items()}
    head = finetune.load_core(dst, src.state_dict())
    assert head and all(k.startswith(finetune.HEAD_PREFIXES) for k in head)
    for k, v in dst.state_dict().items():
        if k.startswith(finetune.HEAD_PREFIXES):
            assert torch.equal(v, before[k]), k                 # fresh readout kept
        else:
            assert torch.equal(v, src.state_dict()[k]), k       # core = source


def test_frozen_core_stays_eval_and_unchanged():
    src, m = _pair()
    finetune.load_core(m, src.state_dict())
    net = finetune.freeze_core(m, m)
    net.train()
    core = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith(finetune.HEAD_PREFIXES)}
    assert all(not mod.training for n, mod in m.named_children() if n not in finetune.HEAD_CHILDREN)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        y = net(torch.randn(2, 1, 8, 40))
        y.pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    for k, v in m.state_dict().items():
        if k in core:
            assert torch.equal(v, core[k]), k                   # weights and BN running stats


def test_each_group_drops_once():
    w = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.AdamW([{"params": [w[0]], "lr": 1e-3}, {"params": [w[1]], "lr": 1e-4}])
    from deepSTRF.training import fitter
    with finetune.per_group_min_lr():
        sch = fitter.ReduceLROnPlateau(opt, mode="max", factor=0.2, patience=0, min_lr=1e-3 * 0.2)
    for _ in range(10):
        sch.step(0.0)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([2e-4, 2e-5])
    assert fitter.ReduceLROnPlateau is torch.optim.lr_scheduler.ReduceLROnPlateau    # patch undone


def test_ns1f_folds():
    assert finetune.ns1f_split_entry(0) == "benchmark seed 0"
    assert finetune.ns1f_split_entry(2) == "ns1/1"


@DATA
@pytest.mark.slow
def test_smoke_finetune(tmp_path):
    from common import train
    src = train.fit("wingert", "icnet", 0, tmp_path / "src", smoke=True, device="cpu", tier="S")
    for arm in ("ft_full", "ft_frozen"):
        cfg = train.fit("ns1f", "icnet", 0, tmp_path / arm, smoke=True, device="cpu", tier="S",
                        finetune=dict(source=str(tmp_path / "src"), arm=arm, core_lr_mult=0.1))
        assert cfg["finetune"]["arm"] == arm and cfg["dt_ms"] == 10.0
