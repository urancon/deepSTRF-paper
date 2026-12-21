"""Fine-tuning from a pretrained core (scaling figure, panel E), and the NS1 unit it uses.

A pretrained model's core (everything but its readout) is loaded into a model of the target dataset with a fresh
readout (the benchmark's output initialisation). Two arms:
  ft_full    every parameter trains; the core at core_lr_mult (0.1) x the benchmark lr, the readout at the
             benchmark lr; each parameter group drops its lr once (x0.2) as in the benchmark schedule.
  ft_frozen  the core is frozen (no gradient, kept in eval mode so its BatchNorm statistics stay those of the
             pretraining); only the readout trains, at the benchmark lr.
Sources (core seed k -> fine-tune seed k): ICNet XL trained on Wingert (the benchmark run), StateNet M trained on
AA4 in AA2's format (finch_aa4x, 'seeds' splits). The model takes the source's tier.

ns1f: NS1 on the Wingert ICNet grid, as the paper's fine-tuning runs read it: wavs resampled to 44.1 kHz, ONE fixed
gain for every sound (0.02202 = median Wingert training RMS / median NS1 RMS, so the Wingert core sees NS1 at the
level it was trained on; no peak normalisation), responses = the benchmark's smoothed 5-ms responses summed in
pairs (499 x 10-ms bins), test fold = seed (fold 0 = the benchmark seed-0 split; folds 1, 2 as the joint runs).
"""
from __future__ import annotations

import contextlib
import json

import torch
from torch import nn

from common import data

HEAD_CHILDREN = ("readout", "decoder")
HEAD_PREFIXES = tuple(f"{h}." for h in HEAD_CHILDREN)


def load_core(m: nn.Module, state: dict) -> list:
    """Load every non-readout tensor of `state` into `m`; returns the readout keys left at their init."""
    core = {k: v for k, v in state.items() if not k.startswith(HEAD_PREFIXES)}
    missing, unexpected = m.load_state_dict(core, strict=False)
    if unexpected or not all(k.startswith(HEAD_PREFIXES) for k in missing):
        raise ValueError(f"core does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return list(missing)


def core_modules(m: nn.Module) -> list:
    return [mod for name, mod in m.named_children() if name not in HEAD_CHILDREN]


def param_groups(m: nn.Module, lr: float, core_lr_mult: float, weight_decay: float) -> list:
    head = [p for n, p in m.named_parameters() if n.startswith(HEAD_PREFIXES)]
    ids = {id(p) for p in head}
    core = [p for p in m.parameters() if id(p) not in ids]
    return [{"params": head, "lr": lr, "weight_decay": weight_decay},           # group 0 = readout
            {"params": core, "lr": lr * core_lr_mult, "weight_decay": weight_decay}]


class _FrozenCore(nn.Module):
    """Wraps the trained network; after every .train() the core modules of `m` go back to eval mode."""
    def __init__(self, net: nn.Module, m: nn.Module):
        super().__init__()
        self.net = net
        self._core = core_modules(m)

    def train(self, mode: bool = True):
        super().train(mode)
        for mod in self._core:
            mod.eval()
        return self

    def forward(self, x):
        return self.net(x)


def freeze_core(net: nn.Module, m: nn.Module) -> nn.Module:
    for mod in core_modules(m):
        for p in mod.parameters():
            p.requires_grad_(False)
    return _FrozenCore(net, m)


@contextlib.contextmanager
def per_group_min_lr():
    """Fitter pins min_lr to the FIRST group's lr x factor for every group; with a slower core group that floor
    would raise the core's lr at the drop. Inside this context each group's floor is its own lr x factor."""
    from deepSTRF.training import fitter
    orig = fitter.ReduceLROnPlateau

    def make(optimizer, mode="min", factor=0.1, min_lr=0, **kw):
        if len(optimizer.param_groups) > 1:
            min_lr = [g["lr"] * factor for g in optimizer.param_groups]
        return orig(optimizer, mode=mode, factor=factor, min_lr=min_lr, **kw)
    fitter.ReduceLROnPlateau = make
    try:
        yield
    finally:
        fitter.ReduceLROnPlateau = orig


# ------------------------------------------------------------------------------ ns1f
def const() -> dict:
    return json.load(open(data.REPO / "scaling" / "inputs" / "finch_format.json"))["ns1f"]


def ns1f_split_entry(seed: int) -> str:
    """The joint runs' NS1 fold of `seed` (splits/scaling/joint_arms.json)."""
    doc = json.load(open(data.SPLITS / "scaling" / "joint_arms.json"))
    return doc["runs"]["ns1"][str(seed)]["ns1"]


def build_ns1f(seed: int, smoke: bool = False) -> data.Unit:
    from common import joint
    ds = joint._ns1(gain=const()["gain"])
    sp = joint.split("ns1", {"ns1": ds}, seed)["ns1"]
    info = data.UnitInfo(10.0, "S", 1, wav_fs=joint.AUDIO_FS)
    train, val, test = (list(x) for x in sp)
    train0 = list(joint.split("ns1", {"ns1": ds}, 0)["ns1"][0])
    if smoke:
        train, val, test = data._smoke(ds, train, val, test)
        train0 = list(train)
    return data.Unit("ns1f", info, ds, train, val, test, None, None, [], train0)
