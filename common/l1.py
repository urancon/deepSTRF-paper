"""L1 penalty for the STRF models (L, LN, NRF), on the filter the model applies at eval time.

Every STRF in these models is followed by a BatchNorm, which makes the prediction invariant
to the STRF's scale; an L1 on the raw weights would only shrink them uniformly. The penalty
therefore acts on the BatchNorm-folded filter, w * gamma / sqrt(running_var + eps), per output
channel. Weights with no BatchNorm after them (the NRF readout) get plain L1.

Its weight is relative: lam = lam_rel * resp_var / P0, where resp_var is the variance of the
training PSTHs (about the loss of predicting the mean) and P0 the penalty at initialisation.
"""
from __future__ import annotations

import torch
from torch import nn


def terms(model: nn.Module) -> list[tuple[torch.Tensor, nn.Module | None]]:
    """(weight, BatchNorm or None) pairs of an L, LN or NRF model."""
    inner = getattr(model, "model", model)
    out = []
    ro = getattr(inner, "readout", None)
    if ro is not None and hasattr(ro, "strf"):                       # L / LN
        out.append((ro.strf.kernel.weight, ro.bn))
    core = getattr(inner, "core", None)
    if isinstance(core, nn.Sequential) and len(core) > 1 and hasattr(core[0], "kernel"):
        out.append((core[0].kernel.weight, core[1]))                 # NRF hidden STRFs
        for m in ro.modules():
            if isinstance(m, nn.Linear):
                out.append((m.weight, None))                         # NRF readout
    if not out:
        raise ValueError(f"no STRF weights in {type(inner).__name__}")
    return out


def penalty(ts) -> torch.Tensor:
    parts = []
    for w, bn in ts:
        if isinstance(bn, (nn.BatchNorm1d, nn.BatchNorm2d)):
            g = bn.weight if bn.affine else torch.ones_like(bn.running_var)
            s = g / torch.sqrt(bn.running_var.detach() + bn.eps)
            parts.append((w * s.view(-1, *([1] * (w.dim() - 1)))).abs().flatten())
        else:
            parts.append(w.abs().flatten())
    return torch.cat(parts).mean()


def add_to_loss(base_loss, model: nn.Module, lam_rel: float, resp_var: float):
    """(loss_fn, lam) with loss_fn = base_loss + lam * penalty(model)."""
    ts = terms(model)
    with torch.no_grad():
        p0 = float(penalty(ts))
    lam = lam_rel * resp_var / max(p0, 1e-12)

    def loss_fn(pred, gt, **kw):
        return base_loss(pred, gt, **kw) + lam * penalty(ts)
    return loss_fn, lam
