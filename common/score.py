"""Test-set scores per neuron.

Test cohort (defined by the data, the same for every model): neurons with at least two valid
test time bins and a non-flat test PSTH. Predictions run on full test sequences, one stimulus
at a time. Raw cc = Pearson correlation with the PSTH over the concatenated test stimuli;
cc_norm = Schoppe et al. (2016) normalised cc, falling back to the raw cc where it is undefined
(single repeat, no signal power). A constant prediction scores 0 inside the cohort; neurons
outside the cohort get NaN.

SNR = Sahani-Linden signal-to-noise ratio over all stimuli (gated units only: the benchmark
reports neurons with SNR > 0.01 on AA4, Gosselin and Bagur).
"""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from deepSTRF.metrics.performance import _per_stim_sp_np
from deepSTRF.metrics.streaming import StreamingCorrcoef
from deepSTRF.utils import neural_collate

from common.data import Unit

SNR_GATE = 0.01


def _test_loader(u: Unit):
    return DataLoader(Subset(u.dataset, u.test), batch_size=1, shuffle=False,
                      collate_fn=neural_collate)


def cohort(u: Unit) -> torch.Tensor:
    n = s1 = s2 = 0
    for b in _test_loader(u):
        psth = torch.nanmean(b["responses"], dim=2, keepdim=True).double()
        x = torch.nan_to_num(psth, nan=0.0)
        n = n + (~psth.isnan()).sum((0, 2, 3)).double()
        s1, s2 = s1 + x.sum((0, 2, 3)), s2 + (x * x).sum((0, 2, 3))
    mean = s1 / n.clamp(min=1)
    return (n >= 2) & (s2 / n.clamp(min=1) - mean ** 2 > 1e-8)


def finalize(raw: torch.Tensor, sch: torch.Tensor, coh: torch.Tensor):
    cn = torch.where(sch.isnan(), raw, sch)
    zero = lambda v: torch.where(coh & v.isnan(), torch.zeros_like(v), v)
    nan = lambda v: torch.where(coh, v, torch.full_like(v, float("nan")))
    return nan(zero(raw)), nan(zero(cn))


@torch.no_grad()
def predict_scores(model, u: Unit, device: str = "cpu"):
    """(raw cc, Schoppe cc) per selected neuron, streamed over the test stimuli."""
    model.eval().to(device)
    m_raw, m_sch = StreamingCorrcoef(), StreamingCorrcoef("schoppe")
    for b in _test_loader(u):
        p = model(b["stims"].to(device)).cpu()
        m_raw.update(p, b["responses"])
        m_sch.update(p, b["responses"])
    return m_raw.compute(), m_sch.compute()


def snr(ds) -> torch.Tensor:
    """Sahani-Linden SNR per neuron of the full population (length-weighted over stimuli)."""
    S, N, nan = len(ds.responses), ds.N_neurons, float("nan")
    w, wsp, wnp = torch.zeros(N), torch.zeros(N), torch.zeros(N)
    for s in range(S):
        rows = ds.responses[s]
        real = [r for r in rows if tuple(r.shape) != (1, 1)]
        R = max([1] + [int(r.shape[0]) for r in real])
        T = max([1] + [int(r.shape[1]) for r in real])
        resp = torch.full((N, R, T), nan)
        for n, r in enumerate(rows):
            if tuple(r.shape) != (1, 1):
                resp[n, :r.shape[0], :r.shape[1]] = r
        sp, np_, tv = _per_stim_sp_np(resp, ~torch.isnan(resp))
        c = tv > 0
        w = w + tv
        wsp = wsp + torch.where(c, tv * sp, torch.zeros_like(sp))
        wnp = wnp + torch.where(c, tv * np_, torch.zeros_like(np_))
    q = w > 0
    sp = torch.where(q, wsp / w.clamp(min=1), torch.full((N,), nan))
    np_ = torch.where(q, wnp / w.clamp(min=1), torch.full((N,), nan))
    return sp / np_.clamp(min=1e-12)


def score(model, u: Unit, device: str = "cpu", with_snr: bool | None = None) -> pd.DataFrame:
    """One row per selected neuron: cell_id, area, in_aa1, snr, raw_cc, cc_norm."""
    coh = cohort(u)
    raw, cn = finalize(*predict_scores(model, u, device), coh)
    ds, sel = u.dataset, u.dataset._selected()
    with_snr = u.info.gated if with_snr is None else with_snr
    s = snr(ds)[sel] if with_snr else torch.full((len(sel),), float("nan"))
    meta = [ds.nrn_meta[n] for n in sel]
    return pd.DataFrame(dict(
        neuron=range(len(sel)),
        cell_id=[str(m.get("cell_id", m.get("uid", n))) for m, n in zip(meta, sel)],
        area=[str(m.get("area", "")) for m in meta],
        in_aa1=[bool(m.get("in_aa1", False)) for m in meta],
        snr=s.tolist(), raw_cc=raw.tolist(), cc_norm=cn.tolist()))
