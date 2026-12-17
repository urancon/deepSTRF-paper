"""Test scoring reproduces the benchmark's per-neuron scores for the published seed-0 models."""
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from common import data, score

REF = Path(__file__).resolve().parents[1] / "benchmark" / "results" / "neurons.csv.gz"


class _Unscaled(nn.Module):
    """Hub models carry the input scaling in their first layer: feed them raw spectrograms."""
    def __init__(self, m, scale):
        super().__init__()
        self.m, self.scale = m, scale

    def forward(self, x):
        return self.m(x * self.scale)


def test_cohort_and_fallbacks():
    raw = torch.tensor([0.5, float("nan"), float("nan"), 0.2])
    sch = torch.tensor([0.6, float("nan"), float("nan"), float("nan")])
    cohort = torch.tensor([True, True, False, True])
    r, c = score.finalize(raw, sch, cohort)
    assert r.tolist()[:2] == [0.5, 0.0] and torch.isnan(r[2])
    assert c.tolist()[0] == pytest.approx(0.6) and c[1] == 0 and torch.isnan(c[2])
    assert c[3] == pytest.approx(0.2)        # Schoppe undefined -> raw cc


@pytest.mark.data
@pytest.mark.parametrize("unit,repo", [("ns1", "deepSTRF/statenet-ns1"),
                                       ("aa2", "deepSTRF/statenet-aa2"),
                                       ("le", "deepSTRF/statenet-le")])
def test_hub_models_reproduce_reference(unit, repo):
    from deepSTRF.models.audio import StateNet
    u = data.build(unit, 0)
    m = _Unscaled(StateNet.from_pretrained(repo, map_location="cpu"), u.stim_scale)
    got = score.score(m, u, device="cpu")
    ref = pd.read_csv(REF)
    ref = ref[(ref.unit == unit) & (ref.model == "statenet") & (ref.seed == 0)]
    j = got.merge(ref, on="cell_id", suffixes=("", "_ref"))
    assert len(j) == len(ref) == len(got)
    ok = j.raw_cc_ref.notna()
    assert (j.raw_cc.notna() == ok).all()                       # same test cohort
    moved = {"rr3334_2_B", "pupu0333_1_B"} if unit == "aa2" else set()   # AA2 duplicates
    keep = ok & ~j.cell_id.isin(moved)
    # hub models carry the input scale folded into their first layer (float32 rounding)
    assert (j.raw_cc - j.raw_cc_ref)[keep].abs().max() < 5e-4
    assert (j.cc_norm - j.cc_norm_ref)[keep].abs().max() < 5e-4


@pytest.mark.data
def test_snr_matches_reference_on_a_gated_unit():
    u = data.build("bagur_ephys", 0)
    snr = score.snr(u.dataset)[u.dataset._selected()]
    ref = pd.read_csv(REF)
    ref = ref[(ref.unit == "bagur_ephys") & (ref.model == "statenet") & (ref.seed == 0)]
    assert len(ref) == len(snr)
    assert torch.allclose(snr, torch.tensor(ref.snr.values, dtype=snr.dtype), atol=1e-5,
                          equal_nan=True)
