"""Zebra-finch units in AA2's input format (scaling panels D and E finch)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from common import finch

DATA = pytest.mark.skipif(not os.environ.get("PAPER_DATA_TESTS"), reason="needs data (PAPER_DATA_TESTS=1)")


def test_aa2_format_shapes():
    T = 200                                            # 1 s at 5 ms
    w = torch.randn(1, T * 160)                        # 32 kHz, on the grid
    x = finch.aa2_format(w, gain_db=0.0)
    assert x.shape == (1, 32, T)
    assert (x >= -1e-5).all()                         # (x - mean) / std + mean / std = cube-root mel / std


def test_gain_applied_before_mel():
    w = torch.randn(1, 50 * 160)
    a, b = finch.aa2_format(w, gain_db=0.0), finch.aa2_format(w, gain_db=-20.0)
    c = finch.const()["aa2_format"]
    raw = lambda x: (x - c["stim_mean"] / c["stim_std"]) * c["stim_std"] + c["stim_mean"]   # noqa: E731
    # the mel power scales with the squared gain; after the cube root, by gain^(2/3)
    assert torch.allclose(raw(b), raw(a) * (0.1 ** (2 / 3)), rtol=1e-4, atol=1e-6)


def test_unit_names_and_parts():
    assert set(finch.PARTS) == {"finch_aa2", "finch_aa4x", "finch_le32", "finch_aa2aa4", "finch_aa2le",
                                "finch_aa4le", "finch_aa2aa4le"}
    assert finch.PARTS["finch_aa2aa4le"] == ("aa2", "aa4", "le")
    assert finch.batch_size(99) == 1 and finch.batch_size(100) == 16 and finch.batch_size(1001) == 32


def test_split_union_from_frozen_file():
    doc = finch.split_doc()
    tr = finch.split_keys("finch_aa2le", "folds", 1, doc)["train"]
    a, b = doc["folds"]["aa2"]["1"]["train"], doc["folds"]["le32"]["1"]["train"]
    assert sorted(map(tuple, tr)) == sorted(map(tuple, a + b))


@DATA
@pytest.mark.slow
def test_finch_inputs_match_paper(tmp_path):
    """First stimuli of AA4 and Le in AA2 format vs the training-time harness (reference exported locally)."""
    ref = os.environ.get("FINCH_INPUT_REF")
    if not ref:
        pytest.skip("FINCH_INPUT_REF not set")
    z = np.load(ref, allow_pickle=True)
    for part in ("aa4", "le"):
        ds = finch.part_dataset(part)
        for name, x in zip(z[f"{part}_names"], z[f"{part}_x"]):
            i = [str(m.get("name")) for m in ds.stim_meta].index(str(name))
            np.testing.assert_allclose(ds.stims[i].numpy(), x, atol=1e-4, rtol=1e-4)


@DATA
@pytest.mark.slow
def test_smoke_finch_concat(tmp_path):
    from common import train
    cfg = train.fit("finch_aa2aa4le", "statenet", 0, tmp_path / "f", smoke=True, device="cpu", split="folds")
    assert cfg["tier"] == "M" and cfg["dt_ms"] == 5.0 and Path(tmp_path / "f" / "best.pt").exists()


def test_aa2_rescaled_to_the_shared_scale(monkeypatch):
    from types import SimpleNamespace
    ds = SimpleNamespace(stims=[torch.ones(1, 32, 4)])
    from common import data
    monkeypatch.setattr(data, "_prepared", lambda u, w: (ds, None, 0.5, None, None))
    finch.part_dataset.cache_clear()
    x = finch.part_dataset("aa2").stims[0]
    finch.part_dataset.cache_clear()
    assert torch.allclose(x, torch.full((1, 32, 4), 0.5 / finch.const()["aa2_format"]["stim_std"]))
    assert ds.stims[0].max() == 1                       # the benchmark unit's data are untouched
