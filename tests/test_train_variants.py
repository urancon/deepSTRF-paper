"""Single-dataset variants of the scaling figure: size tier, nested sound subsets (tiled), populations,
alternative split files."""
import os
from types import SimpleNamespace

import pytest

from common import data

DATA = pytest.mark.skipif(not os.environ.get("PAPER_DATA_TESTS"), reason="needs data (PAPER_DATA_TESTS=1)")


def test_tiling_exact():
    kept = [3, 7, 11]
    t = data.tile(kept, n_full=10)                 # ceil(10 / 3) = 4 copies of each
    assert sorted(t) == sorted(kept * 4) and len(t) == 12
    assert data.tile(list(range(10)), 10) == list(range(10))
    for n, full in ((8, 517), (64, 517), (9, 76)):
        t = data.tile(list(range(n)), full)
        assert full <= len(t) < full + n and len(t) % n == 0      # epoch ~ the full training set


class _FakeDS:
    def __init__(self, cells):
        self.nrn_meta = [{"cell_id": c} for c in cells]
        self.I = list(range(len(cells)))
        self._iter_idx = [0, 1, 2]

    def _selected(self):
        return list(self.I)

    def select_population(self, idx):
        self.I = list(idx)


def test_population_cut_by_cell_id():
    u = SimpleNamespace(dataset=_FakeDS(["a", "b", "c", "d"]), train=[0, 1], val=[2], test=[])
    data.restrict_population(u, ["d", "b"])
    assert u.dataset._selected() == [1, 3]                       # order of the list irrelevant
    with pytest.raises(KeyError, match="zz"):
        data.restrict_population(SimpleNamespace(dataset=_FakeDS(["a"]), train=[], val=[], test=[]), ["zz"])


def test_subset_must_come_from_the_training_set():
    with pytest.raises(ValueError, match="not in the training set"):
        data.subset_positions({("x",): 0, ("y",): 1}, [0], [["y"]])
    assert data.subset_positions({("x",): 0, ("y",): 1}, [0, 1], [["y"]]) == [1]


def test_split_doc_with_per_seed_test():
    doc = {"key": ["name"], "test": [["t0"]], "seeds": {"0": {"train": [["a"]], "val": [["b"]]},
                                                         "1": {"train": [["b"]], "val": [["t0"]], "test": [["a"]]}}}
    ds = SimpleNamespace(_iter_idx=[0, 1, 2], stim_meta=[{"name": "a"}, {"name": "b"}, {"name": "t0"}])
    assert data._resolve("x", ds, doc, 0)[:3] == ([0], [1], [2])
    assert data._resolve("x", ds, doc, 1)[:3] == ([1], [2], [0])


@DATA
@pytest.mark.slow
def test_smoke_variants(tmp_path):
    from common import train
    import json
    cfg = train.fit("nat4", "icnet", 0, tmp_path / "a", smoke=True, device="cpu", tier="XL",
                    train_subset=json.load(open(data.REPO / "splits/scaling/subsets.json"))["nat4"]["subsets"]["0"]["16"])
    assert cfg["tier"] == "XL" and cfg["tile"] >= 1
    pops = json.load(open(data.REPO / "splits/scaling/populations.json"))["le"]["1"]["16"]["0"]
    cfg = train.fit("le", "statenet", 1, tmp_path / "b", smoke=True, device="cpu", split="lef", population=pops)
    assert cfg["N"] <= 16 and cfg["split"] == "lef"
