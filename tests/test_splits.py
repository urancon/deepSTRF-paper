"""The frozen benchmark splits: complete, disjoint, test fixed across seeds, sizes as trained."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNITS = ["ns1", "ac1_wehr", "ac1_asari", "ac1_mgb", "aa2", "le", "aa4", "espejo", "nat4",
         "downer", "wingert", "gosselin_ephys", "gosselin_ac", "bagur_ephys", "bagur_2p"]
# seed-0 train/val/test sizes of the trained benchmark (provenance_benchmark.md, results_final)
SIZES0 = {"ns1": (14, 3, 3), "ac1_mgb": (18, 2, 6), "ac1_wehr": (33, 4, 14),
          "ac1_asari": (33, 5, 7), "aa2": (72, 16, 29), "le": (76, 10, 10),
          "aa4": (376, 50, 113), "espejo": (599, 66, 21), "nat4": (517, 58, 18),
          "downer": (703, 78, 21), "wingert": (4072, 128, 6), "gosselin_ephys": (230, 25, 52),
          "gosselin_ac": (230, 25, 52), "bagur_ephys": (98, 13, 29), "bagur_2p": (98, 13, 29)}


def _load(unit):
    return json.load(open(ROOT / "splits" / f"{unit}.json"))


@pytest.mark.parametrize("unit", UNITS)
def test_split_is_complete_and_disjoint(unit):
    doc = _load(unit)
    assert doc["unit"] == unit and doc["key"]
    # NS1 also has seed 5 (scaling panel A fits NS1 with six seeds)
    assert sorted(doc["seeds"]) == ["0", "1", "2", "3", "4"] + (["5"] if unit == "ns1" else [])
    test = {tuple(k) for k in doc["test"]}
    assert len(test) == len(doc["test"])
    for sd, s in doc["seeds"].items():
        tr, va = {tuple(k) for k in s["train"]}, {tuple(k) for k in s["val"]}
        assert len(tr) == len(s["train"]) and len(va) == len(s["val"])
        assert not (tr & va) and not (tr & test) and not (va & test), (unit, sd)


@pytest.mark.parametrize("unit", UNITS)
def test_seed0_sizes_match_training(unit):
    doc = _load(unit)
    s = doc["seeds"]["0"]
    assert (len(s["train"]), len(s["val"]), len(doc["test"])) == SIZES0[unit]


@pytest.mark.parametrize("unit", UNITS)
def test_train_val_pool_is_the_same_for_every_seed(unit):
    doc = _load(unit)
    pools = {sd: sorted(map(tuple, s["train"] + s["val"])) for sd, s in doc["seeds"].items()}
    assert all(p == pools["0"] for p in pools.values()), unit


def test_aa1_cells():
    ids = json.load(open(ROOT / "benchmark" / "aa1_cells.json"))
    assert len(ids) == len(set(ids)) == 100
