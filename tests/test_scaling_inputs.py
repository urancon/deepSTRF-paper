"""The scaling figure's frozen inputs: subsets, populations, reference panels, joint and finch splits."""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
S = REPO / "splits" / "scaling"
INP = REPO / "scaling" / "inputs"
load = lambda p: json.load(open(p))          # noqa: E731


def test_subsets_nested():
    doc = load(S / "subsets.json")
    for unit in ("nat4", "le"):
        for seed, by_n in doc[unit]["subsets"].items():
            ns = sorted(by_n, key=int)
            assert int(ns[-1]) == doc[unit]["full"]
            for a, b in zip(ns, ns[1:]):
                sa, sb = {tuple(k) for k in by_n[a]}, {tuple(k) for k in by_n[b]}
                assert len(sa) == int(a) and sa <= sb, (unit, seed, a, b)


def test_reference_panels_size():
    panels, pops = load(INP / "neuron_panels.json"), load(S / "populations.json")
    for unit in ("nat4", "le"):
        p = panels[unit]
        assert len(p) == len(set(p)) == 64
        for seed, by_n in pops[unit].items():
            for n, by_g in by_n.items():
                if int(n) >= 64:
                    assert set(p) <= set(by_g["0"]), (unit, seed, n)
                if n == "16":                         # four groups partition the panel
                    assert sorted(sum(by_g.values(), [])) == sorted(p), (unit, seed)
        assert sorted(pops[unit]["0"]["1"][g][0] for g in pops[unit]["0"]["1"]) == sorted(p)


def _no_overlap(parts, where):
    seen = {}
    for split, keys in parts.items():
        for k in keys:
            k = tuple(k) if isinstance(k, list) else k
            assert seen.setdefault(k, split) == split, f"{where}: {k} in {seen[k]} and {split}"


def test_no_name_in_two_splits_joint():
    doc = load(S / "joint_arms.json")
    for sid, sp in doc["splits"].items():
        _no_overlap(sp, sid)
    j4 = load(REPO / "splits" / "joint4.json")
    for d in ("nat4", "espejo"):                       # the paper's one NAT4 / Espejo split
        assert {k: sorted(v) for k, v in doc["splits"][f"{d}/0"].items()} == \
            {k: sorted(j4[d][k]) for k in ("train", "val", "test")}
    shared = set(doc["splits"]["nat4/0"]["train"]) & set(doc["splits"]["espejo/0"]["val"])
    assert not shared, "a NAT4 excerpt and its Espejo parent in different splits"


def test_ns1_folds_disjoint_tests():
    doc, b = load(S / "joint_arms.json"), load(REPO / "splits" / "ns1.json")
    tests = [{t[0] for t in b["test"]}] + [set(doc["splits"][f"ns1/{k}"]["test"]) for k in (0, 1)]
    assert all(len(t) == 3 for t in tests)
    assert len(set().union(*tests)) == 9


def test_no_name_in_two_splits_finch():
    doc = load(S / "finch.json")
    for kind in ("folds", "seeds"):
        for k in ("0", "1", "2"):
            union = {x: sum((doc[kind][u][k][x] for u in ("aa2", "aa4x", "le32")), []) for x in ("train", "val", "test")}
            _no_overlap(union, f"finch {kind} {k}")      # (AA4 copies follow AA2: asserted by the harness export)


def test_le_folds_and_ns1_seed5():
    lef = load(S / "lef.json")
    tests = [{t[0] for t in lef["seeds"][k]["test"]} for k in ("0", "1", "2")]
    assert not (tests[0] & tests[1]) and not (tests[0] & tests[2]) and not (tests[1] & tests[2])
    le = load(REPO / "splits" / "le.json")
    assert sorted(t[0] for t in lef["seeds"]["0"]["test"]) == sorted(t[0] for t in le["test"])
    assert "5" in load(REPO / "splits" / "ns1.json")["seeds"]


def test_finch_constants():
    c = load(INP / "finch_format.json")
    assert c["aa2_format"]["n_mels"] == 32 and c["aa2_format"]["hop"] == 160
    assert c["le_relative_db"] == pytest.approx(-3.2407, abs=1e-3)
    assert c["ns1f"]["gain"] == pytest.approx(0.02202, abs=1e-5)
