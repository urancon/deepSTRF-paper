"""The scaling figure's run list and training CLI."""
from collections import Counter

import pytest

from scaling import runs


def test_run_count():
    c = Counter(r.panel for r in runs.runs())
    assert c["A"] == 75                    # S/M/L/XL minus the benchmark size; NS1 6 seeds
    assert c["B"] == 109 + 97              # NAT4 ICNet stimuli 21 + neurons 88; Le StateNet 12 + 85
    assert c["D"] == 45 + 21               # ferret: 11 combinations + 4 alone, x3; finch 7 units x 3 folds
    assert c["E"] == 18 + 6 + 12 + 9       # ferret ft; NS1 scratch XL and L; finch ft; finch sources / scratch / joint
    assert len(runs.run_ids()) == len(set(runs.run_ids()))


def test_every_run_id_resolves():
    for r in runs.runs():
        assert runs.parse(r.id) == r, r.id
        kw = r.fit_kwargs()
        assert set(kw) <= {"tier", "train_subset", "population", "split", "finetune"}


def test_examples():
    r = runs.parse("pop__nat4__icnet__N16g2__seed1")
    assert r.kind == "single" and r.unit == "nat4" and len(r.fit_kwargs()["population"]) == 16
    assert r.fit_kwargs()["tier"] == "L"
    r = runs.parse("stim__le__statenet__n9__seed2")
    assert r.fit_kwargs()["split"] == "lef" and len(r.fit_kwargs()["train_subset"]) == 9
    r = runs.parse("joint__nat4_ns1__icnet__seed1")
    assert r.kind == "joint" and r.arm == "nat4_ns1"
    r = runs.parse("ft__ns1f__icnet__ft_frozen__seed2")
    assert r.after == "benchmark:wingert__icnet__seed2" and r.fit_kwargs()["finetune"]["arm"] == "ft_frozen"
    r = runs.parse("ft__le32__statenet__ft_full__seed0")
    assert r.unit == "finch_le32" and r.after == "finch__aa4x__statenet__seed0"
    assert r.fit_kwargs()["split"] == "seeds"
    r = runs.parse("finch__aa2aa4le__statenet__fold1")
    assert r.seed == 1 and r.fit_kwargs()["split"] == "folds"
    with pytest.raises(ValueError):
        runs.parse("size__nat4__icnet__tL__seed0")          # the benchmark size is the benchmark run


def test_list_and_refusals(tmp_path, capsys):
    from scaling import train
    train.main(["--list", "--panel", "E"])
    out = capsys.readouterr().out.split()
    assert "ft__nat4__icnet__ft_full__seed0" in out and all(x.startswith(("ft__", "ns1f__", "finch__")) for x in out)
    with pytest.raises(SystemExit, match="source"):         # fine-tuning before its source exists
        train.main(["ft__nat4__icnet__ft_full__seed0", "--out", str(tmp_path), "--sources", str(tmp_path)])
    with pytest.raises(SystemExit, match="unknown run"):
        train.main(["nope__x", "--out", str(tmp_path)])


# ------------------------------------------------------------------ panel tables (scaling.evaluate)
import numpy as np
import pandas as pd

from scaling import evaluate


def _rows(run, dataset, vals, cells=None):
    cells = cells or [f"c{i}" for i in range(len(vals))]
    return [dict(run=run, dataset=dataset, cell_id=c, raw_cc=v, cc_norm=v) for c, v in zip(cells, vals)]


def test_panel_b_median_over_reference_cells_only():
    ref = ["c0", "c1", "c2"]
    nr = pd.DataFrame(_rows("pop__nat4__icnet__N64g0__seed0", "nat4", [0.1, 0.2, 0.3, 0.9, 0.9]))
    assert evaluate.reference_median(nr, ref) == pytest.approx(0.2)
    # N = 16 / N = 1: the reference cells are pooled over the groups before the median
    nr = pd.DataFrame(_rows("a", "nat4", [0.1], ["c0"]) + _rows("b", "nat4", [0.5, 0.9], ["c1", "zz"]) +
                      _rows("c", "nat4", [0.3], ["c2"]))
    assert evaluate.reference_median(nr, ref) == pytest.approx(0.3)


def test_failed_fit_rule():
    best = {"s0": 0.60, "s1": 0.62, "s2": 0.10}
    native = [0.60, 0.64, 0.62]                              # median 0.62 -> threshold 0.31
    assert evaluate.failed(best, native) == {"s0": False, "s1": False, "s2": True}


def test_paired_delta():
    alone = [0.60, 0.62, None]
    m, sd, n = evaluate.paired_delta([0.65, 0.64, 0.70], alone)
    assert n == 3 and m == pytest.approx(np.mean([0.05, 0.02, 0.70 - 0.61]))     # missing alone seed -> its mean
    assert sd == pytest.approx(np.std([0.05, 0.02, 0.09]))


def test_failed_rule_refuses_missing_references():
    with pytest.raises(ValueError, match="reference"):
        evaluate.failed({"a": 0.5}, [])
    with pytest.raises(ValueError, match="reference"):
        evaluate.failed({"a": 0.5}, [0.6, None])


def test_best_val_from_history(tmp_path):
    import json
    from scaling import tables
    (tmp_path / "history.json").write_text(json.dumps([{"val_cc": [0.1, 0.3]}, {"val_cc": [0.5, float("nan")]},
                                                       {"val_cc": [0.2, 0.2]}]))
    assert tables.best_val(tmp_path, {}) == pytest.approx(0.5)
    assert tables.best_val(tmp_path, {"best_val_cc": 0.7}) == 0.7


def test_aa2_finetuning_target_in_the_finch_format():
    r = runs.parse("ft__aa2__statenet__ft_full__seed1")
    assert r.unit == "finch_aa2" and r.fit_kwargs()["split"] == "seeds"
