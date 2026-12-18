"""The benchmark run list: 525 runs, L before LN, the per-unit exceptions."""
import json
import subprocess
import sys

from benchmark import runs


def test_run_list():
    ids = runs.run_ids()
    assert len(ids) == len(set(ids)) == 525
    cells = {i.rsplit("__", 1)[0] for i in ids}
    assert len(cells) == 105
    lin = sorted(c for c in cells if c.endswith("__icnet_lin"))
    assert lin == ["ac1_asari__icnet_lin", "ac1_wehr__icnet_lin", "bagur_2p__icnet_lin",
                   "gosselin_ac__icnet_lin"]
    for i in ids:
        if "__linearnonlinear__" in i:
            assert ids.index(i.replace("__linearnonlinear__", "__linear__")) < ids.index(i)


def test_parse_and_options():
    r = runs.parse("gosselin_ephys__wingertcnn__seed3")
    assert (r.unit, r.model, r.seed, r.head_bn) == ("gosselin_ephys", "wingertcnn", 3, True)
    assert not runs.parse("ns1__wingertcnn__seed0").head_bn
    assert runs.parse("ns1__linearnonlinear__seed2").after == "ns1__linear__seed2"


def test_list_cli_filters():
    out = subprocess.run([sys.executable, "-m", "benchmark.train", "--list", "--unit", "ns1",
                          "--model", "statenet"], capture_output=True, text=True, check=True)
    assert out.stdout.split() == [f"ns1__statenet__seed{k}" for k in range(5)]


import pytest  # noqa: E402


@pytest.mark.data
def test_smoke_train_then_evaluate(tmp_path):
    from benchmark import evaluate, train
    train.main(["ns1__statenet__seed0", "--smoke", "--out", str(tmp_path), "--device", "cpu"])
    df = evaluate.evaluate_run(tmp_path / "ns1__statenet__seed0", "cpu")
    assert (tmp_path / "ns1__statenet__seed0" / "neurons.csv").exists()
    assert 0 < len(df) <= 32 and set(df.columns) >= {"unit", "model", "seed", "cell_id",
                                                     "raw_cc", "cc_norm"}


def test_runs_go_model_by_model_within_a_unit():
    """One dataset build serves every seed of a model (data.build caches the last unit)."""
    ids = runs.run_ids(unit="ns1")
    assert ids[:6] == [f"ns1__linear__seed{k}" for k in range(5)] + ["ns1__linearnonlinear__seed0"]
    pos = {i: k for k, i in enumerate(runs.run_ids())}
    assert all(pos[r.after] < pos[r.id] for r in runs.runs() if r.after)


@pytest.mark.data
def test_max_epochs_caps_a_full_fit(tmp_path):
    from benchmark import train
    train.main(["ns1__linear__seed0", "--max-epochs", "3", "--out", str(tmp_path), "--device", "cpu"])
    cfg = json.load(open(tmp_path / "ns1__linear__seed0" / "config.json"))
    assert cfg["epochs"] == 3 and cfg["max_epochs"] == 3 and not cfg["smoke"]
