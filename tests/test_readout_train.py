import json

import pytest


def test_run_ids(capsys):
    from readout import train
    train.main(["--list"])
    assert capsys.readouterr().out.split() == ["joint4__icnet__seed0"]
    with pytest.raises(SystemExit, match="unknown run"):
        train.main(["joint9__icnet__seed0"])


def test_smoke_runs_go_to_their_own_folder(tmp_path, monkeypatch):
    from readout import train
    seen = []
    monkeypatch.setattr(train, "fit_joint", lambda *a, **kw: seen.append(str(a[3])) or
                        dict(epochs=2, best_epoch=0, minutes=0))
    monkeypatch.chdir(tmp_path)
    train.main(["joint4__icnet__seed0", "--smoke"])
    train.main(["joint4__icnet__seed0"])
    assert seen == ["runs/smoke/joint4__icnet__seed0", "runs/benchmark/joint4__icnet__seed0"]


def test_refuses_finished_run_of_other_kind(tmp_path, monkeypatch):
    from readout import train
    monkeypatch.setattr(train, "fit_joint", lambda *a, **kw: pytest.fail("must not train"))
    d = tmp_path / "joint4__icnet__seed0"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(dict(smoke=True, max_epochs=None)))
    with pytest.raises(SystemExit, match="joint4__icnet__seed0"):
        train.main(["joint4__icnet__seed0", "--out", str(tmp_path)])


@pytest.mark.data
@pytest.mark.slow
def test_joint_smoke_fit(tmp_path):
    from common.train import fit_joint
    cfg = fit_joint("joint4", "icnet", 0, tmp_path, smoke=True, device="cpu")
    for f in ("best.pt", "history.json", "config.json"):
        assert (tmp_path / f).exists()
    assert cfg["N"] == 4649 and cfg["epochs"] == 2 and cfg["smoke"]
    h = json.load(open(tmp_path / "history.json"))
    assert all(isinstance(e["val_cc"], float) for e in h)
