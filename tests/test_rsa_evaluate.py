import json

import numpy as np
import pandas as pd
import pytest

from rsa import evaluate, probes


def _fake_cache(d, names, area, snr=None, T=153):
    d.mkdir(parents=True)
    X = np.random.default_rng(len(names)).standard_normal((len(names), len(area), T)).astype(np.float32)
    np.save(d / "X.npy", X)
    (d / "meta.json").write_text(json.dumps(dict(
        names=names, area=area, cell_id=[str(i) for i in range(len(area))],
        snr=snr or [1.0] * len(area), t=list(np.arange(T) * 0.005), runs="runs/x", seeds=[0])))


def test_tables_from_fake_predictions(tmp_path):
    preds = tmp_path / "preds"
    fam = [f"{f}_{i:02d}_x" for f in probes.family_specs() for i in range(4)]
    _fake_cache(preds / "aa2__families", fam, ["mld"] * 6 + ["OV"] * 6 + ["CM"] * 3)
    clips = [c["clip"] for c in probes.natural_clips()[:3]]
    nat = [f"{c}__{v}" for c in clips for v in probes.NATURAL_VERSIONS]
    _fake_cache(preds / "aa2__natural", nat, ["mld"] * 6 + ["OV"] * 6 + ["CM"] * 3)
    out = tmp_path / "results"
    evaluate.tables(preds, tmp_path / "probes", out, references=())
    g = pd.read_csv(out / "family_gaps.csv")
    assert list(g.columns) == ["population", "family", "measure", "value"]
    assert set(g.population) == {"MLd", "OV", "CM"} and set(g.family) == set(probes.family_specs())
    assert len(g) == 3 * 4 * 3
    c = pd.read_csv(out / "natural_curves.csv")
    assert list(c.columns) == ["population", "version", "measure", "value"]
    assert set(c.measure) == {"Id", "Sq", "Al"} and len(c) == 3 * 28 * 3
    b = pd.read_csv(out / "breaks.csv")
    assert set(b.path) == {"shf", "tmp_up", "tmp_down"} and set(b.measure) == {"Id", "Al"}
    p = pd.read_csv(out / "populations.csv")
    assert dict(zip(p.population, p.n)) == {"MLd": 6, "OV": 6, "CM": 3}


def test_predict_refuses_smoke_runs(tmp_path):
    run = tmp_path / "aa2__statenet__seed0"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(dict(smoke=True)))
    with pytest.raises(SystemExit, match="aa2__statenet__seed0"):
        evaluate.main(["predict", "--runs", str(tmp_path), "--units", "aa2", "--seeds", "0",
                       "--probes", str(tmp_path / "probes"), "--preds", str(tmp_path / "preds")])
