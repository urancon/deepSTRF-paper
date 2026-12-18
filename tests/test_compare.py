"""benchmark.compare: a run's curve and final score against the paper's seeds."""
import json

import pandas as pd

from benchmark import compare


def _run(tmp_path, vals):
    d = tmp_path / "ns1__nrf__seed1"
    d.mkdir()
    json.dump([{"epoch": i, "val_cc": v} for i, v in enumerate(vals)], open(d / "history.json", "w"))
    return d


def test_curve_next_to_paper_seeds(tmp_path):
    ref = pd.DataFrame([dict(unit="ns1", model="nrf", seed=s, epoch=e, val_cc=0.1 * e + 0.01 * s)
                        for s in range(5) for e in range(5)])
    rows = compare.curve(_run(tmp_path, [0.0, 0.12, 0.5, 0.31]), ref, epochs=(1, 2, 3, 4))
    assert [r["epoch"] for r in rows] == [1, 2, 3]          # the run stopped at epoch 3
    assert rows[0] == dict(epoch=1, run=0.12, paper_min=0.1, paper_median=0.12, paper_max=0.14)
    assert rows[1]["run"] == 0.5


def test_final_score_against_paper_seeds(tmp_path):
    d = _run(tmp_path, [0.0])
    pd.DataFrame(dict(unit="ns1", model="nrf", seed=1, raw_cc=[0.5, 0.6, 0.7],
                      cc_norm=[0.6, 0.7, 0.8], snr=float("nan"), in_aa1=False)).to_csv(
        d / "neurons.csv", index=False)
    ref = pd.DataFrame(dict(unit="ns1", model="nrf", seed=[0, 0, 1, 1, 2, 2], raw_cc=0.5,
                            cc_norm=[0.6, 0.6, 0.7, 0.7, 0.8, 0.8], snr=float("nan")))
    r = compare.final(d, ref)
    assert (r["run"], r["paper_mean"], r["paper_sd"], r["z"]) == (0.7, 0.7, 0.1, 0.0)
