"""The figure's numbers: same 16 x 7 values as the paper-figure script, from the shipped table."""
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import plot

HERE = Path(__file__).parent


def test_spoke_values_match_reference():
    got = plot.spoke_values(pd.read_csv(plot.TABLE))
    ref = pd.read_csv(HERE / "ref_spokes.csv")
    j = ref.merge(got, on=["spoke", "model"], suffixes=("_ref", ""))
    assert len(j) == len(ref) == 16 * 7
    for k in ("cc_norm", "raw_cc"):
        assert np.allclose(j[k], j[f"{k}_ref"], atol=1e-6, equal_nan=True), k


def test_gate_and_cohort():
    df = pd.DataFrame(dict(unit="aa4", model="statenet", seed=0, in_aa1=False, area="x",
                           snr=[0.5, 0.005, np.nan, 0.5], raw_cc=[0.1, 0.9, 0.9, np.nan],
                           cc_norm=[0.2, 0.9, 0.9, 0.9]))
    v = plot.spoke_values(df)
    row = v[(v.spoke == "AA4") & (v.model == "statenet")]
    assert row.cc_norm.item() == 0.2           # gated: only snr > 0.01 inside the cohort


def test_figure_renders(tmp_path):
    out = plot.main(["--out", str(tmp_path)])
    for ext in ("pdf", "svg", "png"):
        assert (tmp_path / f"benchmark_spiders.{ext}").exists()
    assert (tmp_path / "spoke_values.csv").exists()
