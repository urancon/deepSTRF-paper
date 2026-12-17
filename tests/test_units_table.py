"""Supplementary dataset table: sizes recomputed from the loaders equal the trained benchmark's."""
import json
from pathlib import Path

import pytest

from benchmark import units_table

REF = json.load(open(Path(__file__).parent / "ref_dataset_stats.json"))


@pytest.mark.data
@pytest.mark.parametrize("unit", ["ns1", "ac1_wehr", "le"])
def test_stats_match_training(unit):
    s, r = units_table.stats(unit), REF[unit]
    assert s["N"] == r["N"] and s["n_stimuli"] == r["n_stimuli"]
    assert s["sound_s"] == pytest.approx(r["sound_s"], rel=1e-6)
    assert s["median_repeats"] == r["median_repeats"]
    assert s["neuron_hours"] == pytest.approx(r["neuron_hours"], rel=1e-6)


def test_latex_row():
    row = units_table.latex_row("ns1", dict(N=119, n_stimuli=20, sound_s=100.0,
                                            median_repeats=20.0, neuron_hours=3.3, dt_ms=5.0,
                                            frame_dt_ms=None, n_split=(14, 3, 3)))
    assert row.startswith("NS1") and "\\num{119}" in row and "14/3/3" in row and row.endswith("\\\\")
