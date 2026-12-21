from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "rsa" / "results"


@pytest.mark.skipif(not (RESULTS / "panel_a.json").exists(), reason="rsa/results not generated")
def test_figure_from_shipped_results(tmp_path):
    from rsa import plot
    plot.main(["--results", str(RESULTS), "--out", str(tmp_path)])
    for ext in ("pdf", "svg", "png"):
        assert (tmp_path / f"rsa_figure.{ext}").stat().st_size > 10_000
    table = (tmp_path / "breaks.md").read_text()
    for pop in ("CN (G)", "IC (G)", "IC (B)", "TH (B)", "MLd", "OV", "Field L", "CM"):
        assert f"| {pop} |" in table
