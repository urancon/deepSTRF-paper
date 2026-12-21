from pathlib import Path

from readout import plot


def test_figures_from_shipped_results(tmp_path):
    plot.main(["--results", str(Path(plot.__file__).with_name("results")), "--out", str(tmp_path)])
    for f in ("readout_figure.pdf", "readout_supplement.png", "text_numbers.md"):
        assert (tmp_path / f).stat().st_size > 1000
    assert "| depth | unseen animal | 0.105" in (tmp_path / "text_numbers.md").read_text()
