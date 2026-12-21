from pathlib import Path

from scaling import plot


def test_figure_from_shipped_results(tmp_path):
    plot.main(["--results", str(Path(plot.__file__).with_name("results")), "--out", str(tmp_path)])
    assert (tmp_path / "scaling_figure.pdf").stat().st_size > 1000
    md = (tmp_path / "text_numbers.md").read_text()
    assert "| A NS1 failed fits (of 6) at M / L / XL | 1 / 1 / 1 |" in md
    assert "| D Wingert change range | -0.008 to +0.002 |" in md
