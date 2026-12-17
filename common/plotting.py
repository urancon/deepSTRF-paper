"""Shared figure style."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPECIES_COLORS = {"zebra finch": "#2ca02c", "ferret": "#1f77b4", "rat": "#9467bd",
                  "squirrel monkey": "#d4a017", "mouse": "#8c564b"}

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "svg.fonttype": "none", "font.size": 9})


def save(fig, out_dir, name, dpi=220):
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
