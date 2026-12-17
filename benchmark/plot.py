"""The benchmark figure: one radar disk per model, one spoke per dataset.

  python -m benchmark.plot [--table results/neurons.csv.gz] [--out figures]

Value on a spoke = mean over seeds of the median over neurons of the test cohort (neurons with a
finite raw cc). Gated units (AA4, Gosselin, Bagur): neurons with SNR > 0.01 only. AA1 = the 100
AA1 cells inside AA2 (the AA2 model scored on them); NAT4 = A1 and PEG pooled.
Solid: cc_norm; dashed: raw cc; red: best model on each spoke; star: best model's vertex.
Dagger: ICNet with a linear output (signed units); double dagger: WingertCNN with a per-neuron
BatchNorm before its output nonlinearity (Gosselin ephys).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from benchmark.runs import SPEC
from common.plotting import SPECIES_COLORS, plt, save

HERE = Path(__file__).parent
TABLE = HERE / "results" / "neurons.csv.gz"
GATED = {"aa4", "gosselin_ephys", "gosselin_ac", "bagur_ephys", "bagur_2p"}
GATE = 0.01
MODELS = [("linear", "L"), ("linearnonlinear", "LN"), ("nrf", "NRF"),
          ("wingertcnn", "WingertCNN"), ("transformer_windowed", "Transformer"),
          ("statenet", "StateNet"), ("icnet", "ICNet")]
# spoke label, unit, species (AA1 is drawn next to AA2)
SPOKES = [("AA1", "aa2", "zebra finch"), ("AA2", "aa2", "zebra finch"),
          ("AA4", "aa4", "zebra finch"), ("Le 2025", "le", "zebra finch"),
          ("NS1", "ns1", "ferret"), ("NAT4", "nat4", "ferret"),
          ("Espejo 2019", "espejo", "ferret"), ("Wingert 2026", "wingert", "ferret"),
          ("Downer 2025", "downer", "squirrel monkey"), ("AC1 Wehr", "ac1_wehr", "rat"),
          ("AC1 Asari A1", "ac1_asari", "rat"), ("AC1 Asari MGB", "ac1_mgb", "rat"),
          ("Gosselin ephys", "gosselin_ephys", "mouse"), ("Gosselin 2p", "gosselin_ac", "mouse"),
          ("Bagur ephys", "bagur_ephys", "mouse"), ("Bagur 2p", "bagur_2p", "mouse")]


def spoke_values(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (spoke, model): cc_norm, raw_cc, linear_output, head_bn."""
    df = df[np.isfinite(df.raw_cc)]
    gated = df.unit.isin(GATED)
    df = df[~gated | (df.snr > GATE)]
    rows = []
    for spoke, unit, _ in SPOKES:
        d = df[df.unit == unit]
        if spoke == "AA1":
            d = d[d.in_aa1.astype(bool)]
        for model, _ in MODELS:
            mm = model
            if model == "icnet" and not (d.model == "icnet").any() and (d.model == "icnet_lin").any():
                mm = "icnet_lin"
            dm = d[d.model == mm]
            val = {}
            for k in ("cc_norm", "raw_cc"):
                meds = [np.median(v[np.isfinite(v)]) for _, v in dm.groupby("seed")[k]
                        if np.isfinite(v).any()]
                val[k] = float(np.mean(meds)) if meds else np.nan
            rows.append(dict(spoke=spoke, model=model, **val, linear_output=mm == "icnet_lin",
                             head_bn=bool(SPEC["options"].get(f"{unit}__{mm}", {}).get("head_bn"))))
    return pd.DataFrame(rows)


def _frame(ax, ang, spoke_colors=None):
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    th = np.linspace(0, 2 * np.pi, 361)
    for r in (0.25, 0.5, 0.75, 1.0):
        ax.plot(th, np.full_like(th, r), color="#c8c8c8", lw=0.7, zorder=1)
    for i, a in enumerate(ang):
        c, al = ("#e4e4e4", 1) if spoke_colors is None else (spoke_colors[i], 0.7)
        ax.plot([a, a], [0, 1], color=c, lw=0.5, alpha=al, zorder=1)


def _ring(ang, v):
    ok = ~np.isnan(v)
    return np.append(ang[ok], ang[ok][0]), np.append(v[ok], v[ok][0])


def _key_disk(ax, ang):
    _frame(ax, ang)
    for a, (lab, _, sp) in zip(ang, SPOKES):
        disp = (90 - np.degrees(a)) % 360
        left = 90 < disp < 270
        ax.text(a, 0.97, lab, rotation=disp + 180 if left else disp, rotation_mode="anchor",
                ha="left" if left else "right", va="center", fontsize=6.8,
                color=SPECIES_COLORS[sp], fontweight="semibold", zorder=5)
    n = len(SPOKES)
    g = min(range(n), key=lambda i: max(len(SPOKES[i][0]), len(SPOKES[(i + 1) % n][0])))
    for r in (0.0, 0.25, 0.5, 0.75, 1.0):
        ax.text(ang[g] + np.pi / n, r if r else 0.04, f"{r:g}", fontsize=6.5, color="#555555",
                ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.set_title("datasets", fontsize=12, fontweight="bold", pad=10, color="#555555")


def _model_disk(ax, k, ang, CN, RAW, LIN, HBN):
    _frame(ax, ang, [SPECIES_COLORS[sp] for _, _, sp in SPOKES])
    best, best_raw = np.nanmax(CN, axis=1), np.nanmax(RAW, axis=1)
    for v, ls, lw in [(best, "-", 1.4), (best_raw, (0, (3, 2)), 1.0)]:
        ax.plot(*_ring(ang, v), color="#d62728", lw=lw, ls=ls, zorder=3)
    a, r = _ring(ang, CN[:, k])
    ax.fill(a, r, color="#9a9a9a", alpha=0.4, zorder=2)
    ax.plot(a, r, color="black", lw=1.4, zorder=4)
    ax.plot(*_ring(ang, RAW[:, k]), color="black", lw=1.0, ls=(0, (3, 2)), zorder=4)
    for i in range(len(ang)):
        mark = "†" if LIN[i, k] else "‡" if HBN[i, k] else None
        if np.isnan(CN[i, k]):
            ax.text(ang[i], 0.9, "n/a", fontsize=5.5, color="#999999", ha="center",
                    va="center", fontstyle="italic", zorder=6)
        elif mark:
            ax.text(ang[i], min(CN[i, k] + 0.1, 1.02), mark, fontsize=9, ha="center",
                    va="center", zorder=6)
    wins = np.where(CN[:, k] == best)[0]
    ax.plot(ang[wins], CN[wins, k], ls="", marker="*", ms=11, color="#f2b705", mec="black",
            mew=0.6, zorder=7)
    ax.set_ylim(0, 1)
    ax.set_title(MODELS[k][1], fontsize=12, fontweight="bold", pad=10)


def figure(values: pd.DataFrame):
    piv = lambda k: values.pivot(index="spoke", columns="model", values=k).loc[
        [s for s, _, _ in SPOKES], [m for m, _ in MODELS]].to_numpy()
    CN, RAW = piv("cc_norm").astype(float), piv("raw_cc").astype(float)
    LIN, HBN = piv("linear_output").astype(bool), piv("head_bn").astype(bool)
    ang = np.linspace(0, 2 * np.pi, len(SPOKES), endpoint=False)
    fig, grid = plt.subplots(2, 4, figsize=(15, 8.4), subplot_kw=dict(polar=True))
    _key_disk(grid.flat[0], ang)
    for k, ax in enumerate(grid.flat[1:]):
        _model_disk(ax, k, ang, CN, RAW, LIN, HBN)
    h = [Line2D([0], [0], color="black", lw=1.4, label="median cc_norm"),
         Line2D([0], [0], color="black", lw=1.0, ls=(0, (3, 2)), label="median raw cc"),
         Line2D([0], [0], color="#d62728", lw=1.4, label="best median cc_norm"),
         Line2D([0], [0], color="#d62728", lw=1.0, ls=(0, (3, 2)), label="best median raw cc"),
         Line2D([0], [0], ls="", marker="*", ms=11, color="#f2b705", mec="black", mew=0.6,
                label="best model on the dataset")] + \
        [Line2D([0], [0], marker="s", ls="", color=c, label=s) for s, c in SPECIES_COLORS.items()]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.15, hspace=0.18)
    fig.text(0.99, -0.03, f"gated units: SNR > {GATE:g}; † ICNet with a linear output; "
             "‡ per-neuron BatchNorm before the output nonlinearity", ha="right",
             va="bottom", fontsize=6.5)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--out", default=str(HERE / "figures"))
    a = ap.parse_args(argv)
    v = spoke_values(pd.read_csv(a.table))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    v.to_csv(Path(a.out) / "spoke_values.csv", index=False, float_format="%.4f")
    fig = figure(v)
    save(fig, a.out, "benchmark_spiders")
    plt.close(fig)
    return v


if __name__ == "__main__":
    main()
