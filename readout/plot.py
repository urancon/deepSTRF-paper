"""Draw the readout figure and its supplement from readout/results/.

  python -m readout.plot [--results readout/results] [--out readout/figures]

Figure: (A) UMAP map of the 4,649 readout vectors, marker = dataset, with the ridge STRFs of 17 neurons (the paper's
icon neurons; 0-150 ms) placed around the map in angular order; (B) the map coloured by best frequency, latency,
firing rate and excitation / suppression balance; (C) by labels never used in training (spike width, depth, area,
unit isolation); (D) decoding of the labels from the readout vectors (filled) and from rate + SNR (open), within
Wingert under three cross-validation schemes and transferred to NAT4 / NS1; bars: 95 % bootstrap intervals over
recording sites. Supplement: SNR, readout bias, prediction quality, response timescale, onset and offset responses.
Grey: no value. Also writes text_numbers.md (the numbers quoted in the text).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

DS = ("wingert", "nat4", "espejo", "ns1")
LAB = {"wingert": "Wingert", "nat4": "NAT4", "espejo": "Espejo", "ns1": "NS1"}
COL = {"wingert": "#b8b7b2", "nat4": "#2a78d6", "espejo": "#eb6834", "ns1": "#1baf7a"}
MK = {"wingert": "o", "nat4": "^", "espejo": "s", "ns1": "D"}
GREY, INK = "#dcdbd6", "#222222"
SEQ = LinearSegmentedColormap.from_list("seq", ["#d6e6f8", "#7fb0ea", "#2a78d6", "#123f7a", "#0a2140"])
RC = {"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
      "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
      "pdf.fonttype": 42, "svg.fonttype": "none"}


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def colour_map(ax, t, v, cmap, norm, title, unit, mask=None, ticks=None, ticklabels=None):
    """Map coloured by v (grey: no value or outside `mask`); n under the map."""
    v = np.asarray(v, dtype=np.float64)
    m = np.isfinite(v) & (np.ones(len(v), bool) if mask is None else np.asarray(mask))
    ax.scatter(t.map_x[~m], t.map_y[~m], s=1.2, c=GREY, linewidths=0, rasterized=True)
    o = np.where(m)[0]
    o = o[np.random.default_rng(0).permutation(len(o))]
    sc = ax.scatter(t.map_x.to_numpy()[o], t.map_y.to_numpy()[o], s=1.6, c=v[o], cmap=cmap, norm=norm,
                    linewidths=0, rasterized=True)
    bare(ax)
    ax.set_title(title, loc="left", fontsize=7)
    ax.text(0, -0.02, f"n {m.sum()} of {len(v)} (grey: no value)", transform=ax.transAxes, fontsize=5, color="#777777",
            va="top")
    cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.01, ticks=ticks)
    if ticklabels:
        cb.ax.set_yticklabels(ticklabels)
    cb.ax.tick_params(labelsize=5)
    cb.set_label(unit, fontsize=5.5)
    cb.outline.set_visible(False)
    return sc


def categorical_map(ax, t, labels: dict, title, inside=False):
    """labels: {name: (mask, colour)}; everything else grey."""
    any_ = np.zeros(len(t), bool)
    for m, _ in labels.values():
        any_ |= np.asarray(m)
    ax.scatter(t.map_x[~any_], t.map_y[~any_], s=1.2, c=GREY, linewidths=0, rasterized=True)
    for name, (m, c) in labels.items():
        ax.scatter(t.map_x[m], t.map_y[m], s=1.6, c=c, linewidths=0, rasterized=True, label=f"{name} ({int(m.sum())})")
    bare(ax)
    ax.set_title(title, loc="left", fontsize=7)
    ax.legend(frameon=False, loc="lower right" if inside else "upper left", bbox_to_anchor=(1.05, 0.0) if inside else (0.92, 1.0),
              markerscale=3, handletextpad=0.1, fontsize=5.5)


# ------------------------------------------------------------------------------ panel A
def icon_label(r):
    sup = "suppr. " if r.bal < 0 else ""
    return f"{LAB[r.dataset]} · {sup}{r.bf / 1e3:.1f} kHz · {r.lat:.0f} ms"


def panel_a(fig, ax, t, icons):
    o = np.random.default_rng(0).permutation(len(t))
    for d in DS:
        m = (t.dataset.to_numpy() == d)[o]
        ax.scatter(t.map_x.to_numpy()[o][m], t.map_y.to_numpy()[o][m], s=2 if d == "wingert" else 3.5, c=COL[d],
                   marker=MK[d], linewidths=0, rasterized=True, zorder=1 if d == "wingert" else 2)
    bare(ax)
    fig.legend(handles=[Line2D([], [], ls="", marker=MK[d], mfc=COL[d], mec="none", ms=4,
                               label=f"{LAB[d]} ({int((t.dataset == d).sum())})") for d in DS],
               frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.99))
    cell = t.set_index("cell_id")
    ids = list(icons["strf"])
    xy = np.array([[cell.loc[c, "map_x"], cell.loc[c, "map_y"]] for c in ids])
    centre = np.c_[t.map_x, t.map_y].mean(0)
    ang = np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0])
    order = np.argsort(ang)
    # slots on an ellipse around the axes (figure fraction), matched in angular order: leaders do not cross
    box = ax.get_position()
    cx, cy, rx, ry = box.x0 + box.width / 2, box.y0 + box.height / 2, box.width * 0.78, box.height * 0.62
    phi0 = ang[order[0]]
    slots = phi0 + np.arange(len(ids)) * 2 * np.pi / len(ids)
    w, h = 0.072, 0.048
    lag = np.asarray(icons["lags_ms"])
    keep = lag <= 150
    for s, i in zip(slots, order):
        c = ids[i]
        S = np.asarray(icons["strf"][c])[:, keep]
        x0, y0 = cx + rx * np.cos(s) - w / 2, cy + ry * np.sin(s) - h / 2
        ia = fig.add_axes([x0, y0, w, h])
        ia.set_zorder(3)
        vmax = np.abs(S).max() or 1
        ia.imshow(S, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ia.set_xticks([])
        ia.set_yticks([])
        r = cell.loc[c]
        col = COL[r.dataset] if r.dataset != "wingert" else "#888888"
        for sp in ia.spines.values():
            sp.set_color(col)
            sp.set_linewidth(1.0)
        ia.set_title(icon_label(r), fontsize=4.5, pad=1.5)
        ia.text(0.02, 0.97, f"R² {r.strf_test_r2:.2f} · cc {r.raw_cc:.2f}", transform=ia.transAxes, fontsize=4,
                va="top", ha="left")
        # leader to the icon edge facing the map centre
        dx, dy = cx - (x0 + w / 2), cy - (y0 + h / 2)
        k = 0.5 / max(abs(dx) / w, abs(dy) / h)
        con = ConnectionPatch(xyA=(xy[i, 0], xy[i, 1]), coordsA=ax.transData,
                              xyB=(x0 + w / 2 + k * dx, y0 + h / 2 + k * dy), coordsB=fig.transFigure,
                              color="#555555", lw=0.4)
        con.set_zorder(2)
        fig.add_artist(con)
        ax.scatter([xy[i, 0]], [xy[i, 1]], s=14, facecolors="none", edgecolors="k", linewidths=0.6, zorder=3)


# ------------------------------------------------------------------------------ panel D
def panel_d(axes, dec):
    xs = {"random neurons": 0, "unseen sites": 1, "unseen animal": 2}
    style = {"area": "#e06c9f", "single unit": "#6a3dd9", "spike width": "#1baf7a", "depth": "k"}
    for ax, labs, ylab in ((axes[0], ["depth"], "Spearman ρ"), (axes[1], ["area", "single unit", "spike width"], "AUC")):
        for lab in labs:
            r = dec["within"][lab]
            x = [xs[s] for s in xs]
            y = [r[s]["score"]["readout"] for s in xs]
            lo = [r[s]["score"]["readout"] - r[s]["ci"]["readout"][0] for s in xs]
            hi = [r[s]["ci"]["readout"][1] - r[s]["score"]["readout"] for s in xs]
            ax.errorbar(x, y, yerr=[lo, hi], color=style[lab], marker="s" if lab == "depth" else "o", ms=3.5,
                        lw=1.2, capsize=0, label=lab)
            ax.plot(x, [r[s]["score"]["baseline"] for s in xs], color=style[lab], marker="o", mfc="white", ms=3.5,
                    lw=0.8, ls="--")
        for k, tr in dec["transfer"].items():
            if tr["label"] not in labs:
                continue
            x = 3.6 + (0 if tr["dataset"] == "NAT4" else 0.6)
            v = tr["score"]["readout"]
            ax.errorbar([x], [v], yerr=[[v - tr["ci"]["readout"][0]], [tr["ci"]["readout"][1] - v]],
                        color=style[tr["label"]], marker="s" if tr["label"] == "depth" else "o", ms=3.5, capsize=0)
            ax.plot([x + 0.15], [tr["score"]["baseline"]], color=style[tr["label"]], marker="o", mfc="white", ms=3.5,
                    ls="none")
        ax.axhline(0.0 if ylab.startswith("Spearman") else 0.5, color="k", ls=":", lw=0.6)
        ax.axvline(3.1, color="#cccccc", lw=0.6)
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.4, 4.6)
    axes[0].set_xticks([])
    axes[1].set_xticks([0, 1, 2, 3.6, 4.2])
    axes[1].set_xticklabels(["random\nneurons", "unseen\nsites", "unseen\nanimal", "NAT4", "NS1"])
    axes[1].set_ylim(0.2, 1.0)
    axes[0].legend(handles=[Line2D([], [], color="k", marker="s", ms=3.5, label="readout"),
                            Line2D([], [], color="k", marker="o", mfc="white", ms=3.5, ls="--", label="rate + SNR only")],
                   frameon=False, loc="upper right", fontsize=5.5)
    axes[1].legend(frameon=False, loc="lower left", fontsize=5.5)
    axes[1].text(1, -0.28, "within Wingert", transform=axes[1].get_xaxis_transform(), ha="center", fontsize=6)
    axes[1].text(3.9, -0.28, "transfer", transform=axes[1].get_xaxis_transform(), ha="center", fontsize=6)


# ------------------------------------------------------------------------------ figures
def main_figure(t, icons, dec, out):
    ds = t.dataset.to_numpy()
    fig = plt.figure(figsize=(7.2, 9.6))
    axA = fig.add_axes([0.25, 0.605, 0.44, 0.3])
    panel_a(fig, axA, t, icons)
    fig.text(0.02, 0.975, "A", fontsize=11, fontweight="bold")
    yB, hB = 0.36, 0.13
    fig.text(0.02, yB + hB + 0.02, "B", fontsize=11, fontweight="bold")
    specs = [(t.bf / 1e3, SEQ, LogNorm(0.2, 20), "Best frequency", "kHz", [0.2, 1, 5, 20], ["0.2", "1", "5", "20"]),
             (t.lat, SEQ, Normalize(0, 240), "Latency", "ms", [0, 60, 120, 240], None),
             (t.rate, SEQ, LogNorm(0.3, 30), "Firing rate", "spikes/s", [1, 10, 30], ["1", "10", "30"]),
             (t.bal, "RdBu_r", TwoSlopeNorm(0, -1, 1), "Excitation vs suppression", "index", [-1, 0, 1], None)]
    for k, (v, cm, nm, ti, un, tk, tl) in enumerate(specs):
        colour_map(fig.add_axes([0.02 + 0.245 * k, yB, 0.19, hB]), t, v, cm, nm, ti, un, ticks=tk, ticklabels=tl)
    fig.text(0.02, 0.32, "C", fontsize=11, fontweight="bold")
    w = ds == "wingert"
    a1 = fig.add_axes([0.02, 0.185, 0.21, 0.115])
    colour_map(a1, t, np.clip(t.sw, 0.15, 0.85), SEQ, Normalize(0.15, 0.85), "Spike width", "ms", mask=w,
               ticks=[0.15, 0.35, 0.85], ticklabels=["≤0.15", "0.35", "≥0.85"])
    a2 = fig.add_axes([0.28, 0.185, 0.21, 0.115])
    colour_map(a2, t, np.clip(t.depth, -1000, 1000), "Reds", Normalize(-1000, 1000), "Cortical depth",
               "µm (Wingert: + deeper)", mask=w)
    n1 = ds == "ns1"
    a2.scatter(t.map_x[n1], t.map_y[n1], s=3, c=t.depth_um[n1], cmap="Greens", vmin=0, vmax=1500, linewidths=0)
    a3 = fig.add_axes([0.02, 0.03, 0.21, 0.115])
    area = t.area.to_numpy()
    lab = w | (ds == "nat4")
    categorical_map(a3, t, {"A1": (lab & (area == "A1"), "#2a78d6"), "PEG": (lab & (area == "PEG"), "#eb6834")},
                    "Cortical area", inside=True)
    a4 = fig.add_axes([0.28, 0.03, 0.21, 0.115])
    st = t.single_t.fillna("").to_numpy()
    categorical_map(a4, t, {"single": ((w & (t.single == 1)) | (n1 & (st == "Yes")), "#6a3dd9"),
                            "multi": ((w & (t.single == 0)) | (n1 & (st == "No")), "#e8a33d"),
                            "maybe (NS1)": (n1 & (st == "Maybe"), "#777777")}, "Unit isolation")
    fig.text(0.56, 0.32, "D", fontsize=11, fontweight="bold")
    axD = [fig.add_axes([0.66, 0.19, 0.32, 0.11]), fig.add_axes([0.66, 0.05, 0.32, 0.13])]
    panel_d(axD, dec)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"readout_figure.{ext}", dpi=300)
    plt.close(fig)


def supplement(t, out):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    rdbu = "RdBu_r"
    specs = [(np.clip(t.snr, 0.01, None), SEQ, LogNorm(0.01, 1), "Signal-to-noise ratio", "SNR", [0.01, 0.1, 1],
              ["≤0.01", "0.1", "1"]),
             (t.bias, SEQ, Normalize(*np.nanpercentile(t.bias, [2, 98])), "Readout bias", "a.u.", None, None),
             (t.on_n, rdbu, TwoSlopeNorm(0, -2, 2), "Onset response", "Δ/mean", [-2, 0, 2], ["≤-2", "0", "≥2"]),
             (t.timescale, SEQ, LogNorm(10, 200), "Response timescale", "ms", [20, 50, 100, 200],
              ["20", "50", "100", "200"]),
             (t.cc_norm, SEQ, Normalize(0, 1), "Prediction quality", "cc_norm", [0, 0.5, 1], None),
             (t.off_n, rdbu, TwoSlopeNorm(0, -2, 2), "Offset response", "Δ/mean", [-2, 0, 2], ["≤-2", "0", "≥2"])]
    for ax, (v, cm, nm, ti, un, tk, tl) in zip(axes.ravel(), specs):
        colour_map(ax, t, v, cm, nm, ti, un, ticks=tk, ticklabels=tl)
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"readout_supplement.{ext}", dpi=300)
    plt.close(fig)


def numbers_md(n: dict, dec: dict) -> str:
    def f(x):
        return json.dumps(x)
    lines = ["# Numbers quoted in the readout section", "", "From `readout/results/text_numbers.json` and "
             "`decode.json` (joint ICNet, seed 0).", ""]
    for k, v in n.items():
        lines.append(f"- **{k}**: `{f(v)}`")
    lines += ["", "## Decoding (score [95 % CI over sites]; baseline = rate + SNR)", "",
              "| label | scheme | readout | baseline | readout - baseline CI |", "|---|---|---|---|---|"]
    for lab, v in dec["within"].items():
        for sch, r in v.items():
            lines.append(f"| {lab} | {sch} | {r['score']['readout']:.3f} [{r['ci']['readout'][0]:.3f}, "
                         f"{r['ci']['readout'][1]:.3f}] | {r['score']['baseline']:.3f} | "
                         f"[{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] |")
    for k, r in dec["transfer"].items():
        lines.append(f"| {r['label']} | transfer to {r['dataset']} | {r['score']['readout']:.3f} "
                     f"[{r['ci']['readout'][0]:.3f}, {r['ci']['readout'][1]:.3f}] | {r['score']['baseline']:.3f} | "
                     f"[{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="readout/results")
    ap.add_argument("--out", default="readout/figures")
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(res / "neurons.csv.gz", keep_default_na=True)
    icons = json.load(open(res / "icon_strfs.json"))
    dec = json.load(open(res / "decode.json"))
    with mpl.rc_context(RC):
        main_figure(t, icons, dec, out)
        supplement(t, out)
    (out / "text_numbers.md").write_text(numbers_md(json.load(open(res / "text_numbers.json")), dec))


if __name__ == "__main__":
    main()
