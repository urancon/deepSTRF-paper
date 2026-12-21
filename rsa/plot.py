"""Draw the RSA figure from rsa/results/ (and the deterministic family probes for panel A's examples).

  python -m rsa.plot [--results rsa/results] [--out rsa/figures]

A  top: two zebra-finch examples per plotted family (spectrograms of regenerated probes); middle: IC (B)
   model responses (seed mean, minus the pre-stimulus mean) to two Bagur sounds; bottom: time-averaged and
   time-resolved similarity matrices of IC (B) on Bagur's 18 kept test sounds, and their difference.
   The paper's network drawing and animal icons are not redrawn.
B  gap per population and family (points), with each group's sound control (dashed).
C  similarity of each version to its original vs shuffled-segment length and tempo; solid: aligned
   time-resolved, dashed: time-averaged; grey: the sounds (model input); dotted: 0.5, the break threshold.
Also writes breaks.md: integration window and tempo limits per population (point estimates).
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from rsa import probes

# examples of panel A, chosen by index (the paper's examples were picked by eye, without a script)
EXAMPLES = (("spectral", "Spectral differences", ("spectral_04_tone", "spectral_26_noise")),
            ("temporal", "Temporal differences", ("temporal_31_fall", "temporal_18_train")),
            ("distinct", "Both", ("distinct_03_band", "distinct_10_band")))
FAM = (("spectral", "spectrum only", "#1b9e77"), ("temporal", "time course only", "#d95f02"),
       ("distinct", "both", "#7570b3"))
POPS_B = [(0, "IC 2p", "IC"), (1, "TH 2p", "TH"), (2, "AC 2p", "AC"), (3, "AC 2p (G)", "AC"),
          (5, "CN (G)", "CN"), (6, "IC (G)", "IC"), (7, "IC (B)", "IC"), (8, "TH (B)", "TH"),
          (10, "MLd", "MLd"), (11, "OV", "OV"), (12, "Field L", "Field L"), (13, "CM", "CM")]
REFS_B = [(0, 2, "mouse 2p (Bagur frames)"), (3, 3, "AC 2p (G) (Gosselin frames)"),
          (5, 6, "mouse (Gosselin calibration)"), (7, 8, "mouse (Bagur calibration)"), (10, 13, "AA2 input (mel)")]
SUB_B = [(0, 2, "Bagur"), (3, 3, "Gosselin"), (5, 6, "Gosselin"), (7, 8, "Bagur"), (10, 13, "AA2")]
GROUPS_B = [(0, 3, "mouse 2p"), (5, 8, "mouse ephys"), (10, 13, "zebra finch ephys")]
MOUSE_CM = LinearSegmentedColormap.from_list("mouse_brown", ["#f1e4da", "#c49a83", "#8c564b", "#3b1f17"])
FINCH_CM = mpl.colormaps["Greens"]
POPS_C = {"mouse": [("CN (G)", MOUSE_CM(0.40), "^"), ("IC (G)", MOUSE_CM(0.62), "^"),
                    ("IC (B)", MOUSE_CM(0.62), "o"), ("TH (B)", MOUSE_CM(0.88), "o")],
          "finch": [("MLd", FINCH_CM(0.35), "s"), ("OV", FINCH_CM(0.52), "s"),
                    ("Field L", FINCH_CM(0.70), "s"), ("CM", FINCH_CM(0.90), "s")]}
SOUNDS_C = {"mouse": "mouse (Bagur calibration)", "finch": "AA2 input (mel)"}
GREY, INK, MUTED = "#9e9e9e", "#222222", "#777777"
DASH = (0, (3, 1.5))
RC = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
      "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
      "pdf.fonttype": 42, "svg.fonttype": "none"}


def letter(fig, ax, s):
    fig.text(ax.get_position().x0 - 0.05, ax.get_position().y1 + 0.01, s, fontsize=10, fontweight="bold")


# ------------------------------------------------------------------ A
def spectro(ax, x, fs):
    from scipy.signal import spectrogram
    f, t, S = spectrogram(x.astype(np.float64), fs, nperseg=512, noverlap=448)
    k = (f >= 500) & (f <= 9000)
    L = 10 * np.log10(S[k] + 1e-30)
    ax.pcolormesh(t, f[k] / 1e3, L, cmap="viridis", vmin=L.max() - 60, shading="auto", rasterized=True)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8])
    ax.set_yticklabels(["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlim(0, 0.5)


def category(name):
    return "tones" if name.startswith("tono") else "ramps" if name.startswith(("Up", "Down")) else \
        "AM" if name.startswith("Sin") else "chirps"


def panel_a(fig, gs, a):
    fam = probes.render_family("finch")
    sub = gs.subgridspec(3, 2, hspace=0.55, wspace=0.08)
    first = None
    for r, (_, label, names) in enumerate(EXAMPLES):
        for c, n in enumerate(names):
            ax = fig.add_subplot(sub[r, c])
            first = first or ax
            spectro(ax, fam[n], 48000)
            if c == 0:
                ax.set_ylabel("kHz")
                ax.set_title(label, loc="left", fontsize=6.5, fontweight="bold", pad=2,
                             color=dict((f, col) for f, _, col in FAM)[EXAMPLES[r][0]])
            else:
                ax.set_yticklabels([])
            if r < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)")
    return first


def panel_a_rasters(fig, gs, a):
    sub = gs.subgridspec(1, 2, wspace=0.08)
    R = {k: np.asarray(v) for k, v in a["rasters"].items()}
    first = R[list(R)[0]]
    order = np.argsort(np.argmax(first, -1) + 1e-3 * first.mean(-1))
    vmax = np.percentile(np.abs(np.concatenate(list(R.values()))), 99)
    t = np.asarray(a["t"])
    for k, (name, M) in enumerate(R.items()):
        ax = fig.add_subplot(sub[0, k])
        im = ax.imshow(M[order], aspect="auto", cmap="magma", vmin=-vmax, vmax=vmax, interpolation="nearest",
                       extent=[t[0], t[-1], len(order), 0], rasterized=True)
        ax.set_title(name, fontsize=6)
        ax.set_xticks([0, 0.25, 0.5, 0.75])
        ax.set_xticklabels(["0", "", "0.5", ""])
        ax.set_xlabel("time (s)")
        ax.set_yticks([])
        if k == 0:
            ax.set_ylabel("IC (B) model\nneurons")
            ax0 = ax
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-0.2, 0, 0.2])
    cb.ax.tick_params(labelsize=5)
    cb.ax.set_title("a.u.", fontsize=5.5)
    return ax0


def panel_a_matrices(fig, gs, a):
    sub = gs.subgridspec(1, 3, wspace=0.22)
    names = a["sounds"]
    cats = [category(n) for n in names]
    edges = [i for i in range(1, len(cats)) if cats[i] != cats[i - 1]]
    M = [("time-averaged", np.array(a["Id"]), f"mean {a['mean_Id']:.2f}", "RdBu_r", (-1, 1)),
         ("time-resolved", np.array(a["Sq"]), f"mean {a['mean_Sq']:.2f}", "RdBu_r", (-1, 1)),
         ("difference", np.array(a["Id"]) - np.array(a["Sq"]), f"gap {a['gap']:+.3f}", "PuOr_r", (-0.5, 0.5))]
    ims = []
    for k, (title, X, foot, cmap, lim) in enumerate(M):
        ax = fig.add_subplot(sub[0, k])
        ims.append(ax.imshow(X, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest"))
        for e in edges:
            ax.axhline(e - 0.5, color="white", lw=0.8)
            ax.axvline(e - 0.5, color="white", lw=0.8)
        ax.set_title(title, fontsize=6.5, color={"time-averaged": "#d62728", "time-resolved": "#1f77b4"}.get(title, INK))
        ax.set_xticks([])
        ax.set_xlabel(foot, fontsize=6)
        if k == 0:
            mids = [(a0 + a1 - 1) / 2 for a0, a1 in zip([0] + edges, edges + [len(cats)])]
            ax.set_yticks(mids)
            ax.set_yticklabels([cats[int(np.ceil(m))] for m in mids], fontsize=5.5)
            ax.tick_params(axis="y", length=0)
            ax0 = ax
        else:
            ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(ims[0], ax=fig.axes[-3:-1], orientation="horizontal", fraction=0.06, pad=0.18,
                      ticks=[-1, 0, 1])
    cb.set_label("similarity (r)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    cb = fig.colorbar(ims[2], ax=fig.axes[-2], orientation="horizontal", fraction=0.06, pad=0.18,
                      ticks=[-0.5, 0, 0.5])
    cb.set_label("difference", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    return ax0


# ------------------------------------------------------------------ B
def panel_b(ax, gaps, controls):
    g = {(r.population, r.family): r.value for r in gaps[gaps.measure == "gap"].itertuples()}
    c = {(r.reference, r.family): r.value for r in controls[controls.measure == "gap"].itertuples()}
    for k, (fam, label, col) in enumerate(FAM):
        dx = (k - 1) * 0.22
        for i0, i1, ref in REFS_B:
            if (ref, fam) in c:
                ax.plot([i0 - 0.4, i1 + 0.4], [c[(ref, fam)]] * 2, color=col, lw=1.0, ls=(0, (3, 2)), alpha=0.9)
        xs = [(x + dx, g[(p, fam)]) for x, p, _ in POPS_B if (p, fam) in g]
        if xs:
            ax.plot(*zip(*xs), "o", ms=3.2, color=col, mec="white", mew=0.5, ls="none")
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.set_xlim(-0.6, 13.6)
    ax.set_ylabel("gap (time-averaged - time-resolved)", labelpad=3)
    ax.set_xticks([x for x, _, _ in POPS_B])
    ax.set_xticklabels([t for _, _, t in POPS_B])
    ax.tick_params(axis="x", length=2.5, pad=2)
    tr = ax.get_xaxis_transform()
    for spans, y, fs in ((SUB_B, -0.115, 6.5), (GROUPS_B, -0.27, 7)):
        for i0, i1, lab in spans:
            ax.plot([i0 - 0.35, i1 + 0.35], [y, y], color=MUTED, lw=0.7, transform=tr, clip_on=False)
            ax.text((i0 + i1) / 2, y - 0.02, lab, ha="center", va="top", fontsize=fs, color=INK, transform=tr)
    h = [Line2D([], [], color=MUTED, lw=1.0, ls=(0, (3, 2)))] + \
        [Line2D([], [], color=col, marker="o", ms=3.2, mec="white", mew=0.5, ls="none") for _, _, col in FAM]
    ax.legend(h, ["sound control"] + [lab for _, lab, _ in FAM], frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)


# ------------------------------------------------------------------ C
def series(curves, pop, measure, kind):
    d = curves[(curves.population == pop) & (curves.measure == measure) & curves.version.str.startswith(kind)]
    if kind == "shf":
        d = d[d.version != "shf480"]                     # the paper's panel stops at 375 ms
    x = np.log2(d.version.str[3:].astype(float).to_numpy())
    o = np.argsort(x)
    return x[o], d.value.to_numpy()[o]


def panel_c_axis(ax, curves, sp, kind):
    for measure, ls in (("Id", DASH), ("Al", "-")):
        x, y = series(curves, SOUNDS_C[sp], measure, kind)
        ax.plot(x, y, color=GREY, lw=2.2, ls=ls, alpha=0.6, solid_capstyle="round", zorder=1)
    for pop, col, mk in POPS_C[sp]:
        for measure, ls, lw, alpha, mfc in (("Id", DASH, 0.9, 0.75, "white"), ("Al", "-", 1.3, 1.0, col)):
            x, y = series(curves, pop, measure, kind)
            ax.plot(x, y, color=col, lw=lw, ls=ls, alpha=alpha, marker=mk, ms=2.6, mfc=mfc, mec=col, mew=0.6,
                    zorder=3 if measure == "Al" else 2)
    ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
    ax.set_ylim(-0.05, 1.08)
    if kind == "shf":
        ax.set_xlim(np.log2(400), np.log2(9))
        ticks = [240, 120, 60, 30, 15]
        ax.set_xticks(np.log2(ticks))
        ax.set_xticklabels([str(t) for t in ticks])
    else:
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xticklabels(["x0.25", "x0.5", "x1", "x2", "x4"])


def panel_c(fig, gs, curves):
    sub = gs.subgridspec(2, 2, hspace=0.12, wspace=0.08)
    first = None
    for r, sp in enumerate(("mouse", "finch")):
        for c, kind in enumerate(("shf", "tmp")):
            ax = fig.add_subplot(sub[r, c])
            first = first or ax
            panel_c_axis(ax, curves, sp, kind)
            if c == 0:
                ax.set_ylabel(f"{sp}\nsimilarity to original\n(normalised)")
            else:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("shuffled segment length (ms)" if kind == "shf" else "tempo (pitch kept)")
            if c == 0:
                ax.legend([Line2D([], [], color=col, marker=mk, ms=3, lw=1.3) for _, col, mk in POPS_C[sp]],
                          [f"{sp} {p}" for p, _, _ in POPS_C[sp]], frameon=False, loc="lower left", fontsize=5.5)
            elif r == 0:
                ax.legend([Line2D([], [], color="#555555", lw=1.3),
                           Line2D([], [], color="#555555", lw=0.9, ls=DASH, marker="o", mfc="white", ms=3),
                           Line2D([], [], color=GREY, lw=2.2, alpha=0.6),
                           Line2D([], [], color=GREY, lw=2.2, ls=DASH, alpha=0.6)],
                          ["time-resolved, aligned", "time-averaged", "sounds, aligned", "sounds, time-averaged"],
                          frameon=False, loc="lower center", fontsize=5.5)
    return first


# ------------------------------------------------------------------ break table
def break_table(breaks, pops) -> str:
    b = breaks[breaks.measure == "Al"]
    lat = dict(zip(pops.population, pops.latency_ms))
    n = dict(zip(pops.population, pops.n))
    rows = ["Integration windows (shuffled-segment length at which the aligned time-resolved similarity falls to "
            "0.5) and tempo limits, StateNet seed means, 100 shared 2-8 kHz natural sounds; point estimates.", "",
            "| species | population | n | latency (ms) | integration window (ms) | tempo speed-up limit | "
            "tempo slow-down limit |", "|---|---|---|---|---|---|---|"]
    fmt = {"shf": lambda v: f"{2 ** v:.0f}", "tmp_up": lambda v: f"x{2 ** v:.2f}", "tmp_down": lambda v: f"x{2 ** v:.2f}"}
    beyond = {"shf": "< 10 ms", "tmp_up": "> x4", "tmp_down": "< x0.25"}
    for sp, pp in POPS_C.items():
        for pop, _, _ in pp:
            d = {r.path: r.break_log2 for r in b[b.population == pop].itertuples()}
            if not d:
                continue
            cell = lambda k: beyond[k] + " (beyond the grid)" if pd.isna(d[k]) else fmt[k](d[k])  # noqa: E731
            rows.append(f"| {sp} | {pop} | {n.get(pop)} | {lat.get(pop):.0f} | {cell('shf')} | {cell('tmp_up')} | "
                        f"{cell('tmp_down')} |")
    return "\n".join(rows) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="rsa/results")
    ap.add_argument("--out", default="rsa/figures")
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gaps, controls = pd.read_csv(res / "family_gaps.csv"), pd.read_csv(res / "sound_controls.csv")
    curves, breaks = pd.read_csv(res / "natural_curves.csv"), pd.read_csv(res / "breaks.csv")
    pops = pd.read_csv(res / "populations.csv")
    pa = json.loads((res / "panel_a.json").read_text())
    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(7.2, 7.6))
        outer = fig.add_gridspec(1, 2, width_ratios=(0.36, 0.64), wspace=0.34, left=0.08, right=0.99,
                                 top=0.96, bottom=0.07)
        left = outer[0, 0].subgridspec(3, 1, height_ratios=(1.25, 0.75, 0.9), hspace=0.42)
        right = outer[0, 1].subgridspec(2, 1, height_ratios=(0.8, 1.2), hspace=0.42)
        axA = panel_a(fig, left[0], pa)
        panel_a_rasters(fig, left[1], pa)
        panel_a_matrices(fig, left[2], pa)
        axB = fig.add_subplot(right[0])
        panel_b(axB, gaps, controls)
        axC = panel_c(fig, right[1], curves)
        for ax, s in ((axA, "A"), (axB, "B"), (axC, "C")):
            letter(fig, ax, s)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / f"rsa_figure.{ext}", dpi=300)
        plt.close(fig)
    (out / "breaks.md").write_text(break_table(breaks, pops))


if __name__ == "__main__":
    main()
