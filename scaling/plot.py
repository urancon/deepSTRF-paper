"""Draw the scaling figure from scaling/results/.

  python -m scaling.plot [--results scaling/results] [--out scaling/figures]

Scores: test cc_norm, median over neurons per run, mean over seeds (three; six for NS1 in A).
(A) model size at full data: one small multiple per dataset (ferret ICNet, zebra finch StateNet), tiers S to XL
    (width only); * = the benchmark size (black-edged marker); grey dots = seeds; black crosses = failed fits (best
    val cc < half the median of the benchmark-size fits), left out of the mean and drawn at the axis floor if below.
(B) data scaling within a dataset (NAT4 ICNet, Le 2025 StateNet), every model scored on the same 64 reference
    neurons: solid = training sounds subsampled (labels: sound duration), dashed = neurons subsampled (labels: number
    of neurons); band = +-1 s.d. over seeds; black-edged dot = full dataset; shading = more data than the dataset
    holds. x = training neuron-hours (sound-on).
(C) composition of the pooled datasets: outer ring = neurons, inner disk = unique sound (sound-on; shared sound drawn
    with both textures; slices below 5 % of the disk widened to 5 %). The two species are not drawn to scale.
(D) gain of joint training: one point per dataset and combination containing it; x = neuron-hours of the other
    datasets / the dataset's own; y = change in test cc_norm vs the dataset alone (same pipeline), paired by seed;
    bars = +-1 s.d. over seeds.
(E) training strategies, at the size of the largest dataset of the species (ferret XL, finch M): from scratch,
    fine-tuned from the core of the largest dataset (Wingert / AA4), the same with the core frozen, joint model.
Also writes text_numbers.md: the numbers quoted in the scaling section, recomputed, next to the paper's v12 values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

COL = {"ferret": "#1f77b4", "finch": "#2ca02c"}
SP = {"ns1": "ferret", "espejo": "ferret", "nat4": "ferret", "wingert": "ferret", "le": "finch", "aa2": "finch",
      "aa4": "finch"}
LAB = {"ns1": "NS1", "espejo": "Espejo", "nat4": "NAT4", "wingert": "Wingert", "le": "Le 2025", "aa2": "AA2",
       "aa4": "AA4"}
TIERS = ("S", "M", "L", "XL")
RC = {"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
      "legend.fontsize": 5.8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
      "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": 0.6}
INPUTS = Path(__file__).with_name("inputs")


def pale(c, f=0.72):
    return tuple(np.array(to_rgb(c)) * (1 - f) + f)


def nh_label(v):
    return f"{v:.0f} neuron·h" if v >= 10 else f"{v:.1f} neuron·h"


# ------------------------------------------------------------------ A
def panel_a(axes, a, dst):
    nh = dict(zip(dst.unit, dst.neuron_hours))
    for ax, d in zip(axes, ("ns1", "espejo", "nat4", "wingert", "le", "aa2", "aa4")):
        c = COL[SP[d]]
        x = a[a.dataset == d]
        nat = x[x.benchmark_size].tier.iloc[0]
        ok = x[~x.failed]
        lo, hi = ok.cc_norm.min(), ok.cc_norm.max()
        pad = 0.15 * (hi - lo + 1e-3)
        floor = lo - pad
        means = [ok[ok.tier == t].cc_norm.mean() for t in TIERS]
        ax.plot(range(4), means, color=c, lw=1.1, zorder=2)
        for i, t in enumerate(TIERS):
            s = x[x.tier == t]
            ax.scatter(np.full(len(s[~s.failed]), i), s[~s.failed].cc_norm, s=4, color="#999999", zorder=3, lw=0)
            for v in s[s.failed].cc_norm:          # failed fits: at the axis floor when below it
                ax.scatter([i], [max(v, floor)], marker="x", s=12, color="k", lw=0.8, zorder=4, clip_on=False)
            ax.scatter([i], [means[i]], s=14, color=c, edgecolor="k" if t == nat else c, lw=0.7, zorder=5)
        ax.set_ylim(floor, hi + pad)
        ax.set_xticks(range(4), [t + "*" if t == nat else t for t in TIERS])
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(f"{LAB[d]}\n{nh_label(nh[d])}", color=c)
    axes[0].set_ylabel("test cc_norm")


# ------------------------------------------------------------------ B
def _dur(s):
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def panel_b(axes, b, dst):
    nh = dict(zip(dst.unit, dst.neuron_hours))
    for ax, d in zip(axes, ("nat4", "le")):
        c = COL[SP[d]]
        full = b[(b.dataset == d) & (b.axis == "neurons") & (b["size"].astype(str) == "all")]
        placed = [(full.neuron_hours.mean(), full.cc_norm.mean())]          # labels never overlap, panel-wide
        for axis, ls in (("stimuli", "-"), ("neurons", "--")):
            x = b[(b.dataset == d) & (b.axis == axis)]
            g = x.groupby("size", sort=False).agg(x=("neuron_hours", "mean"), y=("cc_norm", "mean"),
                                                  sd=("cc_norm", lambda v: float(np.std(v))),
                                                  dur=("sound_s", "mean")).reset_index()
            g = g.sort_values("x")
            ax.plot(g.x, g.y, ls=ls, color=c, lw=1.0)
            ax.fill_between(g.x, g.y - g.sd, g.y + g.sd, color=c, alpha=0.12, lw=0)
            for _, r in g.iterrows():
                if r["size"] in ("all",) or (axis == "stimuli" and r.name == g.index[-1]):
                    continue
                if any(abs(np.log10(r.x / px)) < 0.45 and abs(r.y - py) < 0.06 for px, py in placed):
                    continue                        # no overlapping labels
                placed.append((r.x, r.y))
                lab = _dur(r.dur) if axis == "stimuli" else f"{r['size']}"
                ax.annotate(lab, (r.x, r.y), xytext=(0, 4 if axis == "stimuli" else -7), textcoords="offset points",
                            fontsize=4.8, ha="center", style="normal" if axis == "stimuli" else "italic", color=c)
        full = b[(b.dataset == d) & (b.axis == "neurons") & (b["size"].astype(str) == "all")]
        fx, fy = full.neuron_hours.mean(), full.cc_norm.mean()
        ax.scatter([fx], [fy], s=18, color=c, edgecolor="k", lw=0.7, zorder=5)
        ax.axvspan(nh[d], ax.get_xlim()[1] * 10, color=c, alpha=0.07, lw=0)
        ax.set_xscale("log")
        ax.set_xlim(right=nh[d] * 8)
        ax.set_title(f"{LAB[d]} ({'ICNet' if d == 'nat4' else 'StateNet'})", color=c)
        ax.set_xlabel("training neuron·h")
    axes[0].set_ylabel("test cc_norm, 64 reference neurons")
    axes[1].legend(handles=[Line2D([], [], color="k", lw=1, label="sounds subsampled"),
                            Line2D([], [], color="k", lw=1, ls="--", label="neurons subsampled")],
                   frameon=False, loc="lower right")


# ------------------------------------------------------------------ C
TEX = {"nat4": "", "wingert": "....", "espejo": "////", "ns1": "-----", "aa2": "", "aa4": "....", "le": "////"}


def _wedges(ax, parts, r_in, r_out, c, min_frac=0.0):
    tot = sum(v for _, v in parts)
    fr = [max(v / tot, min_frac) for _, v in parts]
    fr = np.array(fr) / sum(fr)
    a0 = 90.0
    for (members, v), f in zip(parts, fr):
        solid = any(TEX[m] == "" for m in members)
        ax.add_patch(Wedge((0, 0), r_out, a0 - 360 * f, a0, width=r_out - r_in, facecolor=c if solid else pale(c),
                           hatch="".join(TEX[m] for m in members) or None, edgecolor="white" if solid else c, lw=0))
        a0 -= 360 * f


def panel_c(axes, dst):
    sh = json.load(open(INPUTS / "composition.json"))["shared_s"]
    t = dst.set_index("unit")
    m = lambda u: t.loc[u, "sound_on_min"]                  # noqa: E731
    spec = {"ferret": dict(ring=["nat4", "espejo", "wingert", "ns1"],
                           disk=[(("nat4", "espejo"), m("nat4")),
                                 (("espejo",), m("espejo") - sh["nat4+espejo"] / 60 - sh["espejo+wingert"] / 60),
                                 (("espejo", "wingert"), sh["espejo+wingert"] / 60),
                                 (("wingert",), m("wingert") - sh["espejo+wingert"] / 60), (("ns1",), m("ns1"))]),
            "finch": dict(ring=["aa2", "aa4", "le"],
                          disk=[(("aa2",), m("aa2") - sh["aa2+aa4"] / 60), (("aa2", "aa4"), sh["aa2+aa4"] / 60),
                                (("aa4",), m("aa4") - sh["aa2+aa4"] / 60), (("le",), m("le"))])}
    for ax, (sp, s) in zip(axes, spec.items()):
        c = COL[sp]
        _wedges(ax, [((u,), t.loc[u, "n_neurons"]) for u in s["ring"]], 0.62, 1.0, c)
        _wedges(ax, s["disk"], 0.0, 0.58, c, min_frac=0.05)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
        ax.axis("off")
        n = int(sum(t.loc[u, "n_neurons"] for u in s["ring"]))
        snd = sum(v for _, v in s["disk"])
        nhs = sum(t.loc[u, "neuron_hours"] for u in s["ring"])
        ax.set_title(f"{sp}: {n:,} neurons, {snd / 60:.1f} h of sound, {nhs:,.0f} neuron·h" if snd >= 60 else
                     f"{sp}: {n:,} neurons, {snd:.0f} min of sound, {nhs:,.0f} neuron·h", color=c, fontsize=6)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=c if TEX[u] == "" else pale(c), hatch=TEX[u] or None,
                                         edgecolor="white" if TEX[u] == "" else c, lw=0, label=LAB[u])
                           for u in s["ring"]], frameon=False, loc="center left", bbox_to_anchor=(0.86, 0.5),
                  fontsize=5.5)


# ------------------------------------------------------------------ D
MK = {"ns1": "o", "espejo": "s", "nat4": "^", "wingert": "D", "le": "o", "aa2": "s", "aa4": "^"}


def panel_d(ax, d):
    for _, r in d.iterrows():
        c = COL[r.species]
        ax.errorbar([r.partner_ratio], [r.delta], yerr=[r.sd], fmt=MK[r.dataset], ms=3.2, color=c,
                    mfc=c if r.species == "ferret" else "white", mew=0.7, lw=0.6, capsize=0)
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("neuron·h of the other datasets / own")
    ax.set_ylabel("Δ test cc_norm vs alone")
    ax.legend(handles=[Line2D([], [], ls="", marker=MK[k], ms=3.2, color=COL[SP[k]],
                              mfc=COL[SP[k]] if SP[k] == "ferret" else "white", label=LAB[k]) for k in MK],
              frameon=False, ncol=2, loc="upper left", fontsize=5.3)


# ------------------------------------------------------------------ E
COND = [("scratch", "from scratch", None), ("ft_full", "fine-tune all", None), ("ft_frozen", "frozen core", "pale"),
        ("joint", "joint", None)]


def panel_e(ax, e):
    targets = ["nat4", "espejo", "ns1", "aa2", "le"]
    w = 0.19
    lo = 1.0
    for i, t in enumerate(targets):
        c = COL[SP[t]]
        for j, (cond, _, sty) in enumerate(COND):
            x = e[(e.target == t) & (e.condition == cond)]
            ok = x[~x.failed]
            xc = i + (j - 1.5) * w
            m = ok.cc_norm.mean()
            face = "#8c8c8c" if cond == "scratch" else (pale(c, 0.5) if sty else c)
            ax.bar(xc, m, w * 0.9, color=face, edgecolor="none", hatch="////" if cond == "joint" else None)
            ax.scatter(np.full(len(ok), xc), ok.cc_norm, s=3, color="#555555", zorder=3, lw=0)
            for v in x[x.failed].cc_norm:
                ax.scatter([xc], [v], marker="x", s=10, color="k", lw=0.7, zorder=4)
            lo = min(lo, ok.cc_norm.min())
    ax.set_ylim(lo - 0.08, None)
    ax.set_xticks(range(len(targets)), [LAB[t] for t in targets])
    ax.set_ylabel("test cc_norm")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=k, label=l) for k, l in
                       (("#8c8c8c", "from scratch"), ("#444444", "fine-tune all"), ("#bbbbbb", "frozen core"))] +
              [plt.Rectangle((0, 0), 1, 1, facecolor="#444444", hatch="////", label="joint")],
              frameon=False, fontsize=5.3, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))


# ------------------------------------------------------------------ text numbers
PAPER = {   # numbers as printed in paper v12 (figure v2, older cc_norm estimator)
    "A Espejo S->XL": "0.604 -> 0.625", "A NAT4 S->XL": "0.634 -> 0.658", "A Wingert S->XL": "0.567 -> 0.583",
    "A NAT4 L / XL": "0.657 / 0.658", "A Wingert L / XL": "0.583 / 0.583", "A NS1 failed fits (of 6) at M / L / XL": "1 / 1 / 1",
    "A AA4 S -> L": "0.769 -> 0.781", "A AA2 S / XL": "0.756 / 0.751", "A Le S -> XL": "0.549 -> 0.534",
    "B NAT4 sounds n8 -> n517": "0.22 -> 0.65", "B NAT4 neurons N1 -> all": "0.46 -> 0.65",
    "B NAT4 slope ratio neurons / sounds (per log neuron-h)": "about a quarter",
    "B Le sounds n9 -> n38 -> n76": "0.40 -> 0.55 -> (no further)", "B Le N1 / all / N16-N64": "equal / - / -0.05",
    "D Wingert change range": "-0.008 to +0.002", "D finch changes smaller than 0.01": "6 of 9",
    "D AA2 + Le (largest finch gain)": "+0.019", "D Le with AA2 / with AA2 + AA4": "-0.033 / -0.014",
    "E AA2 ft_full / scratch": "0.745 / 0.748", "E Le ft_full / scratch": "0.494 / 0.515",
    "E AA2 / Le frozen": "0.697 / 0.492", "E AA2 / Le joint": "0.757 / 0.520",
}


def text_numbers(a, b, d, e) -> dict:
    A = a[~a.failed].groupby(["dataset", "tier"]).cc_norm.mean()
    f = lambda x: f"{x:.3f}"                     # noqa: E731
    out = {"A Espejo S->XL": f"{f(A['espejo', 'S'])} -> {f(A['espejo', 'XL'])}",
           "A NAT4 S->XL": f"{f(A['nat4', 'S'])} -> {f(A['nat4', 'XL'])}",
           "A Wingert S->XL": f"{f(A['wingert', 'S'])} -> {f(A['wingert', 'XL'])}",
           "A NAT4 L / XL": f"{f(A['nat4', 'L'])} / {f(A['nat4', 'XL'])}",
           "A Wingert L / XL": f"{f(A['wingert', 'L'])} / {f(A['wingert', 'XL'])}",
           "A NS1 failed fits (of 6) at M / L / XL": " / ".join(
               str(int(a[(a.dataset == 'ns1') & (a.tier == t)].failed.sum())) for t in ("M", "L", "XL")),
           "A AA4 S -> L": f"{f(A['aa4', 'S'])} -> {f(A['aa4', 'L'])}",
           "A AA2 S / XL": f"{f(A['aa2', 'S'])} / {f(A['aa2', 'XL'])}",
           "A Le S -> XL": f"{f(A['le', 'S'])} -> {f(A['le', 'XL'])}"}
    B = b.groupby(["dataset", "axis", "size"]).agg(y=("cc_norm", "mean"), x=("neuron_hours", "mean"))
    out["B NAT4 sounds n8 -> n517"] = f"{B.loc[('nat4', 'stimuli', '8'), 'y']:.2f} -> {B.loc[('nat4', 'stimuli', '517'), 'y']:.2f}"
    out["B NAT4 neurons N1 -> all"] = f"{B.loc[('nat4', 'neurons', '1'), 'y']:.2f} -> {B.loc[('nat4', 'neurons', 'all'), 'y']:.2f}"
    sl = {}
    for ax_ in ("stimuli", "neurons"):
        s = B.loc[("nat4", ax_)].dropna()
        s = s[s.index != "all"] if ax_ == "neurons" else s
        sl[ax_] = np.polyfit(np.log10(s.x), s.y, 1)[0]
    out["B NAT4 slope ratio neurons / sounds (per log neuron-h)"] = f"{sl['neurons'] / sl['stimuli']:.2f}"
    out["B Le sounds n9 -> n38 -> n76"] = " -> ".join(f"{B.loc[('le', 'stimuli', n), 'y']:.2f}" for n in ("9", "38", "76"))
    le_all = B.loc[("le", "neurons", "all"), "y"]
    out["B Le N1 / all / N16-N64"] = (f"{B.loc[('le', 'neurons', '1'), 'y']:.3f} / {le_all:.3f} / "
                                      f"{B.loc[('le', 'neurons', '16'), 'y'] - le_all:+.3f}, "
                                      f"{B.loc[('le', 'neurons', '64'), 'y'] - le_all:+.3f}")
    w = d[d.dataset == "wingert"].delta
    out["D Wingert change range"] = f"{w.min():+.3f} to {w.max():+.3f}"
    fd = d[d.species == "finch"]
    out["D finch changes smaller than 0.01"] = f"{int((fd.delta.abs() < 0.01).sum())} of {len(fd)}"
    g = fd.loc[fd.delta.idxmax()]
    partners = "+".join(LAB[x] for x in g.datasets.split("+") if x != g.dataset)
    out["D AA2 + Le (largest finch gain)"] = f"{LAB[g.dataset]} with {partners}: {g.delta:+.3f}"
    le = fd[fd.dataset == "le"].set_index("datasets").delta
    out["D Le with AA2 / with AA2 + AA4"] = f"{le['le+aa2']:+.3f} / {le['le+aa2+aa4']:+.3f}"
    E = e[~e.failed].groupby(["target", "condition"]).cc_norm.mean()
    out["E AA2 ft_full / scratch"] = f"{f(E['aa2', 'ft_full'])} / {f(E['aa2', 'scratch'])}"
    out["E Le ft_full / scratch"] = f"{f(E['le', 'ft_full'])} / {f(E['le', 'scratch'])}"
    out["E AA2 / Le frozen"] = f"{f(E['aa2', 'ft_frozen'])} / {f(E['le', 'ft_frozen'])}"
    out["E AA2 / Le joint"] = f"{f(E['aa2', 'joint'])} / {f(E['le', 'joint'])}"
    return out


def numbers_md(nums: dict) -> str:
    lines = ["# Numbers quoted in the scaling section", "",
             "Recomputed from `scaling/results/` (deepSTRF 0.1.2 cc_norm) next to the values printed in paper v12, "
             "which used an earlier cc_norm estimator (figure v2).", "", "| quantity | this repository | paper v12 |",
             "|---|---|---|"]
    lines += [f"| {k} | {v} | {PAPER.get(k, '')} |" for k, v in nums.items()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ figure
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default="scaling/results")
    ap.add_argument("--out", default="scaling/figures")
    o = ap.parse_args(argv)
    R, out = Path(o.results), Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = pd.read_csv(R / "panelA.csv"), pd.read_csv(R / "panelB.csv", dtype={"size": str})
    d, e, dst = pd.read_csv(R / "panelD.csv"), pd.read_csv(R / "panelE.csv"), pd.read_csv(R / "datasets.csv")
    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(7.2, 7.6))
        gA = fig.add_gridspec(1, 8, left=0.07, right=0.99, top=0.95, bottom=0.79,
                              width_ratios=[1, 1, 1, 1, 0.25, 1, 1, 1], wspace=0.55)
        panel_a([fig.add_subplot(gA[0, i]) for i in (0, 1, 2, 3, 5, 6, 7)], a, dst)
        gB = fig.add_gridspec(1, 2, left=0.07, right=0.55, top=0.69, bottom=0.47, wspace=0.3)
        panel_b([fig.add_subplot(gB[0, i]) for i in range(2)], b, dst)
        gC = fig.add_gridspec(2, 1, left=0.6, right=0.99, top=0.70, bottom=0.44, hspace=0.25)
        panel_c([fig.add_subplot(gC[i, 0]) for i in range(2)], dst)
        axD = fig.add_axes([0.07, 0.06, 0.36, 0.3])
        panel_d(axD, d)
        axE = fig.add_axes([0.53, 0.06, 0.46, 0.3])
        panel_e(axE, e)
        for lab, (x, y) in zip("ABCDE", ((0.01, 0.975), (0.01, 0.72), (0.58, 0.72), (0.01, 0.39), (0.47, 0.39))):
            fig.text(x, y, lab, fontsize=11, fontweight="bold")
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / f"scaling_figure.{ext}", dpi=300)
        plt.close(fig)
    (out / "text_numbers.md").write_text(numbers_md(text_numbers(a, b, d, e)))


if __name__ == "__main__":
    main()
