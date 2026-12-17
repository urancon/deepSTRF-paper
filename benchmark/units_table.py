"""Supplementary table of the benchmark datasets: neurons, stimuli, sound duration, repeats,
time step, neuron-hours (sum over stimuli of neurons recorded x duration), model size tier.

  python -m benchmark.units_table [--units ...]  ->  results/units.csv, figures/units_table.tex
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import data

HERE = Path(__file__).parent
META = {  # unit: (label, species, areas, recording)
    "aa2": ("CRCNS AA2", "zebra finch", "MLd, OV, Field L, CM", "extracellular"),
    "aa4": ("CRCNS AA4", "zebra finch", "auditory pallium", "extracellular"),
    "le": ("Le 2025", "zebra finch", "CM, Field L, NCM", "extracellular"),
    "ns1": ("NS1", "ferret", "A1, AAF", "extracellular"),
    "nat4": ("NAT4", "ferret", "A1, PEG", "extracellular"),
    "espejo": ("Espejo 2019", "ferret", "A1", "extracellular"),
    "wingert": ("Wingert 2026", "ferret", "A1, PEG", "extracellular"),
    "downer": ("Downer 2025", "squirrel monkey", "core, belt, parabelt", "extracellular"),
    "ac1_wehr": ("AC1 Wehr", "rat", "A1", "whole-cell $V_m$"),
    "ac1_asari": ("AC1 Asari", "rat", "A1", "whole-cell $V_m$"),
    "ac1_mgb": ("AC1 Asari", "rat", "MGB", "cell-attached"),
    "gosselin_ephys": ("Gosselin 2025", "mouse", "CN, IC", "extracellular"),
    "gosselin_ac": ("Gosselin 2025", "mouse", "AC", "2-photon"),
    "bagur_ephys": ("Bagur 2025", "mouse", "IC, MGB", "extracellular"),
    "bagur_2p": ("Bagur 2025", "mouse", "AC, MGB, IC", "2-photon"),
}


def stats(unit: str) -> dict:
    u = data.build(unit, 0)
    ds, info = u.dataset, u.info
    sel = ds._selected()
    dt = info.frame_dt_ms or info.dt_ms          # response bin (imaging: frame period)
    dur, reps, bins = [], [], 0
    for s in range(len(ds.stims)):
        T = None
        n_seen = 0
        for n in sel:
            r = ds.responses[s][n]
            if tuple(r.shape) != (1, 1):
                T = r.shape[-1]
                reps.append(r.shape[0])
                n_seen += 1
        dur.append((T or 0) * dt / 1000)
        bins += n_seen * int(ds.stims[s].shape[-1])
    return dict(unit=unit, N=len(sel), n_stimuli=len(ds.stims), sound_s=float(np.sum(dur)),
                median_repeats=float(np.median(reps)), neuron_hours=bins * info.dt_ms / 3.6e6,
                dt_ms=info.dt_ms, frame_dt_ms=info.frame_dt_ms, tier=info.tier,
                n_split=(len(u.train), len(u.val), len(u.test)))


def latex_row(unit: str, s: dict) -> str:
    lab, sp, ar, rec = META[unit]
    dt = f"{s['dt_ms']:g}" if not s["frame_dt_ms"] else f"5 / {s['frame_dt_ms']:.1f}"
    tr, va, te = s["n_split"]
    return (f"{lab} & {sp} & {ar} & {rec} & \\num{{{s['N']}}} & {tr}/{va}/{te} & "
            f"{s['sound_s'] / 60:.1f} & {s['median_repeats']:g} & {dt} & "
            f"{s['neuron_hours']:.1f} & {s.get('tier', '')} \\\\")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", nargs="*", default=list(META))
    a = ap.parse_args(argv)
    rows = [stats(u) for u in a.units]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "results" / "units.csv", index=False)
    open(HERE / "figures" / "units_table.tex", "w").write(
        "\n".join(latex_row(r["unit"], r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
