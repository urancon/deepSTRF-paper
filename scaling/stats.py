"""Sound-on durations and neuron-hours of the scaling figure's datasets.

Sound-on duration of a stimulus = from its first to its last non-zero audio sample (silent padding excluded).
Neuron-hours of a set of stimuli and neurons = sum over the stimuli of (number of those neurons that heard it) x its
sound-on duration, in hours; a dataset's neuron-hours use all its stimuli and its benchmark population.

  python -m scaling.stats [--out scaling/results/sound_on.csv]
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

import numpy as np
import pandas as pd

from common import data

UNITS = ("ns1", "espejo", "nat4", "wingert", "le", "aa2", "aa4")


def sound_on_s(x, fs: int) -> float:
    nz = np.flatnonzero(np.asarray(x).reshape(-1))
    return 0.0 if nz.size == 0 else (nz[-1] - nz[0] + 1) / fs


@functools.lru_cache(maxsize=None)
def per_stimulus(unit: str) -> pd.DataFrame:
    """One row per stimulus (loader order): name, sound-on seconds."""
    ds = data.load_dataset(unit, waveform=True)
    fs = ds.audio_fs
    return pd.DataFrame(dict(name=[str(m.get("name")) for m in ds.stim_meta],
                             sound_on_s=[sound_on_s(x, fs) for x in ds.stims]))


def neuron_hours(masks, on_s, stims, neurons) -> float:
    """masks: (S, N) bool, on_s: (S,) seconds; distinct stimuli only (tiling adds no data)."""
    st = sorted(set(stims))
    m = np.asarray(masks)[st][:, list(neurons)].sum(1)
    return float((m * np.asarray(on_s)[st]).sum() / 3600)


def dataset_table() -> pd.DataFrame:
    rows = []
    for u in UNITS:
        ds = data.load_dataset(u)
        on = per_stimulus(u).sound_on_s.to_numpy()
        sel = list(ds._selected())
        rows.append(dict(unit=u, n_neurons=len(sel), sound_on_min=on.sum() / 60,
                         neuron_hours=neuron_hours(ds.nrn_masks.numpy(), on, range(len(on)), sel)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="scaling/results/datasets.csv")
    a = ap.parse_args(argv)
    t = dataset_table()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False, float_format="%.6g")
    print(t)


if __name__ == "__main__":
    main()
