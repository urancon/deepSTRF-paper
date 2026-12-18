"""Compare your runs with the paper's.

  python -m benchmark.compare RUN_DIR [RUN_DIR ...]

For each run (a folder written by ``benchmark.train``):

* its validation curve (median raw cc over neurons, from history.json) at a few epochs, next to
  the lowest, median and highest of the paper's 5 seeds at the same epochs
  (benchmark/results/curves.csv.gz). A view, not a test: 5 seeds span only part of the
  run-to-run variation, and correct runs often step outside their range for a while. A run that
  stays far below it (e.g. still near 0 when the paper's seeds are at 0.5) has a problem. A short
  run is enough (``--max-epochs 60``);
* if ``benchmark.evaluate`` has scored it (neurons.csv), its test score (median cc_norm over the
  reported neurons) against the mean and standard deviation of the paper's 5 seeds.

Seeds fix the split, not the exact trajectory: the same seed on another device or library
version starts from the same split but follows its own path, so expect a run to fall inside
the paper's seed range, not on its own seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.plot import GATE, GATED
from benchmark.runs import parse

RESULTS = Path(__file__).with_name("results")
EPOCHS = (10, 20, 40, 60, 100, 200)


def curve(run_dir: Path, ref: pd.DataFrame, epochs=EPOCHS) -> list[dict]:
    """The run's val_cc at `epochs` (those it reached) next to the paper's seeds."""
    unit, model, _ = Path(run_dir).name.split("__")
    hist = json.load(open(Path(run_dir) / "history.json"))
    r = ref[(ref.unit == unit) & (ref.model == model)]
    rows = []
    for e in epochs:
        if e >= len(hist):
            break
        p = r[r.epoch == e].val_cc
        v = round(float(hist[e]["val_cc"]), 4)
        rows.append(dict(epoch=e, run=v, paper_min=round(float(p.min()), 4),
                         paper_median=round(float(p.median()), 4), paper_max=round(float(p.max()), 4)))
    return rows


def _median(d: pd.DataFrame, unit: str) -> float:
    d = d[np.isfinite(d.raw_cc)]
    if unit in GATED:
        d = d[d.snr > GATE]
    return float(d.cc_norm.median())


def final(run_dir: Path, ref: pd.DataFrame) -> dict:
    """The run's test median cc_norm vs the mean and SD of the paper's seeds."""
    unit, model, _ = Path(run_dir).name.split("__")
    meds = np.array([_median(g, unit) for _, g in
                     ref[(ref.unit == unit) & (ref.model == model)].groupby("seed")])
    v = _median(pd.read_csv(Path(run_dir) / "neurons.csv"), unit)
    m, s = meds.mean(), meds.std(ddof=1)
    return dict(run=round(v, 4), paper_mean=round(float(m), 4), paper_sd=round(float(s), 4),
                z=round(float((v - m) / s), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)
    curves = pd.read_csv(RESULTS / "curves.csv.gz")
    neurons = None
    for d in map(Path, a.run_dirs):
        parse(d.name)
        print(f"\n{d.name}")
        print(pd.DataFrame(curve(d, curves)).to_string(index=False))
        if (d / "neurons.csv").exists():
            if neurons is None:
                neurons = pd.read_csv(RESULTS / "neurons.csv.gz")
            print("test:", final(d, neurons))


if __name__ == "__main__":
    main()
