"""Collect scored runs into the scaling figure's tables (called by python -m scaling.evaluate --tables).

Inputs: <runs>/<id>/{neurons.csv, config.json} for every scaling run; <benchmark>/<id>/{neurons.csv, config.json} for
the benchmark runs the figure reuses (panel A at the benchmark size, panel E's AA2 from scratch and the reference
fits of its failed-fit rule). Panel B's x (training neuron-hours, sound-on) and the datasets' neuron-hours need the
data (scaling/stats.py); datasets.csv in --out is reused when present.
Outputs in --out: neurons.csv.gz, runs.csv, datasets.csv, panelA.csv, panelB.csv, panelD.csv, panelE.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scaling import evaluate, runs, stats

BENCH_RUNS = sorted({f"{u}__{m}__seed{k}" for u, m in runs.SPEC["size"]["units"].items() for k in runs.SPEC["seeds"]}
                    | {f"aa2__statenet__seed{k}" for k in runs.SPEC["seeds"]})


def best_val(d: Path, cfg: dict):
    """The run's best validation cc (mean over neurons at the best epoch): config.json, else history.json (runs
    trained before the value was recorded)."""
    if cfg.get("best_val_cc") is not None:
        return cfg["best_val_cc"]
    f = d / "history.json"
    if not f.exists():
        return None
    import numpy as np
    v = [float(np.nanmean(np.asarray(h["val_cc"], dtype=float))) for h in json.load(open(f)) if "val_cc" in h]
    v = [x for x in v if np.isfinite(x)]
    return max(v) if v else None


def _read(d: Path, rid: str, dataset=None):
    f = d / "neurons.csv"
    if not f.exists():
        return None, None
    df = pd.read_csv(f)
    if "dataset" not in df:
        df["dataset"] = dataset
    df.insert(0, "run", rid)
    cfg = json.load(open(d / "config.json"))
    if cfg.get("smoke") or cfg.get("max_epochs") is not None:
        return None, None                      # smoke / capped runs never enter the tables
    return df[["run", "dataset", "cell_id", "raw_cc", "cc_norm"]], best_val(d, cfg)


def training_neuron_hours(rid: str) -> dict:
    """Panel B x: distinct training sounds x neurons of the run (sound-on), and the training sound duration."""
    from common import data
    r = runs.parse(rid)
    kw = r.fit_kwargs()
    u = data.build(r.unit, r.seed, split=kw.get("split"), population=kw.get("population"))
    on_by_name = dict(zip(stats.per_stimulus(r.unit).name, stats.per_stimulus(r.unit).sound_on_s))
    ds = u.dataset
    on = [on_by_name[str(ds.stim_meta[a].get("name"))] for a in range(len(ds.stims))]
    train = u.train
    if "train_subset" in kw:
        fields = json.load(open(data.SPLITS / f"{r.unit}.json"))["key"]
        train = data.subset_positions(data.stimulus_positions(u, fields), u.train, kw["train_subset"])
    stims = [ds._iter_idx[i] for i in train]
    return dict(neuron_hours=stats.neuron_hours(ds.nrn_masks.numpy(), on, stims, ds._selected()),
                sound_s=float(sum(on[s] for s in set(stims))))


def build(root: Path, bench: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    parts, meta = [], {}
    for rid in runs.run_ids():
        df, bv = _read(root / rid, rid)
        if df is not None:
            parts.append(df)
            meta[rid] = bv
    for b in BENCH_RUNS:
        df, bv = _read(bench / b, f"benchmark:{b}", dataset=b.split("__")[0])
        if df is not None:
            parts.append(df)
            meta[f"benchmark:{b}"] = bv
    nr = pd.concat(parts, ignore_index=True)
    nh = {rid: training_neuron_hours(rid) for rid in runs.run_ids(panel="B") if rid in meta}
    dsf = out / "datasets.csv"
    dst = pd.read_csv(dsf) if dsf.exists() else stats.dataset_table()
    write(out, nr, meta, nh, dst)


def write(out: Path, nr, meta: dict, nh: dict, dst: pd.DataFrame) -> None:
    """The shipped tables (also used by the local export of the paper runs)."""
    nr.to_csv(out / "neurons.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame([dict(run=k, best_val_cc=v, **nh.get(k, {})) for k, v in meta.items()]).to_csv(
        out / "runs.csv", index=False, float_format="%.6g")
    dst.to_csv(out / "datasets.csv", index=False, float_format="%.6g")
    ds_nh = dict(zip(dst.unit, dst.neuron_hours))
    evaluate.panel_a(nr, meta).to_csv(out / "panelA.csv", index=False, float_format="%.6g")
    evaluate.panel_b(nr, nh).to_csv(out / "panelB.csv", index=False, float_format="%.6g")
    evaluate.panel_d(nr, ds_nh).to_csv(out / "panelD.csv", index=False, float_format="%.6g")
    evaluate.panel_e(nr, meta).to_csv(out / "panelE.csv", index=False, float_format="%.6g")
