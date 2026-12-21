"""Score the scaling runs and build the figure's tables.

  python -m scaling.evaluate RUN_ID [RUN_ID ...] [--runs runs/scaling] [--device D]
      -> <runs>/<run id>/neurons.csv (dataset, cell_id, raw_cc, cc_norm; NaN outside the test cohort)
  python -m scaling.evaluate --tables [--runs runs/scaling] [--benchmark runs/benchmark] [--out scaling/results]
      -> neurons.csv.gz (every scored run, plus the benchmark runs the figure reuses), runs.csv (best val cc,
         training neuron-hours) and panel{A,B,D,E}.csv

Every score is a per-run median over neurons of the test cc_norm (the dataset's neurons in a joint run; finite
values, no SNR gate), then mean +/- s.d. over seeds (np.std). Panel B: median over the 64 reference neurons of
the dataset (pooled over the groups of a population size). Panel D: change vs the same dataset trained alone, paired
by seed (a missing alone seed is replaced by the mean of the others); x = neuron-hours of the partner datasets over
the dataset's own. Panels A / E: a fit is failed when its best validation cc (mean over neurons, the early-stopping
monitor) is below half the median of the dataset's reference fits (A: benchmark size; E: from scratch at the
benchmark size, same pipeline); failed fits are left out of the mean.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from scaling import runs

DS_OF_UNIT = {"ns1f": "ns1", "finch_aa2": "aa2", "finch_aa4x": "aa4", "finch_le32": "le"}
SPECIES = {"ferret": ("ns1", "espejo", "nat4", "wingert"), "finch": ("le", "aa2", "aa4")}
FINCH_ALONE = {"aa2": "aa2", "aa4": "aa4x", "le": "le32"}
FINCH_SETS = {frozenset({"aa2", "aa4"}): "aa2aa4", frozenset({"aa2", "le"}): "aa2le",
              frozenset({"aa4", "le"}): "aa4le", frozenset({"aa2", "aa4", "le"}): "aa2aa4le"}
REFS = Path(__file__).with_name("inputs") / "neuron_panels.json"


# ------------------------------------------------------------------ scoring
def score_run(rid: str, root: Path, device: str = "cpu") -> pd.DataFrame:
    import torch
    from common import score
    from common.train import load_trained, unit_for
    r = runs.parse(rid)
    d = root / rid
    cfg = json.load(open(d / "config.json"))
    if r.kind == "joint":
        from common import joint
        from readout.neurons import scores
        df = scores(d, joint.build(r.arm, r.seed, smoke=cfg["smoke"]), device)
    else:
        kw = r.fit_kwargs()
        u = unit_for(r.unit, r.model, r.seed, smoke=cfg["smoke"], split=kw.get("split"),
                     population=kw.get("population"))
        m = load_trained(cfg, torch.load(d / "best.pt", map_location="cpu"), u)
        df = score.score(m, u, device=device, with_snr=False)
        ds = u.dataset
        df["dataset"] = [str(ds.nrn_meta[n].get("dataset", DS_OF_UNIT.get(r.unit, r.unit)))
                         for n in ds._selected()]
    df = df[["dataset", "cell_id", "raw_cc", "cc_norm"]]
    df.to_csv(d / "neurons.csv", index=False)
    return df


# ------------------------------------------------------------------ table helpers (pure)
def run_median(nr: pd.DataFrame, run: str, dataset=None, finite_raw: bool = False) -> float:
    x = nr[nr.run == run]
    if dataset is not None:
        x = x[x.dataset == dataset]
    x = x[np.isfinite(x.cc_norm)]
    if finite_raw:
        x = x[np.isfinite(x.raw_cc)]
    return float(np.median(x.cc_norm)) if len(x) else np.nan


def reference_median(nr: pd.DataFrame, ref_cells) -> float:
    """Median over the reference cells of the given rows (one value per cell, pooled over runs)."""
    x = nr[nr.cell_id.isin(set(ref_cells)) & np.isfinite(nr.cc_norm)].drop_duplicates("cell_id")
    return float(np.median(x.cc_norm)) if len(x) else np.nan


def failed(best: dict, reference) -> dict:
    ref = list(reference)
    if not ref or any(v is None or not np.isfinite(v) for v in ref):
        raise ValueError(f"failed-fit rule: a reference fit has no best val cc ({ref}); "
                         "score the reference runs first (their config.json or history.json)")
    thr = 0.5 * float(np.median(ref))
    return {k: (v is not None and np.isfinite(v) and v < thr) for k, v in best.items()}


def paired_delta(joint: list, alone: list):
    a = [x for x in alone if x is not None and np.isfinite(x)]
    am = float(np.mean(a)) if a else np.nan
    d = [x - (alone[s] if alone[s] is not None and np.isfinite(alone[s]) else am)
         for s, x in enumerate(joint) if x is not None and np.isfinite(x)]
    return (float(np.mean(d)), float(np.std(d)), len(d)) if d else (np.nan, np.nan, 0)


# ------------------------------------------------------------------ panels
def panel_a(nr, meta) -> pd.DataFrame:
    rows = []
    for u, m in runs.SPEC["size"]["units"].items():
        nat = runs.NATIVE[u]
        seeds = runs.SPEC["size"]["ns1_seeds"] if u == "ns1" else runs.SPEC["seeds"]
        ids = {}
        for t in runs.SPEC["size"]["tiers"]:
            for k in seeds:
                ids[(t, k)] = f"benchmark:{u}__{m}__seed{k}" if (t == nat and k < 3) else f"size__{u}__{m}__t{t}__seed{k}"
        ref = [meta.get(ids[(nat, k)]) for k in seeds]
        fl = failed({key: meta.get(i) for key, i in ids.items()}, ref)
        for (t, k), i in ids.items():
            rows.append(dict(dataset=u, model=m, tier=t, seed=k, benchmark_size=t == nat, run=i,
                             cc_norm=run_median(nr, i), best_val_cc=meta.get(i), failed=fl[(t, k)]))
    return pd.DataFrame(rows)


def panel_b(nr, nh) -> pd.DataFrame:
    """nh: run id -> training neuron-hours (sound-on); dur: run id -> training sound-on seconds (in nh table)."""
    refs = json.load(open(REFS))
    rows = []
    for u, c in runs.SPEC["stimuli"].items():
        for n in c["n"]:
            for k in runs.SPEC["seeds"]:
                i = f"stim__{u}__{c['model']}__n{n}__seed{k}"
                rows.append(dict(dataset=u, axis="stimuli", size=n, seed=k,
                                 cc_norm=reference_median(nr[nr.run == i], refs[u]),
                                 neuron_hours=nh.get(i, {}).get("neuron_hours"),
                                 sound_s=nh.get(i, {}).get("sound_s")))
    for u, c in runs.SPEC["neurons"].items():
        full_n = runs.SPEC["stimuli"][u]["n"][-1]
        for N in c["N"] + ["all"]:
            for k in ((0,) if N == 1 else runs.SPEC["seeds"]):
                if N == "all":
                    ids = [f"stim__{u}__{c['model']}__n{full_n}__seed{k}"]
                else:
                    groups = 64 if N == 1 else (4 if N == 16 else 1)
                    ids = [f"pop__{u}__{c['model']}__N{N}g{g}__seed{k}" for g in range(groups)]
                x = [nh.get(i, {}).get("neuron_hours") for i in ids]
                x = [v for v in x if v is not None]
                rows.append(dict(dataset=u, axis="neurons", size=N, seed=k,
                                 cc_norm=reference_median(nr[nr.run.isin(ids)], refs[u]),
                                 neuron_hours=float(np.mean(x)) if x else None, sound_s=None))
    return pd.DataFrame(rows)


def _ferret_arm(S) -> str:
    order = SPECIES["ferret"]
    key = tuple(d for d in ("nat4", "espejo", "ns1", "wingert") if d in S)
    named = {("nat4", "espejo"): "joint", ("nat4", "espejo", "ns1"): "joint3", ("nat4", "espejo", "ns1", "wingert"): "joint4"}
    assert set(key) <= set(order)
    return named.get(key, "_".join(key))


def panel_d(nr, ds_nh: dict) -> pd.DataFrame:
    """ds_nh: dataset -> neuron-hours (sound-on)."""
    rows = []
    for sp, dsets in SPECIES.items():
        for size in range(2, len(dsets) + 1):
            for S in map(frozenset, combinations(dsets, size)):
                for d in S:
                    if sp == "ferret":
                        jr = [f"joint__{_ferret_arm(S)}__icnet__seed{k}" for k in runs.SPEC["seeds"]]
                        ar = [f"joint__{d}__icnet__seed{k}" for k in runs.SPEC["seeds"]]
                        j = [run_median(nr, i, d) for i in jr]
                        a = [run_median(nr, i, d) for i in ar]
                    else:
                        jr = [f"finch__{FINCH_SETS[S]}__statenet__fold{k}" for k in runs.SPEC["seeds"]]
                        ar = [f"finch__{FINCH_ALONE[d]}__statenet__fold{k}" for k in runs.SPEC["seeds"]]
                        j = [run_median(nr, i, d, finite_raw=True) for i in jr]
                        a = [run_median(nr, i, d, finite_raw=True) for i in ar]
                    m, sd, n = paired_delta(j, a)
                    rows.append(dict(species=sp, datasets="+".join(x for x in dsets if x in S), dataset=d,
                                     n_datasets=size, delta=m, sd=sd, n_seeds=n,
                                     partner_ratio=sum(ds_nh[p] for p in S if p != d) / ds_nh[d],
                                     joint=json.dumps(j), alone=json.dumps(a)))
    return pd.DataFrame(rows)


E_CONDITIONS = {   # target -> condition -> (run id pattern, dataset); {k} = seed
    "nat4": {"scratch": "size__nat4__icnet__tXL__seed{k}", "ft_full": "ft__nat4__icnet__ft_full__seed{k}",
             "ft_frozen": "ft__nat4__icnet__ft_frozen__seed{k}", "joint": "joint__joint4__icnet__seed{k}"},
    "espejo": {"scratch": "size__espejo__icnet__tXL__seed{k}", "ft_full": "ft__espejo__icnet__ft_full__seed{k}",
               "ft_frozen": "ft__espejo__icnet__ft_frozen__seed{k}", "joint": "joint__joint4__icnet__seed{k}"},
    "ns1": {"scratch": "ns1f__icnet__tXL__seed{k}", "ft_full": "ft__ns1f__icnet__ft_full__seed{k}",
            "ft_frozen": "ft__ns1f__icnet__ft_frozen__seed{k}", "joint": "joint__joint4__icnet__seed{k}"},
    "aa2": {"scratch": "benchmark:aa2__statenet__seed{k}", "ft_full": "ft__aa2__statenet__ft_full__seed{k}",
            "ft_frozen": "ft__aa2__statenet__ft_frozen__seed{k}", "joint": "finch__aa2aa4le__statenet__seed{k}"},
    "le": {"scratch": "finch__le32__statenet__seed{k}", "ft_full": "ft__le32__statenet__ft_full__seed{k}",
           "ft_frozen": "ft__le32__statenet__ft_frozen__seed{k}", "joint": "finch__aa2aa4le__statenet__seed{k}"},
}
E_FAILED_REF = {"nat4": "benchmark:nat4__icnet__seed{k}", "espejo": "benchmark:espejo__icnet__seed{k}",
                "ns1": "ns1f__icnet__tL__seed{k}"}     # the ferret from-scratch XL fits are checked (finch: none)


def panel_e(nr, meta) -> pd.DataFrame:
    rows = []
    for t, conds in E_CONDITIONS.items():
        for cond, pat in conds.items():
            ids = [pat.format(k=k) for k in runs.SPEC["seeds"]]
            fl = {i: False for i in ids}
            if cond == "scratch" and t in E_FAILED_REF:
                ref = [meta.get(E_FAILED_REF[t].format(k=k)) for k in runs.SPEC["seeds"]]
                fl = failed({i: meta.get(i) for i in ids}, ref)
            for k, i in zip(runs.SPEC["seeds"], ids):
                rows.append(dict(target=t, species="ferret" if t in SPECIES["ferret"] else "finch", condition=cond,
                                 seed=k, run=i, cc_norm=run_median(nr, i, t), best_val_cc=meta.get(i), failed=fl[i]))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, by: list) -> pd.DataFrame:
    ok = df[~df.get("failed", False).astype(bool)] if "failed" in df else df
    g = ok.groupby(by, sort=False).cc_norm
    return pd.DataFrame(dict(mean=g.mean(), sd=g.apply(lambda v: float(np.std(v))), n=g.count())).reset_index()


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--runs", default="runs/scaling")
    ap.add_argument("--benchmark", default="runs/benchmark")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--out", default="scaling/results")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    root = Path(a.runs)
    for rid in a.run_ids:
        score_run(rid, root, a.device)
        print(f"{rid}: scored", flush=True)
    if a.tables:
        from scaling import tables
        tables.build(root, Path(a.benchmark), Path(a.out))


if __name__ == "__main__":
    main()
