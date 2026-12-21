"""Readout vectors, test scores and labels of the joint model's neurons.

The joint ICNet predicts neuron n as softplus(w_n . h_t + b_n): h_t is the 256-d output of the shared core, w_n the
neuron's readout vector, b_n its bias. Neurons are in the run's order (NAT4, Espejo, NS1, Wingert).
Labels never seen in training: Wingert (cell_list.csv of its release) spike width `sw` (narrow = sw < 0.35 ms),
depth (um from the L3/4 border, + deeper), area (A1 / PEG), isolation `iso` (single unit = iso >= 50); NS1 depth
from the surface (`depth_um`, negative = unknown) and `single_t` (Yes / No / Maybe); NAT4 area (A1 / PEG).
Recording site and animal: NS1 cell ids are animal/site/...; Wingert sites from cell_list; NAT4 and Espejo cell ids
start with the site (before the first '-'), whose first three letters name the animal.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from common import data, models
from common.score import finalize
from deepSTRF.metrics.streaming import StreamingCorrcoef
from deepSTRF.utils import neural_collate

NARROW_MS = 0.35
SINGLE_ISO = 50.0


def load_model(run_dir) -> torch.nn.Module:
    cfg = json.load(open(Path(run_dir) / "config.json"))
    m = models.build(cfg["model"], cfg["tier"], 0, cfg["N"], cfg["dt_ms"], signed=False, audio_fs=cfg["audio_fs"])
    m.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return m.eval()


def readouts(run_dir):
    """(W (N, 256), b (N,)) of a joint ICNet run."""
    sd = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
    return sd["decoder.weight"].numpy().astype(np.float64), sd["decoder.bias"].numpy().astype(np.float64)


@torch.no_grad()
def scores(run_dir, j, device: str = "cpu") -> pd.DataFrame:
    """Test raw cc and Schoppe cc_norm per neuron, each dataset on its own test sounds (cohort and fallbacks as
    the benchmark's common/score.py)."""
    m = load_model(run_dir).to(device)
    rows = []
    for d, idx in j.test.items():
        sl = j.slices[d]
        raw_m, sch_m = StreamingCorrcoef(), StreamingCorrcoef("schoppe")
        n = s1 = s2 = 0
        for b in DataLoader(Subset(j.dataset, idx), batch_size=1, collate_fn=neural_collate):
            r = b["responses"][:, sl]
            p = m(b["stims"].to(device)).cpu()[:, sl]
            raw_m.update(p, r)
            sch_m.update(p, r)
            psth = torch.nanmean(r, dim=2, keepdim=True).double()
            x = torch.nan_to_num(psth, nan=0.0)
            n = n + (~psth.isnan()).sum((0, 2, 3)).double()
            s1, s2 = s1 + x.sum((0, 2, 3)), s2 + (x * x).sum((0, 2, 3))
        mean = s1 / n.clamp(min=1)
        coh = (n >= 2) & (s2 / n.clamp(min=1) - mean ** 2 > 1e-8)
        raw, cn = finalize(raw_m.compute(), sch_m.compute(), coh)
        meta = j.dataset.nrn_meta[sl]
        rows += [dict(dataset=d, cell_id=str(mm.get("cell_id")), area=str(mm.get("area", "") or ""),
                      raw_cc=float(raw[i]), cc_norm=float(cn[i]), cohort=bool(coh[i])) for i, mm in enumerate(meta)]
    return pd.DataFrame(rows)


def cell_list() -> pd.DataFrame:
    """Wingert 2026's cell_list.csv (data_paths.json key "wingert", else the deepSTRF cache)."""
    root = data.data_paths().get("wingert")
    if root is None:
        from deepSTRF.utils.data_download import default_cache_dir
        root = default_cache_dir("Wingert2026")
    return pd.read_csv(Path(root) / "cell_list.csv")


def _site_animal(dataset: str, cid: str):
    if dataset == "ns1":
        a, s = cid.split("/")[:2]
        return s, a
    return cid.split("-")[0], cid[:3]


def add_labels(base: pd.DataFrame, cells: pd.DataFrame, ns1_meta: list) -> pd.DataFrame:
    """Join the labels onto a table with columns dataset, cell_id, area (joined on cell_id, never on order)."""
    t = base.copy()
    sa = [_site_animal(d, c) for d, c in zip(t.dataset, t.cell_id)]
    t["site"], t["animal"] = [s for s, _ in sa], [a for _, a in sa]
    for k in ("sw", "narrow", "depth", "iso", "single", "depth_um"):
        t[k] = np.nan
    t["single_t"] = ""
    w = t.dataset == "wingert"
    cl = cells.set_index("cellid")
    missing = sorted(set(t.cell_id[w]) - set(cl.index))
    if missing:
        raise KeyError(f"Wingert neurons missing from cell_list.csv: {missing[:5]}")
    c = cl.loc[t.cell_id[w]]
    t.loc[w, "site"] = c.siteid.to_numpy().astype(str)
    t.loc[w, "area"] = c.area.to_numpy().astype(str)
    t.loc[w, "sw"] = c.sw.to_numpy(float)
    t.loc[w, "narrow"] = np.where(np.isfinite(c.sw.to_numpy(float)), (c.sw.to_numpy(float) < NARROW_MS) * 1.0, np.nan)
    t.loc[w, "depth"] = c.depth.to_numpy(float)
    iso = c.iso.to_numpy(float)
    t.loc[w, "iso"] = iso
    t.loc[w, "single"] = np.where(np.isfinite(iso), (iso >= SINGLE_ISO) * 1.0, np.nan)
    m1 = {r["cell_id"]: r for r in ns1_meta}
    i1 = np.where(t.dataset == "ns1")[0]
    missing = sorted(set(t.cell_id.iloc[i1]) - set(m1))
    if missing:
        raise KeyError(f"NS1 neurons missing from its metadata: {missing[:5]}")
    dep = np.array([float(m1[c]["depth_um"]) for c in t.cell_id.iloc[i1]])
    t.loc[t.index[i1], "depth_um"] = np.where(dep >= 0, dep, np.nan)
    t.loc[t.index[i1], "single_t"] = [str(m1[c]["single_t"]) for c in t.cell_id.iloc[i1]]
    return t


def table(run_dir, j, device: str = "cpu") -> pd.DataFrame:
    """One row per neuron: dataset, cell_id, site, animal, area, test scores, labels, readout bias."""
    t = scores(run_dir, j, device)
    ns1 = j.dataset.nrn_meta[j.slices["ns1"]] if "ns1" in j.slices else []
    t = add_labels(t, cell_list(), ns1)
    t["bias"] = readouts(run_dir)[1]
    return t
