"""Turn the joint run into the readout figure's tables.

  python -m readout.evaluate [RUN_DIR] [--out readout/results] [--cache runs/readout/cache] [--device cpu]

RUN_DIR defaults to runs/benchmark/joint4__icnet__seed0 (smoke and capped runs are refused). The --cache files record the sounds, neurons, data folder and code version (SCHEMA) they were made for, and are recomputed when any differs. Steps, about an hour on a
laptop CPU (most of it the Wingert cochleagrams, cached in --cache), ~25 GB of memory at peak:
  1. test scores, labels and readouts of every neuron (readout/neurons.py);
  2. the 32-band cochleagrams of every sound the model reads (readout/strf.py), cached;
  3. per dataset, from the recorded responses: rate, SNR, timescale, onset / offset responses, ridge STRF and its
     BF / latency / balance (readout/properties.py, readout/strf.py);
  4. the UMAP map, the label decoding (readout/decode.py) and the numbers quoted in the text.
Outputs in --out: neurons.csv.gz (one row per neuron, run order), icon_strfs.json (the 17 icon STRFs), decode.json,
text_numbers.json.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import data, joint
from readout import decode, map as rmap, neurons, properties, recordings, strf

ICONS = Path(__file__).with_name("icons.json")
DSETS = ("nat4", "espejo", "ns1", "wingert")


SCHEMA = "readout-props-1"          # bump when properties.py / strf.py / recordings.py change what they compute


def cached(f: Path, meta: dict, compute) -> dict:
    """Load f if it was made for the same `meta` (sound keys, cell ids, data folder, SCHEMA), else compute and save."""
    tag = json.dumps(dict(meta, schema=SCHEMA), sort_keys=True, default=str)
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if "_meta" in z and str(z["_meta"]) == tag:
            return {k: z[k] for k in z.files if k != "_meta"}
        print(f"  {f.name}: made for other sounds, neurons, data or code; recomputing", flush=True)
    out = compute()
    np.savez(f, _meta=np.array(tag), **out)
    return out


def check_run(run_dir):
    cfg = json.load(open(Path(run_dir) / "config.json"))
    if cfg.get("smoke") or cfg.get("max_epochs") is not None:
        raise SystemExit(f"{run_dir}: a smoke or capped run (smoke={cfg.get('smoke')}, "
                         f"max_epochs={cfg.get('max_epochs')}) cannot stand in for the joint model")
    return cfg


def cochleagrams(j, cache: Path) -> dict:
    """{dataset: list of compressed (32, T) cochleagrams of its sounds, in its stimulus order}."""
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for d in DSETS:
        def make(d=d):
            G = [strf.cochleagram(j.dataset.stims[i][0].numpy()).astype(np.float32) for i in j.sounds[d]]
            arr = np.empty(len(G), object)
            arr[:] = G
            return {"G": arr}
        keys = [joint.key(j.dataset.stim_meta[i]["name"]) for i in j.sounds[d]]
        G = list(cached(cache / f"gt32_{d}.npz", dict(keys=keys, data=data.data_paths().get(d)), make)["G"])
        assert len(G) == len(keys)
        out[d] = strf.compress(G)
        print(f"  cochleagrams {d}: {len(G)}", flush=True)
    return out


def dataset_properties(d, specs, test_idx, keys, cell_ids) -> dict:
    """Properties of one dataset's neurons from its recordings."""
    rec = recordings.load(d)
    assert [joint.key(m["name"]) for m in rec.stim_meta] == keys, f"{d}: stimulus order differs from the model's"
    assert [str(m.get("cell_id")) for m in rec.nrn_meta] == cell_ids, f"{d}: neuron order differs from the model's"
    scale = recordings.wingert_counts(rec) if d == "wingert" else None
    # Wingert: rate on its estimation sounds, as the paper (the 6 test sequences left out)
    est = [s for s in range(len(rec.responses)) if s not in set(test_idx)] if d == "wingert" else None
    out = dict(rate=properties.rate(rec, scale, sounds=est), snr=properties.snr(rec))
    if d == "wingert":                           # its 6 high-repeat sounds, cropped to the shortest
        crop = min(rec.responses[s][next(n for n in range(rec.N_neurons) if joint.present(rec.responses[s][n]))]
                   .shape[-1] for s in test_idx)
        out["timescale"] = properties.timescale(rec, sounds=test_idx, crop=crop)
    else:
        out["timescale"] = properties.timescale(rec)
    z = properties.scale_bands(specs)
    raw = [(s, i, k) for s, x in enumerate(z) for i, k in properties.events(x)]
    out.update(properties.onoff(rec, properties.isolated(raw), scale))
    if d == "ns1":                              # the STRF reads the responses the model was trained on
        del rec
        rec = recordings.load(d, smoothed=True)
    tr, va, te = joint.split("joint4", {d: rec})[d]
    r = strf.ridge(specs, rec.responses, tr, va, te, rec.N_neurons, per_group_val=(d == "wingert"))
    out.update(strf=r["strf"], strf_test_r2=r["test_r2"], strf_test_cc=r["test_cc"])
    del rec
    gc.collect()
    print(f"  properties {d}: done", flush=True)
    return out


def text_numbers(t: pd.DataFrame, Y, W, strfs, nar: dict) -> dict:
    ds = t.dataset.to_numpy()
    w = ds == "wingert"
    sm = lambda v: round(rmap.smoothness(Y, v, w), 3)        # noqa: E731
    med = lambda col, f=lambda x: x: {d: round(float(f(np.nanmedian(t[col][ds == d]))), 3) for d in DSETS}  # noqa
    has = np.isfinite(t.bal.to_numpy())
    rs = lambda a, b: round(float(spearmanr(a, b, nan_policy="omit").statistic), 3)              # noqa: E731
    on, off = t.on_n.to_numpy(), t.off_n.to_numpy()
    share = lambda lab, m: [round(x, 3) for x in rmap.label_share(Y, t[lab].to_numpy(), m)]      # noqa: E731
    return {
        "own_share_15nn": rmap.own_share(W, ds),
        "strf_neighbours": rmap.strf_neighbours(W, strfs, ds, t.site.to_numpy()),
        "strf_test_cc_median": med("strf_test_cc"),
        "smoothness_wingert": {"rate": sm(t.rate), "bf_log": sm(np.log(t.bf)), "latency": sm(t.lat),
                               "balance": sm(t.bal), "timescale_log": sm(np.log(t.timescale)), "onset": sm(on),
                               "offset": sm(off), "snr_log": sm(np.log(np.clip(t.snr, 0.01, None))), "bias": sm(t.bias), "cc_norm": sm(t.cc_norm)},
        "bf_vs_rate_all": rs(t.bf, t.rate), "onset_vs_offset_all": rs(on, off),
        "onoff_beyond_2_pct": round(100 * float(np.nanmean(np.abs(np.r_[on, off]) > 2)), 1),
        "bias_vs_log_rate_all": rs(t.bias, np.log(t.rate)), "snr_vs_cc_norm_all": rs(t.snr, t.cc_norm),
        "median_rate_hz": med("rate"), "median_bf_khz": med("bf", lambda x: x / 1e3),
        "median_timescale_ms": med("timescale"),
        "negative_balance_pct": {d: round(100 * float(np.mean(t.bal[(ds == d) & has] < 0)), 1) for d in DSETS},
        "no_lobe_pct": round(100 * float(np.mean(~has)), 1),
        "area_neighbour_share": {"wingert": share("area", w), "nat4": share("area", ds == "nat4")},
        "single_neighbour_share": {"wingert": share("single", w & np.isfinite(t.single)),
                                   "ns1": share("single_t", ds == "ns1")},
        "narrow_inference": nar,
    }


def write_tables(out, t, Y, strfs, icon_ids, cfs, dec, numbers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = t.copy()
    t["map_x"], t["map_y"] = np.asarray(Y)[:, 0], np.asarray(Y)[:, 1]
    t.to_csv(out / "neurons.csv.gz", index=False, float_format="%.6g")
    pos = {c: i for i, c in enumerate(t.cell_id)}
    icons = {c: np.round(np.asarray(strfs[pos[c]], dtype=np.float64), 4).tolist() for c in icon_ids}
    json.dump(dict(cfs_hz=[float(f) for f in cfs], lags_ms=list(range(0, 250, 10)), strf=icons),
              open(out / "icon_strfs.json", "w"))
    json.dump(dec, open(out / "decode.json", "w"), indent=1)
    json.dump(numbers, open(out / "text_numbers.json", "w"), indent=1)


def evaluate(run_dir, out, cache, device="cpu"):
    check_run(run_dir)
    j = joint.build("joint4", 0)
    t = neurons.table(run_dir, j, device)
    print(f"scores and labels: {len(t)} neurons", flush=True)
    keys = {d: [joint.key(j.dataset.stim_meta[i]["name"]) for i in j.sounds[d]] for d in DSETS}
    test = {d: [i - j.sounds[d][0] for i in j.test[d]] for d in DSETS}
    specs = cochleagrams(j, Path(cache))
    del j
    gc.collect()
    props = {}
    for d in DSETS:
        cells = list(t.cell_id[t.dataset == d])
        props[d] = cached(Path(cache) / f"props_{d}.npz", dict(keys=keys[d], cells=cells, data=data.data_paths().get(d)),
                          lambda d=d, cells=cells: dataset_properties(d, specs[d], test[d], keys[d], cells))
    for k in ("rate", "snr", "timescale", "on_n", "off_n", "strf_test_r2", "strf_test_cc"):
        t[k] = np.concatenate([props[d][k] for d in DSETS])
    strfs = np.concatenate([props[d]["strf"] for d in DSETS])
    cfs = strf.cfs()
    lo = strf.lobes(strfs, cfs)
    t["bf"], t["lat"], t["bal"] = lo["bf"], lo["lat"], lo["bal"]
    W, _ = neurons.readouts(run_dir)
    Y = rmap.umap(W)
    print("map done", flush=True)
    dec = decode.run(W, t, t.rate.to_numpy(), t.snr.to_numpy())
    nar = decode.narrow_inference(W, t)
    print("decoding done", flush=True)
    numbers = text_numbers(t, Y, W, strfs, nar)
    write_tables(out, t, Y, strfs, json.load(open(ICONS))["cell_ids"], cfs, dec, numbers)
    print(f"wrote {out}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default="runs/benchmark/joint4__icnet__seed0")
    ap.add_argument("--out", default="readout/results")
    ap.add_argument("--cache", default="runs/readout/cache")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    evaluate(a.run_dir, a.out, a.cache, a.device)


if __name__ == "__main__":
    main()
