"""Seed-mean predictions of the benchmark StateNets on probe sounds.

Each unit's five StateNets (runs/benchmark/<unit>__statenet__seed{k}, best-on-val weights) predict every
probe on Bagur's trial grid; the prediction kept is the mean over seeds, read on Bagur's window (last
bin before the onset .. first bin past 0.75 s). Units with 5-ms responses are first referred to their
pre-stimulus mean (t <= 0); imaging units are not. Imaging units are read on frames: bagur_2p through the
model's own frame pooling (the dataset's 31.7-ms frames, whose trial also starts 0.5 s before the onset);
gosselin_ac's frame pooling belongs to Gosselin's own trials (onset 0.2 s), so its 5-ms prediction is
averaged onto 43.5-ms frames of the probe trial instead.
Large probe sets are accumulated on disk: <cache>/X.npy (S, N, window) float32 + meta.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from rsa import frontend

UNITS = ("bagur_ephys", "bagur_2p", "gosselin_ephys", "gosselin_ac", "aa2")
IMAGING = ("bagur_2p", "gosselin_ac")
GOSSELIN_AC_FRAME_MS = 43.5
BATCH = 16
MAX_OUTPUT = 2 ** 24      # PyTorch's MPS backend returns wrong values for some batch elements of very large
                          # outputs (bagur_2p: 16 x 29319 x 298); cap batch x neurons x bins


def batch_size(N, T) -> int:
    return max(1, min(BATCH, MAX_OUTPUT // (N * T)))


def frames(unit, u):
    """(frame-averaging matrix or None, response times) of a unit on the probe trial."""
    if unit == "bagur_2p":
        return u.frame_pool.numpy(), np.asarray(u.dataset.twop_frame_times_s, dtype=np.float64)
    if unit == "gosselin_ac":
        from deepSTRF.datasets.audio import _trial_audio as ta
        T = int(frontend.N_BINS * frontend.DT // GOSSELIN_AC_FRAME_MS)
        W = ta.overlap_weights(frontend.N_BINS, frontend.DT, GOSSELIN_AC_FRAME_MS, T)
        return W, (np.arange(T) + 1) * GOSSELIN_AC_FRAME_MS / 1000 - frontend.ONSET_S
    return None, frontend.t5()


def finish(unit, P, t):
    """Seed-mean prediction (S, N, T) on times t -> (window (S, N, Tw), window times)."""
    if unit not in IMAGING:
        P = P - P[..., t <= 0].mean(-1, keepdims=True)
    a, b = frontend.window(t)
    return P[..., a:b + 1], t[a:b + 1]


def check_runs(unit, runs, seeds):
    """The seed runs exist and are full benchmark runs (no smoke, no epoch cap)."""
    for s in seeds:
        d = Path(runs) / f"{unit}__statenet__seed{s}"
        if not (d / "config.json").exists():
            raise SystemExit(f"{d}: no finished run (train it with python -m benchmark.train {d.name})")
        cfg = json.load(open(d / "config.json"))
        if cfg.get("smoke") or cfg.get("max_epochs") is not None:
            raise SystemExit(f"{d}: a smoke or capped run (smoke={cfg.get('smoke')}, "
                             f"max_epochs={cfg.get('max_epochs')}) cannot stand in for the benchmark model")


def _neurons(u):
    from common.score import snr
    ds, sel = u.dataset, u.dataset._selected()
    meta = [ds.nrn_meta[n] for n in sel]
    return dict(area=[str(m.get("area", "")) for m in meta],
                cell_id=[str(m.get("cell_id", m.get("uid", n))) for m, n in zip(meta, sel)],
                snr=[float(v) for v in snr(ds)[sel]])


def _predict(unit, u, inputs, runs, seeds, device, out_X):
    """Accumulate the seed mean of the frame-read predictions into out_X (S, N, T_frames)."""
    from common.train import load_trained, pick_device
    W, _ = frames(unit, u)
    Wt = torch.from_numpy(W.T).float() if unit == "gosselin_ac" else None
    dev = pick_device(device, "statenet")
    B = batch_size(u.N, inputs[0].shape[-1])
    for s in seeds:
        d = Path(runs) / f"{unit}__statenet__seed{s}"
        cfg = json.load(open(d / "config.json"))
        net = load_trained(cfg, torch.load(d / "best.pt", map_location="cpu"), u)
        if unit == "gosselin_ac":
            net = net.model                       # 5-ms prediction, pooled onto the probe trial's frames
        net.eval().to(dev)
        with torch.no_grad():
            for i in range(0, len(inputs), B):
                x = torch.cat([inputs[j] for j in range(i, min(i + B, len(inputs)))]).to(dev)
                p = net(x)[:, :, 0].float().cpu()
                if Wt is not None:
                    p = p[..., :Wt.shape[0]] @ Wt
                out_X[i:i + len(p)] += p.numpy() / len(seeds)


def _run(unit, u, names, inputs, runs, seeds, device, cache):
    _, t = frames(unit, u)
    shape = (len(names), u.N, len(t))
    if cache is not None and (Path(cache) / "meta.json").exists():
        (Path(cache) / "meta.json").unlink()      # written last: an interrupted run leaves no cache
    if cache is None:
        P = np.zeros(shape, np.float32)
    else:
        cache.mkdir(parents=True, exist_ok=True)
        P = np.lib.format.open_memmap(cache / "_P.npy", mode="w+", dtype=np.float32, shape=shape)
    _predict(unit, u, inputs, runs, seeds, device, P)
    a, b = frontend.window(t)
    tw = t[a:b + 1]
    if cache is None:
        X, _ = finish(unit, P.astype(np.float64), t)
        X = X.astype(np.float32)
    else:
        X = np.lib.format.open_memmap(cache / "X.npy", mode="w+", dtype=np.float32,
                                      shape=(len(names), u.N, len(tw)))
        for i in range(0, len(names), 256):
            X[i:i + 256] = finish(unit, np.asarray(P[i:i + 256], np.float64), t)[0]
        X.flush()
        del P
        (cache / "_P.npy").unlink()
    meta = dict(unit=unit, names=list(names), t=[float(v) for v in tw], runs=str(runs), seeds=list(seeds),
                ckpts=fingerprint(unit, runs, seeds), **_neurons(u))
    if cache is not None:
        W, t_all = frames(unit, u)
        if W is not None:                         # imaging units: the frames, for the sound controls
            np.save(cache / "frames.npy", W)
            meta["t_frames"] = [float(v) for v in t_all]
        (cache / "meta.json").write_text(json.dumps(meta))
        X = np.load(cache / "X.npy", mmap_mode="r")
    return dict(meta, X=X, t=np.asarray(meta["t"]))


def load(cache) -> dict:
    meta = json.loads((Path(cache) / "meta.json").read_text())
    return dict(meta, X=np.load(Path(cache) / "X.npy", mmap_mode="r"), t=np.asarray(meta["t"]))


def cached_frames(cache):
    """(W, frame times) stored with an imaging unit's predictions, or None."""
    cache = Path(cache)
    if not (cache / "frames.npy").exists():
        return None
    return np.load(cache / "frames.npy"), np.asarray(json.loads((cache / "meta.json").read_text())["t_frames"])


def fingerprint(unit, runs, seeds) -> list:
    """Size and modification time of each seed's weights: a retrained run invalidates the cache."""
    out = []
    for s in seeds:
        st = (Path(runs) / f"{unit}__statenet__seed{s}" / "best.pt").stat()
        out.append([st.st_size, st.st_mtime_ns])
    return out


def _cached(unit, cache, runs, seeds, names):
    """A finished cache for the same weights and the same probes, or None."""
    if cache is None or not (Path(cache) / "meta.json").exists():
        return None
    m = json.loads((Path(cache) / "meta.json").read_text())
    try:
        same = (m["runs"] == str(runs) and m["seeds"] == seeds and m["names"] == list(names)
                and m.get("ckpts") == fingerprint(unit, runs, seeds))
    except FileNotFoundError:
        return None
    return load(cache) if same else None


def seed_mean(unit, probe_dir, runs="runs/benchmark", seeds=range(5), device="auto", cache=None) -> dict:
    """Seed-mean prediction of a unit on a probe folder (<name>.npy in Pa + meta.json with fs and
    sounds[].name): dict(names, area, cell_id, snr, t, X (S, N, window)). With a cache folder, a finished
    result there for the same runs and seeds is reused."""
    from common import data
    seeds = list(seeds)
    cache = None if cache is None else Path(cache)
    check_runs(unit, runs, seeds)
    probe_dir = Path(probe_dir)
    pm = json.loads((probe_dir / "meta.json").read_text())
    names, fs = [s["name"] for s in pm["sounds"]], int(pm["fs"])
    hit = _cached(unit, cache, runs, seeds, names)
    if hit is not None:
        return hit
    u = data.build(unit, 0)
    inputs = [frontend.model_input(u, frontend.trial(np.load(probe_dir / f"{n}.npy").astype(np.float64), fs), fs)
              for n in names]
    return _run(unit, u, names, inputs, runs, seeds, device, cache)


def seed_mean_dataset(unit, names, runs="runs/benchmark", seeds=range(5), device="auto", cache=None) -> dict:
    """The same on the unit's own stimuli, by name (their inputs are already on Bagur's trial grid)."""
    from common import data
    seeds = list(seeds)
    cache = None if cache is None else Path(cache)
    check_runs(unit, runs, seeds)
    hit = _cached(unit, cache, runs, seeds, names)
    if hit is not None:
        return hit
    u = data.build(unit, 0)
    idx = {str(m["name"]): i for i, m in enumerate(u.dataset.stim_meta)}
    missing = [n for n in names if n not in idx]
    if missing:
        raise KeyError(f"{unit} has no stimuli named {missing}")
    inputs = [u.dataset.stims[idx[n]][None].float() for n in names]
    return _run(unit, u, names, inputs, runs, seeds, device, cache)
