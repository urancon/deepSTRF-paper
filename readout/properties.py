"""Response properties measured on the recorded responses (10-ms bins, the joint grid).

rate       mean count over all the neuron's trials and bins, per second.
snr        Sahani & Linden (2003) signal power / noise power, per sound with >= 2 repeats, length-weighted over
           those sounds (deepSTRF's per-sound estimator); NaN without such a sound.
timescale  autocorrelation of the trial-mean PSTH (minus its mean, per sound), pooled over the sounds with >= 2
           repeats, lags 0-300 ms, normalised to lag 0. Lag 0 carries the trial noise, so the curve starts at its
           maximum among lags 10-40 ms; timescale = integral of the curve, divided by that maximum, up to its first
           zero crossing (ms).
events     broadband edges of a sound, on the cochleagram scaled per band to [0, 1] between the dataset's 1st and
           99th percentiles: an onset at t when at least a third of the bands are louder by >= 0.15 over [t, t + 50 ms)
           than over [t - 50 ms, t), at the local maximum (+-50 ms) of the band-mean rise, at most one per 100 ms;
           offsets alike with falls. Only isolated events count: no other event from 100 ms before to 80 ms after.
onoff      per neuron and event type: mean rate in [t + 10, t + 80) ms minus [t - 50, t), over the isolated events of
           the sounds the neuron heard, divided by its mean rate.
"""
from __future__ import annotations

import numpy as np
import torch

DT = 10.0
present = lambda r: tuple(r.shape) != (1, 1)        # noqa: E731


def _trials(r):
    r = np.asarray(r, dtype=np.float64)
    return r[~np.isnan(r).any(1)]


def rate(ds, scale=None, sounds=None) -> np.ndarray:
    """Hz; `scale` (N,) divides the responses first (Wingert: back to counts); `sounds` restricts the sounds."""
    N = ds.N_neurons
    cnt, nb = np.zeros(N), np.zeros(N)
    sc = np.ones(N) if scale is None else np.asarray(scale, dtype=np.float64)
    for s in (range(len(ds.responses)) if sounds is None else sounds):
        for n, r in enumerate(ds.responses[s]):
            if present(r):
                t = _trials(r) / sc[n]
                if len(t):
                    cnt[n] += t.mean(0).sum()
                    nb[n] += t.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nb > 0, cnt / nb / (DT / 1000), np.nan)


def snr(ds, chunk: int = 300) -> np.ndarray:
    from deepSTRF.metrics.performance import _per_stim_sp_np
    N = ds.N_neurons
    w, wsp, wnp = np.zeros(N), np.zeros(N), np.zeros(N)
    for rows in ds.responses:
        sh = [tuple(r.shape) for r in rows]
        if max((h[0] for h in sh if h != (1, 1)), default=1) < 2:
            continue
        for c0 in range(0, N, chunk):
            ns = range(c0, min(N, c0 + chunk))
            hs = [sh[n] for n in ns if sh[n] != (1, 1)]
            if not hs or max(h[0] for h in hs) < 2:
                continue
            x = torch.full((len(ns), max(h[0] for h in hs), max(h[1] for h in hs)), float("nan"))
            for j, n in enumerate(ns):
                if sh[n] != (1, 1):
                    x[j, :sh[n][0], :sh[n][1]] = rows[n]
            sp, np_, tv = (v.numpy().astype(np.float64) for v in _per_stim_sp_np(x, ~torch.isnan(x)))
            m = tv > 0
            sl = slice(c0, c0 + len(ns))
            w[sl] += tv
            wsp[sl] += np.where(m, tv * np.nan_to_num(sp), 0.0)
            wnp[sl] += np.where(m, tv * np.nan_to_num(np_), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 0, (wsp / w) / np.maximum(wnp / w, 1e-12), np.nan)


def acf(trials_per_sound: list, max_lag: int = 30) -> np.ndarray:
    """Normalised ACF of the trial-mean PSTH pooled over sounds; each item (R, T) with R >= 2."""
    num, den = np.zeros(max_lag + 1), 0
    for r in trials_per_sound:
        x = r.mean(0)
        x = x - x.mean()
        T = len(x)
        num += np.array([(x[:T - k] * x[k:]).sum() for k in range(max_lag + 1)])
        den += T
    return num / num[0] if den and num[0] > 0 else np.full(max_lag + 1, np.nan)


def timescale_int(a: np.ndarray) -> float:
    if not np.isfinite(a).all():
        return np.nan
    k0 = 1 + int(np.argmax(a[1:5]))
    y = a[k0:]
    if y[0] <= 0:
        return np.nan
    z = np.where(y <= 0)[0]
    return DT * (y[:z[0]].sum() if len(z) else y.sum()) / y[0]


def timescale(ds, sounds=None, crop=None) -> np.ndarray:
    """Per neuron; `sounds` restricts the sounds (Wingert: its 6 high-repeat sounds), `crop` their bins."""
    out = np.full(ds.N_neurons, np.nan)
    sounds = range(len(ds.responses)) if sounds is None else sounds
    for n in range(ds.N_neurons):
        items = []
        for s in sounds:
            r = ds.responses[s][n]
            if present(r):
                t = _trials(r)[:, :crop]
                if t.shape[0] >= 2:
                    items.append(t)
        if items:
            out[n] = timescale_int(acf(items))
    return out


# ------------------------------------------------------------------------------ onsets and offsets
A_BINS, B_BINS, THR, FRAC = 5, 5, 0.15, 1 / 3
RESP = (1, 8)                       # [10, 80) ms after the event
PRE = 5                             # [-50, 0) ms


def scale_bands(specs: list) -> list:
    allz = np.concatenate(specs, 1)
    lo, hi = np.percentile(allz, [1, 99], axis=1)
    return [np.clip((x - lo[:, None]) / np.maximum(hi - lo, 1e-9)[:, None], 0, 1) for x in specs]


def events(z: np.ndarray) -> list:
    """[(bin, 'on' | 'off')] broadband edges of one scaled cochleagram (32, T)."""
    F, T = z.shape
    c = np.cumsum(np.c_[np.zeros(F), z], 1)

    def win(a, b):
        a, b = np.clip(a, 0, T), np.clip(b, 0, T)
        return (c[:, b] - c[:, a]) / np.maximum(b - a, 1)

    t = np.arange(T)
    ok = (t >= B_BINS) & (t + B_BINS <= T)
    rise = win(t, t + A_BINS) - win(t - B_BINS, t)
    fall = win(t - A_BINS, t) - win(t, t + B_BINS)
    out = []
    for kind, d in (("on", rise), ("off", fall)):
        m = d.mean(0)
        broad = (d >= THR).mean(0) >= FRAC
        cand = [i for i in np.where(ok & broad)[0] if m[i] == m[max(0, i - 5):i + 6].max()]
        keep = []
        for i in sorted(cand, key=lambda i: -m[i]):
            if all(abs(i - j) >= 10 for j in keep):
                keep.append(i)
        out += [(int(i), kind) for i in sorted(keep)]
    return sorted(out)


def isolated(raw: list) -> list:
    """Events (sound, bin, type) with no other event of the same sound in [-100, +80) ms."""
    by = {}
    for s, i, _ in raw:
        by.setdefault(s, []).append(i)
    return [(s, i, k) for s, i, k in raw if not any(j != i and -10 <= j - i < RESP[1] for j in by[s])]


def onoff(ds, events_iso: list, scale=None) -> dict:
    """on_n / off_n per neuron (module docstring)."""
    N = ds.N_neurons
    sc = np.ones(N) if scale is None else np.asarray(scale, dtype=np.float64)
    by = {}
    for s, i, k in events_iso:
        by.setdefault(int(s), []).append((int(i), k))
    resp = {k: [[] for _ in range(N)] for k in ("on", "off")}
    cnt, nb = np.zeros(N), np.zeros(N)
    for s, rows in enumerate(ds.responses):
        es = by.get(s, [])
        for n, r in enumerate(rows):
            if not present(r):
                continue
            t = _trials(r)
            if not len(t):
                continue
            p = t.mean(0) / sc[n]
            T = len(p)
            cnt[n] += p.sum()
            nb[n] += T
            p = p / (DT / 1000)
            for i, k in es:
                if i - PRE >= 0 and i + RESP[1] <= T:
                    resp[k][n].append(p[i + RESP[0]:i + RESP[1]].mean() - p[i - PRE:i].mean())
    rt = cnt / np.maximum(nb, 1) / (DT / 1000)
    out = {}
    for k in ("on", "off"):
        m = np.array([np.mean(v) if len(v) else np.nan for v in resp[k]])
        out[f"{k}_n"] = m / np.maximum(rt, 1e-3)
    return out
