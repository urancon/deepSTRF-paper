"""Spectro-temporal receptive fields estimated from the recorded responses (ridge), and their lobes.

Input: Wingert 2026's released front end, recomputed from the waveforms the joint model reads (all four datasets):
32 gammatone filters (Slaney's ERB filter bank, centre frequencies ERB-spaced from 0.2 to 17.7 kHz), RMS over 10-ms
frames, square root; then, with ONE scale per dataset, log(10 x / max + 1).
Ridge: the trial-mean response in 10-ms bins on 25 causal lags (0-240 ms) x 32 bands + an unpenalised intercept;
penalty = GRID x the mean diagonal of X'X, chosen per neuron by validation R^2. Sounds as in the joint split (test
fixed); three validation draws (draw 0 = the joint split's; draws 1, 2 = random.Random(draw) samples of the same size
from train + val; Wingert: within each group of neurons that heard the same sounds, 10 % of the group's sounds with
random.Random(1000 + draw)); a neuron whose validation R^2 is undefined takes its group's median penalty. The three
STRFs are averaged; test R^2 and Pearson r of the averaged STRF on the test sounds.
Lobes: the bins of C = STRF - its mean with |C| >= 3 x the std of C's bins. BF and latency = |C|-weighted centre of
mass of the lobe bins (BF on log frequency); balance = (E - S) / (E + S), E / S = summed |C| of the positive /
negative lobe bins. No lobe bin: no BF, latency or balance (NaN).
"""
from __future__ import annotations

import random

import numpy as np

FS, HOP, F, K = 44100, 441, 32, 25
GRID = 10.0 ** np.arange(-5, 4.01, 0.5)
DRAWS = (0, 1, 2)


def cfs() -> np.ndarray:
    from gammatone.filters import erb_space
    return erb_space(200.0, 20000.0, F)[::-1].copy()            # low to high


def cochleagram(wav: np.ndarray) -> np.ndarray:
    """(32, T) square root of the 10-ms RMS of 32 ERB gammatone channels (Wingert's front end)."""
    from gammatone.filters import erb_filterbank, make_erb_filters
    y = erb_filterbank(np.asarray(wav, dtype=np.float64), make_erb_filters(FS, cfs()))
    T = len(wav) // HOP
    return np.sqrt(np.sqrt((y[:, :T * HOP] ** 2).reshape(F, T, HOP).mean(-1)))


def compress(G: list) -> list:
    """One scale per dataset: log(10 x / max + 1)."""
    mx = max(float(g.max()) for g in G)
    return [np.log(10 * g / mx + 1) for g in G]


def _design(x):
    T = x.shape[1]
    L = np.zeros((T, F * K + 1))
    L[:, -1] = 1
    for k in range(K):
        L[k:, k * F:(k + 1) * F] = x[:, :T - k].T
    return L


present = lambda r: tuple(r.shape) != (1, 1)            # noqa: E731


def ridge(X: list, Y: list, train: list, val: list, test: list, n_neurons: int, per_group_val: bool = False) -> dict:
    """X: per sound (32, T) input; Y: per sound, per neuron, (R, T) responses (or a (1, 1) placeholder).
    Returns strf (N, 32, 25), b0 (N,), test_r2 (N,), test_cc (N,)."""
    N, S, P = n_neurons, len(X), F * K + 1
    pool = sorted(list(train) + list(val))
    draws = []
    for d in DRAWS:
        va = sorted(val) if d == 0 else sorted(random.Random(d).sample(pool, len(val)))
        draws.append(([i for i in pool if i not in set(va)], va))
    avail = np.array([[present(Y[s][n]) for s in range(S)] for n in range(N)])
    groups = {}
    for n in range(N):
        groups.setdefault(avail[n].tobytes(), []).append(n)
    strf = np.zeros((len(DRAWS), N, F, K))
    b0 = np.zeros((len(DRAWS), N))
    tr2, tcc = np.full(N, np.nan), np.full(N, np.nan)
    pen = np.ones(P)
    pen[-1] = 0
    for idx in groups.values():
        heard = set(np.where(avail[idx[0]])[0].tolist())
        splits = draws
        if per_group_val:
            gp = sorted(set(pool) & heard)
            nv = max(1, round(0.10 * len(gp)))
            splits = []
            for d in DRAWS:
                va = sorted(random.Random(1000 + d).sample(gp, nv))
                splits.append(([i for i in gp if i not in set(va)], va))
        stats = {}
        for s in heard:
            L = _design(X[s])
            R = np.stack([np.nanmean(np.asarray(Y[s][n], dtype=np.float64), 0) for n in idx])
            T = min(L.shape[0], R.shape[1])
            L, R = L[:T], R[:, :T]
            ok = np.isfinite(R).all(0)
            L, R = L[ok], R[:, ok]
            stats[s] = (L.T @ L, R @ L, (R ** 2).sum(1), R.sum(1), len(L))
        agg = lambda items: [sum(stats[s][j] for s in items if s in stats) for j in range(5)]  # noqa: E731
        Ws = []
        for si, (tr, va) in enumerate(splits):
            A, B, _, _, _ = agg(tr)
            Av, Bv, yy, ys, nv = agg(va)
            if np.isscalar(A):
                continue
            scale = np.mean(np.diag(A)[:-1])
            sc = np.full((len(GRID), len(idx)), -np.inf)
            Wg = []
            for gi, lam in enumerate(GRID):
                W = np.linalg.solve(A + lam * scale * np.diag(pen), B.T).T
                Wg.append(W)
                if not np.isscalar(Av) and nv > 0:
                    sse = yy - 2 * (W * Bv).sum(1) + np.einsum("np,pq,nq->n", W, Av, W)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sc[gi] = 1 - sse / (yy - ys ** 2 / nv)
            sc[~np.isfinite(sc)] = -np.inf
            und = ~np.isfinite(sc).any(0)
            best = sc.argmax(0)
            if und.any() and (~und).any():
                best[und] = int(np.round(np.median(best[~und])))
            W = np.stack([Wg[best[j]][j] for j in range(len(idx))])
            strf[si, idx] = W[:, :-1].reshape(len(idx), K, F).transpose(0, 2, 1)
            b0[si, idx] = W[:, -1]
            Ws.append(W)
        if not Ws:
            continue
        Wm = np.mean(Ws, 0)
        At, Bt, yy, ys, nt = agg(test)
        if not np.isscalar(At) and nt > 0:
            sse = yy - 2 * (Wm * Bt).sum(1) + np.einsum("np,pq,nq->n", Wm, At, Wm)
            tr2[idx] = 1 - sse / (yy - ys ** 2 / nt)
            mp = Wm @ At[-1]                         # sum of the predictions (last row of X'X = column sums)
            ppp = np.einsum("np,pq,nq->n", Wm, At, Wm)
            cov = (Wm * Bt).sum(1) - mp * ys / nt
            tcc[idx] = cov / np.sqrt((ppp - mp ** 2 / nt) * (yy - ys ** 2 / nt))
    return dict(strf=strf.mean(0), b0=b0.mean(0), test_r2=tr2, test_cc=tcc)


def lobes(S: np.ndarray, cf: np.ndarray, k: float = 3.0) -> dict:
    """BF (Hz), latency (ms) and excitation / suppression balance of STRFs S (N, 32, 25); NaN without a lobe."""
    S = np.asarray(S, dtype=np.float64)
    lag = np.arange(S.shape[2]) * 10.0
    C = S - S.mean((1, 2), keepdims=True)
    A = np.abs(C)
    keep = A >= k * C.std((1, 2))[:, None, None]
    W = np.where(keep, A, 0)
    tot = W.sum((1, 2))
    has = tot > 0
    E = np.where(keep & (C > 0), C, 0).sum((1, 2))
    Sup = np.where(keep & (C < 0), -C, 0).sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        bf = np.exp((W.sum(2) * np.log(cf)).sum(1) / tot)
        lat = (W.sum(1) * lag).sum(1) / tot
        bal = (E - Sup) / (E + Sup)
    nan = np.full(len(S), np.nan)
    return dict(bf=np.where(has, bf, nan), lat=np.where(has, lat, nan), bal=np.where(has, bal, nan))
