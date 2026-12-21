"""The readout map and the quantities read from it.

Map: UMAP (McInnes et al. 2018) of the readout vectors with the cosine distance (unit-norm rows, the bias left out),
15 neighbours, minimum distance 0.3, random_state 0 (umap-learn 0.5.12, pynndescent 0.7.0: the map is
reproducible only with these versions).
Smoothness of a property: Spearman correlation between each neuron's value and the mean value of its 15 nearest
neighbours on the map (neurons without a value dropped first), within a set of neurons (Wingert in the paper).
Own-dataset share: the share of a neuron's 15 nearest neighbours in the readout space (cosine) from its own dataset,
against that dataset's share of the other neurons.
STRF neighbours: mean Pearson r between a neuron's STRF and those of its 15 nearest readout neighbours from other
recording sites (or other datasets), against the same number of random neurons from the neighbours' datasets.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

K = 15


def unit(W):
    W = np.asarray(W, dtype=np.float64)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def distances(W) -> np.ndarray:
    """Cosine distances in float32, as the paper's map was computed (UMAP is sensitive to the rounding)."""
    W = np.asarray(W, dtype=np.float32)
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    D = np.clip(1 - Wn @ Wn.T, 0, None)
    np.fill_diagonal(D, 0)
    return D


def umap(W) -> np.ndarray:
    import umap as umap_learn
    D = distances(W)
    return umap_learn.UMAP(n_neighbors=K, min_dist=0.3, metric="precomputed", random_state=0).fit_transform(D)


def _map_neighbours(Q, k=K):
    D = ((Q[:, None] - Q[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, 1)[:, :k]


def smoothness(Y, v, mask) -> float:
    v = np.asarray(v, dtype=np.float64)
    idx = np.where(np.asarray(mask) & np.isfinite(v))[0]
    nn = _map_neighbours(np.asarray(Y)[idx])
    return float(spearmanr(v[idx], v[idx][nn].mean(1)).statistic)


def label_share(Y, labels, mask, k=K):
    """(share of a neuron's k map neighbours with its label, chance = sum of squared label shares)."""
    idx = np.where(np.asarray(mask))[0]
    lab = np.asarray(labels)[idx]
    nn = _map_neighbours(np.asarray(Y)[idx], k)
    share = float((lab[nn] == lab[:, None]).mean())
    _, c = np.unique(lab, return_counts=True)
    return share, float(((c / c.sum()) ** 2).sum())


def own_share(W, ds, k=K) -> dict:
    Wn = unit(W)
    C = Wn @ Wn.T
    np.fill_diagonal(C, -np.inf)
    nn = np.argsort(-C, axis=1)[:, :k]
    ds = np.asarray(ds)
    return {d: [float((ds[nn[ds == d]] == d).mean()), float(((ds == d).sum() - 1) / (len(ds) - 1))]
            for d in np.unique(ds)}


def strf_neighbours(W, strfs, ds, site, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ds, site = np.asarray(ds).astype(str), np.asarray(site).astype(str)
    Wn = unit(W)
    C = Wn @ Wn.T
    np.fill_diagonal(C, -np.inf)
    F = np.asarray(strfs, dtype=np.float64).reshape(len(ds), -1)
    F = F - F.mean(1, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
    R = F @ F.T
    out = {}
    for name, allowed in (("other_site", lambda i: site != site[i]), ("other_dataset", lambda i: ds != ds[i])):
        nb, rnd = np.full(len(ds), np.nan), np.full(len(ds), np.nan)
        for i in range(len(ds)):
            m = allowed(i)
            m[i] = False
            idx = np.where(m)[0]
            k = idx[np.argsort(-C[i, idx])[:K]]
            nb[i] = R[i, k].mean()
            rnd[i] = R[i, [rng.choice(idx[ds[idx] == ds[j]]) for j in k]].mean()
        out[name] = {"all": [float(np.nanmedian(nb)), float(np.nanmedian(rnd))], "frac_gt": float(np.mean(nb > rnd)),
                     **{d: [float(np.nanmedian(nb[ds == d])), float(np.nanmedian(rnd[ds == d]))] for d in np.unique(ds)}}
    return out
