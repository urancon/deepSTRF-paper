"""The recorded responses of the four ferret datasets on the joint 10-ms grid, for the response properties.

NAT4, Espejo and Wingert as the benchmark loads them (Wingert's responses are min-max normalised per neuron by its
loader: `wingert_counts` gives the per-neuron unit back, value / smallest non-zero value = count). NS1: the 5-ms
counts summed in pairs to 10 ms, UNSMOOTHED by default (the joint model was trained on the smoothed ones, which
inflate the SNR); `smoothed=True` gives the training version, used for the STRFs. Stimulus order = the joint
model's datasets (checked by name in common/joint.py's split). Spectrogram mode: the waveforms are not needed here.
"""
from __future__ import annotations

import numpy as np

from common import data, joint


def load(name: str, smoothed: bool = False):
    if name != "ns1":
        return data.load_dataset(name)
    if smoothed:
        ds = data.load_dataset("ns1")
    else:
        from deepSTRF.datasets.audio.ns1 import NS1Dataset
        ds = NS1Dataset(smooth=False, dt_ms=5.0, **data._loc("ns1"))
    nb = joint.NS1_BINS
    for s in range(len(ds.responses)):
        ds.responses[s] = [r if not joint.present(r) else r[..., :2 * nb].reshape(*r.shape[:-1], nb, 2).sum(-1)
                           for r in ds.responses[s]]
    return ds


def wingert_counts(ds) -> np.ndarray:
    """Per-neuron unit of Wingert's normalised responses: the smallest non-zero value (= one spike)."""
    u = np.full(ds.N_neurons, np.inf)
    for rows in ds.responses:
        for n, r in enumerate(rows):
            if joint.present(r):
                v = r[r > 0]
                if v.numel():
                    u[n] = min(u[n], float(v.min()))
    return u
