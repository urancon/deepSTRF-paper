"""Joint data: several datasets fitted by one model (shared core, one readout row per neuron).

The arm `joint4` pools the four ferret datasets on one 10-ms grid at 44.1 kHz, for waveform models:
  NAT4 (A1 + PEG, 1116 neurons), Espejo (natural sounds, 540), NS1 (119), Wingert 2026 (A1 + PEG, 2874).
Inputs: each waveform divided by the peak |x| of its full clip. NAT4's 1-s excerpts are the first second of
  Espejo clips, so they take the Espejo clip's peak and the shared second is the same signal in both.
NS1: the benchmark's responses (smoothed, 5 ms) with pairs of 5-ms bins summed to 10 ms (999 -> 499 bins);
  its wavs resampled 48,828 -> 44,100 Hz, divided by their full peak, cropped to the 499 bins.
Split (splits/joint4.json): NAT4 / Espejo by sound name (test = native test sets; validation = 10 % of the sounds
  both datasets share, used in both, plus 10 % of the Espejo-only sounds); NS1 and Wingert = the benchmark's
  seed-0 splits.
Responses: each neuron divided by its std over the single-trial bins of its training + validation sounds.
Wingert training sequences (20-22 s) are cut into 5-s pieces; validation and test stay whole. Training items then
  carry their PSTH instead of the single trials (a batch holding NS1's 20 trials next to 4649 neurons would not
  fit); the loss averages trials anyway. Validation batches never mix datasets.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from common import data

ARMS = {"joint4": ("nat4", "espejo", "ns1", "wingert")}
AUDIO_FS, DT_MS = 44100, 10.0
HOP = AUDIO_FS * 10 // 1000
NS1_BINS = 499
CHUNK_BINS = 500                           # 5 s
BATCH_SIZE = 32
SPLITS = Path(__file__).resolve().parents[1] / "splits"


def key(name) -> str:
    return re.sub(r"\.wav$", "", re.sub(r"^STIM_", "", str(name).split("/")[-1]))


present = lambda r: tuple(r.shape) != (1, 1)        # noqa: E731


# ------------------------------------------------------------------------------ datasets
def _ns1():
    from deepSTRF.datasets.audio.ns1 import NS1_WAV_DIR_NAME, NS1_WAV_FILENAMES
    from deepSTRF.utils.audio_io import load_resampled_mono_wav
    ds = data.load_dataset("ns1")                   # smoothed, 5 ms
    assert ds.dt == 5.0
    for s in range(len(ds.responses)):
        ds.responses[s] = [r if not present(r) else
                           r[..., :2 * NS1_BINS].reshape(*r.shape[:-1], NS1_BINS, 2).sum(-1)
                           for r in ds.responses[s]]
    ds.dt = DT_MS
    if hasattr(ds, "dt_ms"):
        ds.dt_ms = DT_MS
    root = Path(ds.path) / NS1_WAV_DIR_NAME
    for s in range(len(ds.stims)):
        x = load_resampled_mono_wav(str(root / NS1_WAV_FILENAMES[s]), target_fs=AUDIO_FS).reshape(1, -1)
        assert x.shape[-1] >= NS1_BINS * HOP, (s, x.shape)
        ds.stims[s] = (x[:, :NS1_BINS * HOP] / x.abs().max()).float()
    ds.return_waveform = True
    ds.audio_fs = AUDIO_FS
    return ds


def load(arm: str) -> dict:
    """The arm's datasets in waveform mode, with the joint input handling (module docstring)."""
    names = ARMS[arm]
    out = {}
    if "nat4" in names or "espejo" in names:
        esp = data.load_dataset("espejo", waveform=True)
        peak = {key(m["name"]): float(esp.stims[i].abs().max()) for i, m in enumerate(esp.stim_meta)}
        if "nat4" in names:
            nat = data.load_dataset("nat4", waveform=True)
            for i, m in enumerate(nat.stim_meta):            # NAT4-only sounds: their own peak
                nat.stims[i] = nat.stims[i] / peak.get(key(m["name"]), float(nat.stims[i].abs().max()))
            out["nat4"] = nat
        if "espejo" in names:
            for i, m in enumerate(esp.stim_meta):
                esp.stims[i] = esp.stims[i] / peak[key(m["name"])]
            out["espejo"] = esp
    if "ns1" in names:
        out["ns1"] = _ns1()
    if "wingert" in names:
        w = data.load_dataset("wingert", waveform=True)
        for i in range(len(w.stims)):
            w.stims[i] = w.stims[i] / w.stims[i].abs().max()
        out["wingert"] = w
    F = next(iter(out.values())).F
    for k, d in out.items():
        assert d.audio_fs == AUDIO_FS and d.dt == DT_MS, (k, d.audio_fs, d.dt)
        d.F = F                              # informational for waveform models; concatenation requires one value
    return {k: out[k] for k in names}


# ------------------------------------------------------------------------------ split
def positions(ds, keys) -> list:
    """Stimulus indices of the given sound keys (sorted); KeyError naming the missing ones."""
    pos = {key(m["name"]): i for i, m in enumerate(ds.stim_meta)}
    missing = [k for k in keys if k not in pos]
    if missing:
        raise KeyError(f"split sounds not in the dataset: {missing[:5]}")
    return sorted(pos[k] for k in keys)


def split(arm: str, dsets: dict) -> dict:
    doc = json.load(open(SPLITS / f"{arm}.json"))
    out = {}
    for name, d in dsets.items():
        s = doc[name]
        if s == "benchmark seed 0":
            if list(d._iter_idx) != list(range(len(d.stims))):
                raise ValueError(f"{name}: the loader hides stimuli; positions are not stimulus indices")
            tr, va, te, _ = data._resolve(name, d, json.load(open(SPLITS / f"{name}.json")), 0)
            out[name] = (sorted(tr), sorted(va), sorted(te))
        else:
            out[name] = tuple(positions(d, s[k]) for k in ("train", "val", "test"))
    return out


# ------------------------------------------------------------------------------ responses
def neuron_std(d, idx) -> torch.Tensor:
    """Per-neuron std of the single-trial bins over the stimuli `idx` (NaN-aware; 1 without data)."""
    sd = torch.ones(d.N_neurons)
    for n in range(d.N_neurons):
        ch = [d.responses[s][n].flatten() for s in idx if present(d.responses[s][n])]
        if not ch:
            continue
        v = torch.cat(ch)
        v = v[~v.isnan()]
        if v.numel() >= 2:
            sd[n] = float(v.std().clamp(min=1e-8))
    return sd


def scale_responses(d, sd) -> None:
    for s in range(len(d.responses)):
        d.responses[s] = [r / sd[n] if present(r) else r for n, r in enumerate(d.responses[s])]


def chunk(d, train, chunk_bins: int = CHUNK_BINS, min_bins: int = 50) -> list:
    """Cut each training sequence into contiguous pieces of `chunk_bins` bins (a last piece shorter than
    `min_bins` is dropped), appended to the dataset as new items. Returns the new training indices."""
    hop = int(round(d.audio_fs * d.dt / 1000))
    new = []
    for s in train:
        T = d.stims[s].shape[-1] // hop
        assert d.stims[s].shape[-1] == T * hop, (s, d.stims[s].shape, hop)
        for k, a in enumerate(range(0, T, chunk_bins)):
            b = min(a + chunk_bins, T)
            if b - a < min_bins:
                continue
            d.stims.append(d.stims[s][..., a * hop:b * hop])
            d.responses.append([r[..., a:b] if present(r) else r for r in d.responses[s]])
            d.stim_meta.append({**d.stim_meta[s], "chunk": k, "chunk_bins": (a, b), "parent": s})
            new.append(len(d.stims) - 1)
    d._nrn_masks_cache = None
    return new


def collapse_to_psth(d, idx) -> None:
    """Replace the single trials of items `idx` by their PSTH (R = 1), NaN-aware."""
    for s in idx:
        d.responses[s] = [r if r.shape[0] == 1 else torch.nanmean(r, dim=0, keepdim=True)
                          for r in d.responses[s]]


def base_rate(ds, idx, seed: int = 0, n_pairs: int = 20000):
    """(mean, p99) of the training responses over a random sample of real (stimulus, neuron) pairs, drawn
    with its own generator."""
    g = random.Random(seed)
    pairs = [(s, n) for s in idx for n in range(ds.N_neurons) if present(ds.responses[s][n])]
    pairs = g.sample(pairs, min(n_pairs, len(pairs)))
    v = torch.cat([ds.responses[s][n].flatten() for s, n in pairs])
    v = v[~v.isnan()].float()
    if v.numel() > 4_000_000:
        v = v[torch.randperm(v.numel(), generator=torch.Generator().manual_seed(seed))[:4_000_000]]
    mean = max(float(v.mean()), 1e-4)
    return mean, max(float(v.quantile(0.99)), 4 * mean)


# ------------------------------------------------------------------------------ build
@dataclass
class Joint:
    arm: str
    dataset: object                          # concatenation, stimuli and neurons in arm order
    train: list
    val: list
    test: dict                               # dataset -> stimulus indices
    slices: dict                             # dataset -> neuron slice
    val_batches: list                        # positions in `val`, one dataset per batch
    resp_sd: dict
    base_rate: tuple
    sizes: dict = field(default_factory=dict)
    sounds: dict = field(default_factory=dict)     # dataset -> stimulus indices of its original sounds (no pieces)

    @property
    def N(self) -> int:
        return self.dataset.N_neurons


def build(arm: str, seed: int = 0, smoke: bool = False, batch_size: int = BATCH_SIZE) -> Joint:
    """Everything a joint fit needs. smoke: the first 4 / 2 / 2 train / val / test sounds of each dataset."""
    from deepSTRF.utils import concat_neural_datasets
    dsets = load(arm)
    sp = split(arm, dsets)
    if smoke:
        sp = {k: (tr[:4], va[:2], te[:2]) for k, (tr, va, te) in sp.items()}
    resp_sd = {}
    for k, d in dsets.items():
        tr, va, _ = sp[k]
        resp_sd[k] = neuron_std(d, list(tr) + list(va))
        scale_responses(d, resp_sd[k])
    n_orig = {k: len(d.stims) for k, d in dsets.items()}
    if "wingert" in dsets:
        tr, va, te = sp["wingert"]
        sp["wingert"] = (chunk(dsets["wingert"], tr), va, te)
    names = ARMS[arm]
    ds = concat_neural_datasets([dsets[k] for k in names], names=list(names))
    tr, va, te, sl, off_s, off_n, sounds = [], [], {}, {}, 0, 0, {}
    for k in names:
        a, b, c = sp[k]
        sounds[k] = list(range(off_s, off_s + n_orig[k]))
        tr += [off_s + i for i in a]
        va += [off_s + i for i in b]
        te[k] = [off_s + i for i in c]
        sl[k] = slice(off_n, off_n + dsets[k].N_neurons)
        off_s, off_n = off_s + len(dsets[k].stims), off_n + dsets[k].N_neurons
    assert off_n == ds.N_neurons and off_s == len(ds.stims)
    if list(ds._iter_idx) != list(range(len(ds.stims))):          # Subset positions = stimulus indices
        raise ValueError(f"{arm}: the concatenated loader hides stimuli")
    br = base_rate(ds, tr, seed=seed)
    collapse_to_psth(ds, tr)                 # after the std scaling and the base rate
    by = {}
    for j, i in enumerate(va):
        by.setdefault(ds.stim_meta[i].get("dataset", "all"), []).append(j)
    batches = [g[k:k + batch_size] for g in by.values() for k in range(0, len(g), batch_size)]
    return Joint(arm, ds, tr, va, te, sl, batches, resp_sd, br,
                 sizes={k: [len(x) for x in sp[k]] for k in names}, sounds=sounds)
