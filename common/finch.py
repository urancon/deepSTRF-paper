"""Zebra-finch units in AA2's input format (scaling figure, panels D and E finch).

The paper's finch joint and fine-tuning runs read every dataset in AA2's benchmark input format, so that one
StateNet core can read all three (the AA4 core of panel E is trained on it):
  AA2   the benchmark unit, unchanged (its loader's mel spectrogram, divided by its global std).
  AA4   waveforms read at 32 kHz on the 5-ms grid, each multiplied by its level gain (relative to AA2, dB, fixed
        per stimulus: song-anchored library gains, plus the ripples set to their AA2 copies' level), then AA2's
        MelSpectrogram (sr 32000, n_fft 320, hop 160, 32 mels), cube root, AA2's global mean / std.
  Le    Le 2025 at 5 ms (10-ms window), waveforms 48 kHz resampled to 32 kHz, gain -3.24 dB, same transform.
Units (names in the run list): finch_aa2, finch_aa4x, finch_le32 and the concatenations finch_aa2aa4,
finch_aa2le, finch_aa4le, finch_aa2aa4le. Splits from splits/scaling/finch.json, by (dataset, name, type):
'folds' (panel D: test fold k with seed k) or 'seeds' (panel E: benchmark-style splits); a concatenation's split
is the union of its datasets'. Benchmark recipe: StateNet M, MSE, batch 1 / 16 / 32 by the number of training
stimuli.
"""
from __future__ import annotations

import copy
import functools
import json

import torch

from common import data

PARTS = {"finch_aa2": ("aa2",), "finch_aa4x": ("aa4",), "finch_le32": ("le",), "finch_aa2aa4": ("aa2", "aa4"),
         "finch_aa2le": ("aa2", "le"), "finch_aa4le": ("aa4", "le"), "finch_aa2aa4le": ("aa2", "aa4", "le")}
SPLIT_OF = {"aa2": "aa2", "aa4": "aa4x", "le": "le32"}
DT_MS, TIER = 5.0, "M"


@functools.lru_cache(maxsize=1)
def const() -> dict:
    return json.load(open(data.REPO / "scaling" / "inputs" / "finch_format.json"))


@functools.lru_cache(maxsize=1)
def split_doc() -> dict:
    return json.load(open(data.SPLITS / "scaling" / "finch.json"))


def batch_size(n_train: int) -> int:
    return 1 if n_train < 100 else (16 if n_train <= 1000 else 32)


@functools.lru_cache(maxsize=1)
def _mel():
    import torchaudio
    c = const()["aa2_format"]
    return torchaudio.transforms.MelSpectrogram(sample_rate=c["sr"], n_fft=c["n_fft"], hop_length=c["hop"],
                                                n_mels=c["n_mels"])


@torch.no_grad()
def aa2_format(w: torch.Tensor, gain_db: float) -> torch.Tensor:
    """(1, T * 160) waveform at 32 kHz -> (1, 32, T), AA2's scale."""
    c = const()["aa2_format"]
    T = w.shape[-1] // c["hop"]
    x = torch.pow(_mel()(w.float() * 10 ** (gain_db / 20)), 1.0 / 3)[..., :T]
    mean, std = c["stim_mean"], c["stim_std"]
    return (x - mean) / std + mean / std


@functools.lru_cache(maxsize=3)
def part_dataset(part: str):
    """One dataset in AA2's format (cached; callers deep-copy before changing it)."""
    if part == "aa2":
        # the benchmark unit divides AA2 by the std of its own seed-0 train + val; deepSTRF 0.1.2 drops AA2's 12
        # duplicate entries, which moves that std (0.4323 vs 0.4415). The finch format shares ONE scale with AA4 and
        # Le, so AA2 is brought back to the paper's.
        src, _, scale, _, _ = data._prepared("aa2", False)
        ds = copy.deepcopy(src)
        f = scale / const()["aa2_format"]["stim_std"]
        for i in range(len(ds.stims)):
            ds.stims[i] = ds.stims[i] * f
        return ds
    from deepSTRF.datasets.audio import crcns_aa4, le_2025
    if part == "aa4":
        ds = crcns_aa4.CRCNSAA4Dataset(smooth=True, dt_ms=5, animals="all", stimuli=("song", "call", "mlnoise"),
                                       return_waveform=True, audio_fs=32000, **data._loc("aa4"))
        gains = const()["aa4_relative_db"]
        for s, m in enumerate(ds.stim_meta):
            ds.stims[s] = aa2_format(ds.stims[s], gains[str(m.get("name"))])
    elif part == "le":
        import torchaudio
        ds = le_2025.Le2025Dataset(experiment="nat8b", dt_ms=5.0, n_bands=50, fmin=1000.0, fmax=8000.0,
                                   window_ms=10.0, smooth=True, compute_reliability=False, return_waveform=True,
                                   audio_fs=48000, **data._loc("le"))
        hop = const()["aa2_format"]["hop"]
        for s in range(len(ds.stims)):
            w = ds.stims[s].float()
            T = w.shape[-1] // 240
            w = torchaudio.functional.resample(w, 48000, 32000)[..., :T * hop]
            ds.stims[s] = aa2_format(w, const()["le_relative_db"])
    else:
        raise KeyError(part)
    ds.return_waveform, ds.audio_fs = False, None
    ds.F = const()["aa2_format"]["n_mels"]           # the loader's own band count no longer applies
    return ds


def split_keys(name: str, kind: str, seed: int, doc=None) -> dict:
    doc = doc or split_doc()
    return {x: sum((doc[kind][SPLIT_OF[p]][str(seed)][x] for p in PARTS[name]), []) for x in ("train", "val", "test")}


def _dataset(name: str):
    parts = [copy.deepcopy(part_dataset(p)) for p in PARTS[name]]
    if len(parts) == 1:
        ds = parts[0]
        for m in ds.stim_meta:
            m.setdefault("dataset", PARTS[name][0])
        return ds
    from deepSTRF.utils import concat_neural_datasets
    sel, off = [], 0
    for d in parts:                                   # keep each dataset's own neuron selection
        sel += [off + n for n in d._selected()]
        off += d.N_neurons
    ds = concat_neural_datasets(parts, names=list(PARTS[name]))
    ds.select_population(sel)
    return ds


def build(name: str, seed: int, kind: str = "folds", smoke: bool = False) -> data.Unit:
    if name not in PARTS:
        raise KeyError(f"unknown finch unit {name!r}; units are {sorted(PARTS)}")
    if kind not in ("folds", "seeds"):
        raise ValueError(f"finch split kind must be 'folds' or 'seeds', not {kind!r}")
    ds = _dataset(name)
    pos = {(str(ds.stim_meta[a].get("dataset")), str(ds.stim_meta[a].get("name")), str(ds.stim_meta[a].get("type"))): i
           for i, a in enumerate(ds._iter_idx)}

    aa2_names = {k[1] for k in pos if k[0] == "aa2"}
    dropped = []

    def look(keys, record=True):
        out = []
        for k in map(tuple, keys):
            if k in pos:
                out.append(pos[k])
            elif k[0] == "aa2" and k[1] in aa2_names:       # AA2 duplicate entry (see common.data)
                if record:
                    dropped.append(k)
            else:
                raise KeyError(f"{name}: split stimulus {k} not found")
        return out
    sp = split_keys(name, kind, seed)
    train, val, test = look(sp["train"]), look(sp["val"]), look(sp["test"])
    if "aa2" in PARTS[name] and len(dropped) != data.DROPPED_DUPLICATES["aa2"][0]:
        raise KeyError(f"{name}: expected {data.DROPPED_DUPLICATES['aa2'][0]} AA2 duplicate entries, got {dropped}")
    # batch size from the training set the run uses (seed 0's for benchmark-style splits, the fold's for folds)
    train0 = train if kind == "folds" else look(split_keys(name, kind, 0)["train"], record=False)
    info = data.UnitInfo(DT_MS, TIER, batch_size(len(train0)))
    if smoke:
        train, val, test = data._smoke(ds, train, val, test)
        train0 = list(train)
    return data.Unit(name, info, ds, train, val, test, const()["aa2_format"]["stim_std"], None, dropped, train0)
