"""The 15 benchmark units: which dataset, which loader settings, which split.

A *unit* is one population model's data: one dataset (or two pooled, for NAT4 A1+PEG and
Downer TIMIT+mVocs) with its neuron selection, its frozen train/val/test split and its input
scaling. ``build(unit, seed)`` returns everything a fit needs.

Dataset locations: ``data_paths.json`` at the repo root (or the file named by the env var
``DEEPSTRF_PAPER_DATA``) maps a dataset key (``ns1``, ``nat4``, ...) to a local folder.
A key that is absent is downloaded by deepSTRF into its default cache (``download=True``);
the CRCNS datasets (AA2, AA4, AC1) need a free CRCNS account for that.
"""
from __future__ import annotations

import copy
import functools
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "splits"


# ------------------------------------------------------------------------------- units
@dataclass(frozen=True)
class UnitInfo:
    dt_ms: float                 # model time step (ms); for imaging units the fine input step
    tier: str                    # model size: S < 10 <= M < 100 <= L < 1000 <= XL neuron-hours
    batch_size: int              # 1 below 100 training stimuli, 16 up to 1000, 32 above
    signed: bool = False         # signed targets (membrane potential, deconvolved calcium)
    gated: bool = False          # report only neurons with Sahani-Linden SNR > 0.01
    chunks: int = 1              # StateNet trains on sequences cut in `chunks` pieces
    wav_fs: Optional[int] = None  # waveform rate fed to ICNet
    frame_dt_ms: Optional[float] = None  # imaging frame period (responses), fine input at dt_ms
    load_fs: Optional[int] = None  # rate the waveform is read at, resampled to wav_fs (mouse: 192k)


UNITS: dict[str, UnitInfo] = {
    "ns1":            UnitInfo(5.0, "S", 1, wav_fs=48000),
    "ac1_wehr":       UnitInfo(10.0, "S", 1, signed=True, wav_fs=96000),
    "ac1_asari":      UnitInfo(10.0, "S", 1, signed=True, wav_fs=96000),
    "ac1_mgb":        UnitInfo(10.0, "S", 1, wav_fs=96000),
    "aa2":            UnitInfo(5.0, "M", 1, wav_fs=32000),
    "le":             UnitInfo(10.0, "M", 1, wav_fs=48000),
    "aa4":            UnitInfo(5.0, "M", 16, gated=True, wav_fs=24000),
    "espejo":         UnitInfo(10.0, "L", 16, wav_fs=44100),
    "nat4":           UnitInfo(10.0, "L", 16, wav_fs=44100),
    "downer":         UnitInfo(10.0, "L", 16, wav_fs=16000),
    "wingert":        UnitInfo(10.0, "XL", 32, chunks=4, wav_fs=44100),
    "gosselin_ephys": UnitInfo(5.0, "L", 16, gated=True, wav_fs=128000, load_fs=192000),
    "gosselin_ac":    UnitInfo(5.0, "L", 16, signed=True, gated=True, wav_fs=128000, load_fs=192000,
                               frame_dt_ms=43.5),
    "bagur_ephys":    UnitInfo(5.0, "M", 1, gated=True, wav_fs=128000, load_fs=192000),
    "bagur_2p":       UnitInfo(5.0, "XL", 1, signed=True, gated=True, wav_fs=128000, load_fs=192000,
                               frame_dt_ms=31.7),
}

# The training-time AA2 loader listed 12 sounds twice: once as the 'songrip' stimulus it is, and
# once more typed 'conspecific', holding one neuron's copy of the recording. deepSTRF 0.1.2 lists
# each sound once, so those 12 split entries no longer exist and are dropped. Two of them were
# test entries; their sounds are training sounds.
DROPPED_DUPLICATES = {"aa2": (12, 2)}     # unit -> (entries dropped per seed, of which test)


@dataclass
class Unit:
    name: str
    info: UnitInfo
    dataset: object
    train: list[int]             # iteration positions (dataset[i])
    val: list[int]
    test: list[int]
    stim_scale: Optional[float]  # spectrograms were divided by this (None for waveforms)
    frame_pool: Optional[torch.Tensor] = None   # (T_frames, T_fine) for imaging units
    dropped: list = field(default_factory=list)  # split keys absent from this loader
    train0: list[int] = field(default_factory=list)  # seed-0 training set (fixed statistics)

    @property
    def N(self) -> int:
        return len(self.dataset._selected())

    @property
    def F(self) -> int:
        return int(self.dataset.stims[0].shape[-2])

    def cell_ids(self) -> list[str]:
        ds = self.dataset
        return [str(ds.nrn_meta[i].get("cell_id", i)) for i in ds._selected()]


# ------------------------------------------------------------------------- data paths
def data_paths() -> dict:
    p = Path(os.environ.get("DEEPSTRF_PAPER_DATA", REPO / "data_paths.json"))
    return json.load(open(p)) if p.exists() else {}


def _loc(key: str) -> dict:
    path = data_paths().get(key)
    return dict(path=path, download=path is None)


# ----------------------------------------------------------------------- dataset recipes
def _datasets(unit: str, waveform: bool):
    """The deepSTRF dataset(s) of a unit, with the benchmark's loader settings."""
    from deepSTRF.datasets.audio import (ns1, nat4, espejo, wingert2026, crcns_aa2, crcns_aa4,
                                         crcns_ac1, downer2025, le_2025, gosselin2025, bagur2025)
    fs = UNITS[unit].load_fs or UNITS[unit].wav_fs
    w = dict(return_waveform=True, audio_fs=fs) if waveform else {}
    if unit == "ns1":
        return ns1.NS1Dataset(smooth=True, dt_ms=5.0, **_loc("ns1"), **w)
    if unit == "nat4":
        kw = dict(subset="all", **_loc("nat4"), **w)
        return nat4.NAT4Dataset(area="A1", **kw), nat4.NAT4Dataset(area="PEG", **kw)
    if unit == "espejo":
        return espejo.EspejoDataset(stimuli="nat", subset="all", dt_ms=10.0, **_loc("espejo"), **w)
    if unit == "wingert":
        return wingert2026.Wingert2026Dataset(area=("A1", "PEG"), subset="all", dt_ms=10.0,
                                              log_compress=True, log_offset=-1.0,
                                              **_loc("wingert"), **w)
    if unit == "aa2":
        return crcns_aa2.CRCNSAA2Dataset(smooth=True, dt_ms=5,
                                         areas=("Field_L", "mld", "OV", "CM", "None"),
                                         stimuli=("conspecific", "flatrip", "songrip"),
                                         **_loc("aa2"), **w)
    if unit == "aa4":
        return crcns_aa4.CRCNSAA4Dataset(smooth=True, dt_ms=5, animals="all",
                                         stimuli=("song", "call", "mlnoise"), **_loc("aa4"), **w)
    if unit.startswith("ac1_"):
        exp, site = {"ac1_wehr": ("wehr", "A1"), "ac1_asari": ("asari", "A1"),
                     "ac1_mgb": ("asari", "MGB")}[unit]
        return crcns_ac1.CRCNSAC1Dataset(experimenter=(exp,), sites=(site,), dt_ms=10.0,
                                         smooth=True,
                                         asari_level="segment" if exp == "asari" else "sequence",
                                         **_loc("ac1"), **w)
    if unit == "downer":
        kw = dict(dt_ms=10.0, n_mels=80, compression="log1p", spec_zscore=True, window_ms=25.0,
                  fmax=8000, smooth=False, **_loc("downer"),
                  **(w if waveform else dict(audio_fs=16000)))
        return (downer2025.Downer2025Dataset(stimuli="timit", **kw),
                downer2025.Downer2025Dataset(stimuli="mvocs", **kw))
    if unit == "le":
        return le_2025.Le2025Dataset(experiment="nat8b", dt_ms=10.0, n_bands=50, fmin=1000.0,
                                     fmax=8000.0, window_ms=10.0, smooth=True,
                                     compute_reliability=False, **_loc("le"), **w)
    if unit in ("gosselin_ephys", "gosselin_ac"):
        ac = unit == "gosselin_ac"
        kw = dict(areas=("AC",) if ac else ("CN", "IC"), **_loc("gosselin"), **w)
        if not ac:
            kw["dt_ms"] = 5
        elif not waveform:
            kw["fine_dt_ms"] = 5.0
        return gosselin2025.Gosselin2025Dataset(**kw)
    if unit in ("bagur_ephys", "bagur_2p"):
        tp = unit == "bagur_2p"
        kw = dict(areas=("AC", "TH", "IC") if tp else ("IC", "TH"),
                  method="2p" if tp else "ephys", **_loc("bagur"), **w)
        if tp and not waveform:
            kw["fine_dt_ms"] = 5.0
        return bagur2025.Bagur2025Dataset(**kw)
    raise KeyError(f"unknown unit {unit!r}; units are {sorted(UNITS)}")


def _pool_neurons(a, b):
    """NAT4: A1 and PEG heard the same sounds -> one dataset with both areas' auditory neurons."""
    assert [m["name"] for m in a.stim_meta] == [m["name"] for m in b.stim_meta]
    ka = [i for i, m in enumerate(a.nrn_meta) if m.get("auditory")]
    kb = [i for i, m in enumerate(b.nrn_meta) if m.get("auditory")]
    tag = lambda m, area: {**m, "area": m.get("area", area)}
    a.nrn_meta = [tag(a.nrn_meta[i], "A1") for i in ka] + [tag(b.nrn_meta[i], "PEG") for i in kb]
    a.responses = [[a.responses[s][i] for i in ka] + [b.responses[s][i] for i in kb]
                   for s in range(len(a.responses))]
    a.N_neurons = len(a.nrn_meta)
    a.I = []
    a._invalidate_nrn_masks()
    return a


def _pool_stimuli(a, b):
    """Downer: the same neurons heard TIMIT and monkey vocalisations -> one stimulus list;
    neurons = the union of the authors' two well-tuned lists."""
    from deepSTRF.datasets.audio.downer2025 import (AHMED2025_WELL_TUNED_TIMIT,
                                                    AHMED2025_WELL_TUNED_MVOCS)
    assert [m["cell_id"] for m in a.nrn_meta] == [m["cell_id"] for m in b.nrn_meta]
    for m in a.stim_meta:
        m["stim_class"] = "timit"
    for m in b.stim_meta:
        m["stim_class"] = "mvocs"
    a.stims = list(a.stims) + list(b.stims)
    a.responses = list(a.responses) + list(b.responses)
    a.stim_meta = list(a.stim_meta) + list(b.stim_meta)
    a._invalidate_nrn_masks()
    cohort = set(AHMED2025_WELL_TUNED_TIMIT) | set(AHMED2025_WELL_TUNED_MVOCS)
    a.select_population([i for i, m in enumerate(a.nrn_meta) if m.get("cell_id") in cohort])
    return a


def load_dataset(unit: str, waveform: bool = False):
    """The unit's dataset with its neuron selection (no split, no scaling)."""
    if unit not in UNITS:
        raise KeyError(f"unknown unit {unit!r}; units are {sorted(UNITS)}")
    ds = _datasets(unit, waveform)
    if unit == "nat4":
        ds = _pool_neurons(*ds)
    elif unit == "downer":
        ds = _pool_stimuli(*ds)
    elif unit == "aa2":
        aa1 = set(json.load(open(REPO / "benchmark" / "aa1_cells.json")))
        for m in ds.nrn_meta:
            m["in_aa1"] = m.get("cell_id") in aa1
    return ds


# ------------------------------------------------------------------------------ splits
def _resolve(unit: str, ds, doc: dict, seed: int):
    """Map the frozen split's stimulus keys onto this loader's iteration positions."""
    ks = doc["key"]
    pos = {}
    for i, a in enumerate(ds._iter_idx):
        k = tuple(str(ds.stim_meta[a].get(f)) for f in ks)
        if k in pos:
            raise KeyError(f"{unit}: stimulus key {k} appears twice in this loader")
        pos[k] = i
    dropped = []
    names = {k[0] for k in pos}

    def look(keys):
        out = []
        for k in keys:
            k = tuple(str(v) for v in k)
            if k in pos:
                out.append(pos[k])
            elif unit in DROPPED_DUPLICATES and k[0] in names:
                dropped.append(k)          # the sound itself is in the loader, under its own type
            else:
                raise KeyError(f"{unit}: split stimulus {k} not found in the loader")
        return out
    s = doc["seeds"][str(seed)]
    tr, va = look(s["train"]), look(s["val"])
    n_fit = len(dropped)
    te = look(s["test"] if "test" in s else doc["test"])     # folds: a test set per seed
    if unit in DROPPED_DUPLICATES and (len(dropped), len(dropped) - n_fit) != DROPPED_DUPLICATES[unit]:
        n, n_te = DROPPED_DUPLICATES[unit]
        raise KeyError(f"{unit}: expected to drop the {n} known duplicate entries ({n_te} in "
                       f"test), dropped {len(dropped)} ({len(dropped) - n_fit} in test): {dropped}")
    return tr, va, te, dropped


def _smoke(ds, train, val, test, n_stim=(4, 2, 2), n_neurons=32):
    """A tiny version of the unit: neurons with data in all three splits (anchored on the first
    such neuron, whose stimuli are taken), and a few stimuli of each split."""
    masks = ds.nrn_masks                                   # (S, N_full) bool
    stim = lambda its: [ds._iter_idx[i] for i in its]
    # neurons with at least one stimulus in each split, computed once per split
    covers = lambda *splits: torch.stack([masks[stim(its)].any(0) for its in splits]).all(0)
    cov = covers(train, val, test)
    full = [n for n in ds._selected() if cov[n]]
    n0 = full[0]
    pick = lambda its, k: [i for i in its if masks[ds._iter_idx[i], n0]][:k]
    train, val, test = (pick(its, k) for its, k in zip((train, val, test), n_stim))
    cov = covers(train, val, test)
    keep = [n for n in full if cov[n]][:n_neurons]
    before = (stim(train), stim(val), stim(test))
    ds.select_population(keep)                 # may hide stimuli none of `keep` heard
    pos = {s: i for i, s in enumerate(ds._iter_idx)}
    return tuple([pos[s] for s in ss if s in pos] for ss in before)


def _scale_spectrograms(ds, train0, val0) -> float:
    """Divide every spectrogram by ONE std over the seed-0 train + val stimuli (no centring:
    zero stays silence, which the models' causal zero padding relies on)."""
    stims = sorted({ds._iter_idx[i] for i in list(train0) + list(val0)})
    st = ds.standardize_stims(stim_indices=stims, per_band=False)
    shift = float(st["mean"]) / float(st["std"])           # undo the centring
    for i in range(len(ds.stims)):
        ds.stims[i] = ds.stims[i] + shift
    return float(st["std"])


def _pad_waveforms_to_fine_grid(unit: str, ds) -> torch.Tensor:
    """Imaging units under ICNet: the waveform is zero-padded to the fine (5 ms) grid of the
    spectrogram version, whose frame-pooling matrix is returned."""
    fine = _datasets(unit, waveform=False)
    W = fine.frame_pool_weights
    info = UNITS[unit]
    hop = round((info.load_fs or info.wav_fs) * info.dt_ms / 1000)
    n = W.shape[1] * hop
    for i, x in enumerate(ds.stims):
        assert x.shape[-1] <= n, (unit, i, tuple(x.shape), n)
        ds.stims[i] = torch.nn.functional.pad(x, (0, n - x.shape[-1]))
    return W


def _resample_waveforms(ds, fs_in: int, fs_out: int) -> None:
    """Mouse units: the 192 kHz audio is read on the response grid (padded to the fine grid for
    imaging units), then resampled to 128 kHz, so ICNet sees the band of the spectrogram models."""
    import torchaudio
    for i, x in enumerate(ds.stims):
        ds.stims[i] = torchaudio.functional.resample(x, fs_in, fs_out)


@functools.lru_cache(maxsize=1)
def _prepared(unit: str, waveform: bool):
    """The unit's dataset with its seed-independent processing (input scale from the seed-0
    train + val stimuli, imaging padding, resampling). Cached: consecutive runs of one unit
    and input type build it once. Callers must not modify it."""
    info = UNITS[unit]
    doc = json.load(open(SPLITS / f"{unit}.json"))
    ds = load_dataset(unit, waveform)
    tr0, va0, _, _ = _resolve(unit, ds, doc, 0)
    scale = None if waveform else _scale_spectrograms(ds, tr0, va0)
    W = None
    if info.frame_dt_ms is not None:
        W = _pad_waveforms_to_fine_grid(unit, ds) if waveform else ds.frame_pool_weights
    if waveform and info.load_fs:
        _resample_waveforms(ds, info.load_fs, info.wav_fs)
    return ds, doc, scale, W, list(tr0)


def build(unit: str, seed: int, smoke: bool = False, waveform: bool = False, split: Optional[str] = None,
          population: Optional[list] = None) -> Unit:
    """Everything a fit needs: dataset (scaled), split of `seed`, frame pooling.
    split: name of an alternative split file in splits/scaling/ (e.g. 'lef', the Le song folds); the input
    scale stays the unit's own (benchmark seed-0 train + val). population: cell ids to keep."""
    info = UNITS[unit] if unit in UNITS else None
    if info is None:
        raise KeyError(f"unknown unit {unit!r}; units are {sorted(UNITS)}")
    ds, doc, scale, W, tr0 = _prepared(unit, waveform)
    if split is not None:
        doc = json.load(open(SPLITS / "scaling" / f"{split}.json"))
    train, val, test, dropped = _resolve(unit, ds, doc, seed)
    if population is not None:
        ds = copy.deepcopy(ds)
        u = Unit(unit, info, ds, train, val, test, scale, W, dropped, tr0)
        restrict_population(u, population)
        ds, train, val, test, tr0 = u.dataset, u.train, u.val, u.test, u.train0
    if smoke:
        ds = copy.deepcopy(ds)
        train, val, test = _smoke(ds, train, val, test)
        tr0 = list(train)                      # smoke: positions changed with the selection
    return Unit(unit, info, ds, train, val, test, scale, W, dropped, tr0)

# ------------------------------------------------------------------ scaling: subsets and populations
def tile(idx: list, n_full: int) -> list:
    """Each kept training position ceil(n_full / n) times: an epoch is about the full training set, so the
    schedule (patience in epochs) is the same number of gradient steps at every subset size."""
    return list(idx) * math.ceil(n_full / len(idx))


def subset_positions(pos: dict, train: list, keys: list) -> list:
    """Positions of the stimulus keys (lists), which must all be training positions."""
    out = [pos[tuple(str(v) for v in k)] for k in keys]
    bad = sorted(set(out) - set(train))
    if bad:
        raise ValueError(f"subset stimuli not in the training set: {bad[:5]}")
    return out


def stimulus_positions(u: "Unit", fields: list) -> dict:
    ds = u.dataset
    return {tuple(str(ds.stim_meta[a].get(f)) for f in fields): i for i, a in enumerate(ds._iter_idx)}


def restrict_population(u, cell_ids: list) -> None:
    """Keep only the given cells (any order); split positions are re-mapped if stimuli become hidden."""
    ds = u.dataset
    by_id = {str(m.get("cell_id")): n for n, m in enumerate(ds.nrn_meta)}
    missing = [c for c in cell_ids if str(c) not in by_id]
    if missing:
        raise KeyError(f"cells not in the dataset: {missing[:5]}")
    stim = lambda its: [ds._iter_idx[i] for i in its]          # noqa: E731
    before = [stim(x) for x in (u.train, u.val, u.test, getattr(u, "train0", []))]
    ds.select_population(sorted(by_id[str(c)] for c in cell_ids))
    pos = {s: i for i, s in enumerate(ds._iter_idx)}
    u.train, u.val, u.test, tr0 = ([pos[s] for s in ss if s in pos] for ss in before)
    if hasattr(u, "train0"):
        u.train0 = tr0
