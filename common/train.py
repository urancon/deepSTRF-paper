"""One fit of one model on one unit and one seed, with the benchmark protocol.

Protocol (identical for every run): AdamW (weight decay 1e-4), batch size per unit, early
stopping on the raw validation cc; after 25 epochs without a gain of 0.1 % the learning rate
drops once (x0.2), and 25 more epochs without a new best end the run. No epoch cap. The weights
of the best validation epoch are restored and saved (best.pt).

Per model (common/models.RECIPE): MSE loss (Poisson for ICNet), lr 1e-3 (4e-4 for ICNet),
folded L1 on L / LN / NRF, output init at the data's scale. LN is fitted in two stages: the L
model of the same unit and seed, then its output nonlinearity alone.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import deepSTRF
from deepSTRF.metrics import mse_loss, poisson_loss
from deepSTRF.metrics.streaming import StreamingCorrcoef
from deepSTRF.training import Fitter, set_random_seed
from deepSTRF.utils import frame_pool, neural_collate

from common import data, l1, models

SCHEDULE = dict(monitor="val_cc", mode="max", min_delta=0.0, reduce_lr_on_plateau=True,
                lr_factor=0.2, lr_patience=25, lr_threshold=1e-3, patience_after_lr_drop=25,
                patience=50, max_epochs=10 ** 9, track_train_metrics=True)
SMOKE_SCHEDULE = dict(SCHEDULE, max_epochs=2, patience=2, lr_patience=1, patience_after_lr_drop=1)
WEIGHT_DECAY = 1e-4


def run_id(unit: str, model: str, seed: int) -> str:
    return f"{unit}__{model}__seed{seed}"


def pick_device(device: str = "auto", model: Optional[str] = None) -> str:
    """cuda, else mps, else cpu. Waveform models (ICNet) never train on MPS: PyTorch's MPS
    backward of their long 1-D convolutions returns wrong gradients (the first encoder layer's
    is off by ~100% on 15 s of 96 kHz audio; the forward pass is exact)."""
    wav = model in models.WAVEFORM_MODELS
    if device == "mps" and wav:
        raise ValueError(f"{model} cannot train on MPS (wrong conv1d gradients); use cpu or cuda")
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() and not wav else "cpu"


class FramePooled(nn.Module):
    """Imaging units: the model predicts on the 5 ms input grid and its output is averaged
    onto the imaging frames (fixed, causal averaging matrix from the dataset)."""
    def __init__(self, model: nn.Module, weights: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("weights", weights.float(), persistent=False)

    def forward(self, x):
        return frame_pool(self.model(x), self.weights)


def _train_values(u: data.Unit, idx, max_stims=40, max_neurons=400):
    """Training responses of the first `max_stims` stimuli x `max_neurons` neurons, single trials
    and trial-averaged (PSTH), NaN removed."""
    ds, it, sel = u.dataset, u.dataset._iter_idx, u.dataset._selected()
    trials, psths = [], []
    for s in idx[:max_stims]:
        for n in sel[:max_neurons]:
            r = ds.responses[it[s]][n]
            if tuple(r.shape) != (1, 1):
                trials.append(r.flatten())
                psths.append(r.nanmean(0))
    cat = lambda xs: (lambda v: v[~v.isnan()])(torch.cat(xs)) if xs else torch.zeros(0)
    return cat(trials), cat(psths)


def base_rate(u: data.Unit, idx) -> float:
    """Mean training response (floored at 1e-4): the value the output starts at."""
    trials, _ = _train_values(u, idx)
    return max(float(trials.mean()), 1e-4) if trials.numel() else 0.05


def resp_std(u: data.Unit, idx) -> float:
    """Std of the training PSTHs: L's BatchNorm gain at init and the scale of the L1 weight."""
    _, psths = _train_values(u, idx)
    return float(psths.std())


def warm_start_ln(m: nn.Module, l_state: dict, signed: bool) -> None:
    """Stage 2 of LN starts from the fitted L: same STRF and BatchNorm statistics, BatchNorm output
    standardised (gamma = +-1, beta = 0), and the double exponential set so that, around the mean
    drive z = 0, LN predicts what L predicted (value beta_L, slope |gamma_L|): floor
    b = beta_L - 2|gamma_L| (kept positive for non-negative heads), a = e (beta_L - b),
    e^k = |gamma_L| / (beta_L - b), s = 0."""
    missing, unexpected = m.load_state_dict(l_state, strict=False)
    assert not unexpected and all(k.startswith("readout.activation.") for k in missing), \
        (missing, unexpected)
    bn, act = m.readout.bn, m.readout.activation
    g = l_state["readout.bn.weight"].double()
    beta = l_state["readout.bn.bias"].double()
    G = g.abs().clamp_min(1e-8)
    b = beta - 2 * G
    if not signed:
        b = b.clamp_min(1e-6)
    span = (beta - b).clamp_min(0.25 * G)
    a, k = math.e * span, torch.log(G / span)
    with torch.no_grad():
        bn.weight.copy_(torch.where(g < 0, -1.0, 1.0).to(bn.weight))
        bn.bias.zero_()
        act.s.zero_()
        act.k.copy_(k.to(act.k))
        if act.non_negative_output:
            inv = lambda v: v + torch.log(-torch.expm1(-v))       # inverse softplus
            act._raw_a.copy_(inv(a).to(act._raw_a))
            act._raw_b.copy_(inv(b.clamp_min(1e-6)).to(act._raw_b))
        else:
            act._raw_a.copy_(a.to(act._raw_a))
            act._raw_b.copy_(b.to(act._raw_b))


def load_trained(cfg: dict, state: dict, u: data.Unit) -> nn.Module:
    """Rebuild a trained model from its config.json and best.pt (for scoring)."""
    m = models.build(cfg["model"], cfg["tier"], cfg["F"], cfg["N"], cfg["dt_ms"],
                     signed=cfg["signed"], audio_fs=cfg.get("audio_fs"), head_bn=cfg["head_bn"])
    m.load_state_dict(state)
    return FramePooled(m, u.frame_pool) if u.frame_pool is not None else m


def _check_l_run(unit, seed, warm_from, smoke, max_epochs):
    """LN starts from a finished L run of the same unit and seed, trained the same way (smoke,
    uncapped unless this LN run is capped too). Checked before the data are loaded."""
    lid = run_id(unit, "linear", seed)
    cfg_path = Path(warm_from) / "config.json" if warm_from is not None else None
    if cfg_path is None or not cfg_path.exists() or not (cfg_path.parent / "best.pt").exists():
        raise ValueError(f"LN is fitted from its L run: train {lid} first (and pass its folder "
                         f"as warm_from); found no finished run at {warm_from}")
    c = json.load(open(cfg_path))
    ok = (c.get("unit") == unit and c.get("seed") == seed and bool(c.get("smoke")) == smoke
          and (c.get("max_epochs") is None or max_epochs is not None))
    if not ok:
        raise ValueError(f"{warm_from} is not a usable {lid} for this LN run (unit "
                         f"{c.get('unit')}, seed {c.get('seed')}, smoke {c.get('smoke')}, "
                         f"max_epochs {c.get('max_epochs')})")


def unit_for(unit: str, model: str, seed: int, smoke: bool = False, split: Optional[str] = None,
             population: Optional[list] = None) -> data.Unit:
    """The data of a single-dataset fit: benchmark units (common/data.py, optionally another split file and a
    population), finch units in AA2's format (common/finch.py) and the NS1 fine-tuning unit (common/finetune.py)."""
    if unit.startswith("finch_"):
        from common import finch
        return finch.build(unit, seed, kind=split or "folds", smoke=smoke)
    if unit == "ns1f":
        from common import finetune as ft
        return ft.build_ns1f(seed, smoke=smoke)
    return data.build(unit, seed, smoke=smoke, waveform=model in models.WAVEFORM_MODELS, split=split,
                      population=population)


def fit(unit: str, model: str, seed: int, out_dir, smoke: bool = False, warm_from=None,
        head_bn: bool = False, device: str = "auto", max_epochs: Optional[int] = None,
        tier: Optional[str] = None, train_subset: Optional[list] = None, population: Optional[list] = None,
        split: Optional[str] = None, finetune: Optional[dict] = None) -> dict:
    """Train `model` on `unit` with `seed`; writes out_dir/{best.pt, history.json, config.json}.
    `model` is a benchmark model name; on signed units "icnet" becomes "icnet_lin".
    LN (`linearnonlinear`) needs `warm_from` = the output folder of the L run of the same
    unit and seed.
    Scaling variants: `tier` replaces the unit's size tier; `train_subset` (stimulus keys, a subset of the
    seed's training set) is trained on, each sound repeated so that an epoch is about the full training set
    (common.data.tile), val / test unchanged; `population` (cell ids) keeps only those neurons; `split` names
    an alternative split file in splits/scaling/ (e.g. 'lef', the Le song folds).
    `finetune` = dict(source=<run folder>, arm='ft_full' | 'ft_frozen', core_lr_mult=0.1): start from the
    source's core with a fresh readout (common/finetune.py); the tier is the source's."""
    out = Path(out_dir)
    model = models.model_for(unit, model)
    recipe = models.RECIPE[model]
    if recipe.get("two_stage"):
        _check_l_run(unit, seed, warm_from, smoke, max_epochs)
    device = pick_device(device, model)
    t0 = time.time()
    u = unit_for(unit, model, seed, smoke=smoke, split=split, population=population)
    info = u.info
    src_cfg = None
    if finetune is not None:
        src_cfg = json.load(open(Path(finetune["source"]) / "config.json"))
        if src_cfg["model"] != model:
            raise ValueError(f"source model {src_cfg['model']} is not {model}")
        if tier is not None and tier != src_cfg["tier"]:
            raise ValueError(f"fine-tuning keeps the source's tier {src_cfg['tier']}, not {tier}")
        tier = src_cfg["tier"]
    tier = tier or info.tier
    n_subset = tile_n = None
    if train_subset is not None:
        fields = json.load(open(data.SPLITS / f"{unit}.json"))["key"]
        kept = data.subset_positions(data.stimulus_positions(u, fields), u.train, train_subset) if not smoke \
            else u.train[:max(1, len(u.train) // 2)]
        n_full = len(u.train)
        u.train = data.tile(kept, n_full)
        n_subset, tile_n = len(kept), len(u.train) // len(kept)
    set_random_seed(seed)
    rate, rstd = base_rate(u, u.train), resp_std(u, u.train0)
    audio_fs = info.wav_fs if model in models.WAVEFORM_MODELS else None

    m = models.build(model, tier, u.F, u.N, info.dt_ms, signed=info.signed,
                     audio_fs=audio_fs, head_bn=head_bn)
    models.init_output(m, model, rate, rstd, info.signed)
    net = m
    if model == "statenet":
        net = models.chunked(net, info.chunks)
    if u.frame_pool is not None:
        net = FramePooled(net, u.frame_pool)

    base_loss = mse_loss if recipe["loss"] == "mse" else \
        (lambda p, g, **kw: poisson_loss(p, g, log_input=False, **kw))
    loss_fn, lam = base_loss, None
    if recipe["l1"] is not None:
        loss_fn, lam = l1.add_to_loss(base_loss, m, recipe["l1"], rstd ** 2)
    params = m.parameters()
    lr = recipe["lr"]
    wd = WEIGHT_DECAY
    if recipe.get("two_stage"):
        warm_start_ln(m, torch.load(Path(warm_from) / "best.pt", map_location="cpu"),
                      info.signed)
        for p in m.parameters():
            p.requires_grad_(False)
        for p in m.readout.activation.parameters():
            p.requires_grad_(True)
        params, wd = m.readout.activation.parameters(), 0.0
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if finetune is not None:
        from common import finetune as ft
        ft.load_core(m, torch.load(Path(finetune["source"]) / "best.pt", map_location="cpu"))
        if finetune["arm"] == "ft_full":
            optimizer = torch.optim.AdamW(ft.param_groups(m, lr, finetune.get("core_lr_mult", 0.1), wd))
        elif finetune["arm"] == "ft_frozen":
            net = ft.freeze_core(net, m)
            optimizer = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        else:
            raise ValueError(f"fine-tuning arm must be ft_full or ft_frozen, not {finetune['arm']!r}")

    loader = lambda idx, shuffle: DataLoader(Subset(u.dataset, idx), batch_size=info.batch_size,
                                             shuffle=shuffle, collate_fn=neural_collate)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(run=run_id(unit, model, seed), unit=unit, model=model, seed=seed, tier=tier, split=split,
               n_subset=n_subset, tile=tile_n, population=len(population) if population is not None else None,
               finetune=dict(finetune, source_run=src_cfg.get("run")) if finetune is not None else None,
               F=u.F, N=u.N, dt_ms=info.dt_ms, signed=info.signed, head_bn=head_bn,
               audio_fs=audio_fs, batch_size=info.batch_size, chunks=info.chunks,
               loss=recipe["loss"], lr=lr, weight_decay=wd, l1_rel=recipe["l1"], l1_lambda=lam,
               two_stage=bool(recipe.get("two_stage")),
               warm_from=str(warm_from) if warm_from else None, base_rate=rate, resp_std=rstd,
               stim_scale=u.stim_scale, n_train=len(u.train), n_val=len(u.val),
               n_test=len(u.test), params=sum(p.numel() for p in m.parameters()),
               smoke=smoke, max_epochs=max_epochs, device=device, deepstrf=deepSTRF.__version__)
    import contextlib
    from common import finetune as ft
    ctx = ft.per_group_min_lr() if finetune is not None and finetune["arm"] == "ft_full" else contextlib.nullcontext()
    with ctx:
        hist = _fit_and_save(net, m, loader(u.train, True), loader(u.val, False), loss_fn, optimizer, device,
                             out, smoke, max_epochs, kind=dict(unit=unit, model=model, seed=seed, tier=tier, split=split,
                                                               n_subset=n_subset, population=cfg["population"],
                                                               finetune=finetune and finetune["arm"]))
    vmean = [float(torch.as_tensor(h["val_cc"]).nanmean()) if "val_cc" in h else float("nan") for h in hist]
    best = max(range(len(vmean)), key=lambda i: vmean[i] if math.isfinite(vmean[i]) else -1e9)
    # best_val_cc: the monitored score (mean val cc over neurons) at the restored epoch; the scaling figure's
    # failed-fit rule compares it across runs
    cfg.update(epochs=len(hist), best_epoch=best, best_val_cc=vmean[best],
               minutes=round((time.time() - t0) / 60, 2))
    json.dump(_jsonable(hist), open(out / "history.json", "w"))
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    return cfg


def _check_resume(out: Path, kind: dict) -> None:
    """A killed run resumes only into a run of the same kind (smoke, epoch cap, unit or arm, model, seed)."""
    kind = json.loads(json.dumps(kind))
    f = out / "_kind.json"
    if (out / "_state.pt").exists() and f.exists() and json.load(open(f)) != kind:
        raise SystemExit(f"{out}/_state.pt belongs to another run ({json.load(open(f))}); "
                         f"not resuming it as {kind}. Delete it or choose another --out.")
    json.dump(kind, open(f, "w"))


def _fit_and_save(net, m, train_loader, val_loader, loss_fn, optimizer, device, out: Path, smoke: bool,
                  max_epochs: Optional[int], kind: Optional[dict] = None) -> list:
    """The benchmark schedule; saves the best-on-val weights of `m` (the model inside `net`) to best.pt.
    A state file is written every epoch, so a killed run resumes."""
    schedule = dict(SMOKE_SCHEDULE if smoke else SCHEDULE)
    if max_epochs is not None:
        schedule["max_epochs"] = min(schedule["max_epochs"], max_epochs)
    state = out / "_state.pt"
    _check_resume(out, dict(kind or {}, smoke=smoke, max_epochs=max_epochs))
    if not state.exists():
        (out / "_best_net.pt").unlink(missing_ok=True)   # no stale best from an older run
    fitter = Fitter(net, train_loader, val_loader, loss_fn=loss_fn, optimizer=optimizer, device=device,
                    ckpt_path=out / "_best_net.pt", state_path=state,
                    val_metrics={"cc": StreamingCorrcoef(), "cc_norm": StreamingCorrcoef("schoppe")},
                    **schedule)
    hist = fitter.fit()
    torch.save(m.state_dict(), out / "best.pt")      # best-on-val weights, restored by Fitter
    (out / "_best_net.pt").unlink(missing_ok=True)
    state.unlink(missing_ok=True)
    (out / "_kind.json").unlink(missing_ok=True)
    return hist


def fit_joint(arm: str, model: str, seed: int, out_dir, smoke: bool = False, device: str = "auto",
              max_epochs: Optional[int] = None, tier: Optional[str] = None) -> dict:
    """Train a waveform model on a joint arm (common/joint.py); writes best.pt, history.json, config.json.
    Recipe: the model's benchmark recipe (ICNet: Poisson, AdamW lr 4e-4), the arm's tier and batch size
    (joint.TIER, joint.batch_size: 1 / 16 / 32), output started at the mean training response, monitor = mean
    validation raw cc over all neurons."""
    from common import joint
    if model not in models.WAVEFORM_MODELS:
        raise ValueError(f"joint fits use waveform models, not {model!r}")
    out = Path(out_dir)
    recipe = models.RECIPE[model]
    device = pick_device(device, model)
    t0 = time.time()
    tier = tier or joint.TIER[arm]
    bs = joint.batch_size(arm)
    j = joint.build(arm, seed, smoke=smoke, batch_size=max(bs, 16))      # validation batches: one dataset each
    set_random_seed(seed)
    m = models.build(model, tier, 0, j.N, joint.DT_MS, signed=False, audio_fs=joint.AUDIO_FS)
    models.init_output(m, model, j.base_rate[0], 0.0, False)
    loss_fn = lambda p, g, **kw: poisson_loss(p, g, log_input=False, **kw)       # noqa: E731
    if recipe["loss"] != "poisson":
        loss_fn = mse_loss
    optimizer = torch.optim.AdamW(m.parameters(), lr=recipe["lr"], weight_decay=WEIGHT_DECAY)
    train_l = DataLoader(Subset(j.dataset, j.train), batch_size=bs, shuffle=True,
                         collate_fn=neural_collate, generator=torch.Generator().manual_seed(seed))
    val_l = DataLoader(Subset(j.dataset, j.val), batch_sampler=j.val_batches, collate_fn=neural_collate)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(run=f"{arm}__{model}__seed{seed}", arm=arm, model=model, seed=seed, tier=tier, N=j.N,
               dt_ms=joint.DT_MS, audio_fs=joint.AUDIO_FS, signed=False, head_bn=False, F=0,
               batch_size=bs, loss=recipe["loss"], lr=recipe["lr"], weight_decay=WEIGHT_DECAY,
               base_rate=j.base_rate[0], resp_p99=j.base_rate[1],
               slices={k: [s.start, s.stop] for k, s in j.slices.items()}, sizes=j.sizes,
               resp_sd_median={k: float(v.median()) for k, v in j.resp_sd.items()},
               n_train=len(j.train), n_val=len(j.val), params=sum(p.numel() for p in m.parameters()),
               smoke=smoke, max_epochs=max_epochs, device=device, deepstrf=deepSTRF.__version__)
    hist = _fit_and_save(m, m, train_l, val_l, loss_fn, optimizer, device, out, smoke, max_epochs,
                         kind=dict(arm=arm, model=model, seed=seed, tier=tier))
    vcc = [float(torch.as_tensor(h["val_cc"]).nanmean()) for h in hist]
    best = max(range(len(vcc)), key=lambda i: vcc[i] if math.isfinite(vcc[i]) else -1e9)
    cfg.update(epochs=len(hist), best_epoch=best, best_val_cc=vcc[best], minutes=round((time.time() - t0) / 60, 2))
    json.dump([{k: (float(torch.as_tensor(v).nanmean()) if isinstance(v, torch.Tensor) else v)
                for k, v in h.items()} for h in hist], open(out / "history.json", "w"))
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    return cfg


def _jsonable(o):
    if isinstance(o, torch.Tensor):
        return float(o.nanmedian()) if o.numel() > 1 else float(o)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o
