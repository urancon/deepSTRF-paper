"""The scaling figure's run list (runs.yaml) and run ids."""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from common import data

SPEC = yaml.safe_load(open(Path(__file__).with_name("runs.yaml")))
NATIVE = {u: data.UNITS[u].tier for u in SPEC["size"]["units"]}
# fine-tuning targets: the finch ones in the AA2 format of their AA4 core (AA2 at the paper's input scale)
FT_UNIT = {"nat4": "nat4", "espejo": "espejo", "ns1f": "ns1f", "aa2": "finch_aa2", "le32": "finch_le32"}


@functools.lru_cache(maxsize=None)
def _frozen(name: str) -> dict:
    return json.load(open(data.SPLITS / "scaling" / f"{name}.json"))


@dataclass(frozen=True)
class Run:
    id: str
    panel: str
    kind: str                     # 'single' (common.train.fit) or 'joint' (common.train.fit_joint)
    unit: str                     # fit unit, or the joint arm
    model: str
    seed: int
    tier: Optional[str] = None
    n: Optional[int] = None       # number of training sounds (stimulus subsets)
    N: Optional[int] = None       # population size and group (neuron subsets)
    g: Optional[int] = None
    split: Optional[str] = None
    ft_arm: Optional[str] = None
    after: Optional[str] = None   # run whose best.pt this run starts from ('benchmark:<id>' = a benchmark run)

    @property
    def arm(self) -> str:
        return self.unit

    def fit_kwargs(self) -> dict:
        kw = {}
        if self.tier and self.ft_arm is None:
            kw["tier"] = self.tier
        if self.split:
            kw["split"] = self.split
        if self.n is not None:
            kw["train_subset"] = _frozen("subsets")[self.unit]["subsets"][str(self.seed)][str(self.n)]
        if self.N is not None:
            kw["population"] = _frozen("populations")[self.unit][str(self.seed)][str(self.N)][str(self.g)]
        if self.ft_arm is not None:
            kw["finetune"] = dict(arm=self.ft_arm, core_lr_mult=SPEC["finetune"]["core_lr_mult"], source=self.after)
        return kw


def _all() -> list[Run]:
    out, S = [], SPEC["seeds"]
    for u, m in SPEC["size"]["units"].items():                                         # A
        seeds = SPEC["size"]["ns1_seeds"] if u == "ns1" else S
        for t in SPEC["size"]["tiers"]:
            for k in seeds:
                if t == NATIVE[u] and k < 3:                    # the benchmark's own runs (NS1 S seeds 3-5 here)
                    continue
                out.append(Run(f"size__{u}__{m}__t{t}__seed{k}", "A", "single", u, m, k, tier=t))
    for u, c in SPEC["stimuli"].items():                                                 # B
        for n in c["n"]:
            for k in S:
                out.append(Run(f"stim__{u}__{c['model']}__n{n}__seed{k}", "B", "single", u, c["model"], k, n=n,
                               split=c.get("split")))
    for u, c in SPEC["neurons"].items():
        for N in c["N"]:
            groups = 64 if N == 1 else (4 if N == 16 else 1)
            for k in ((0,) if N == 1 else S):
                for g in range(groups):
                    out.append(Run(f"pop__{u}__{c['model']}__N{N}g{g}__seed{k}", "B", "single", u, c["model"], k,
                                   tier=c.get("tier"), N=N, g=g, split=c.get("split")))
    for a in SPEC["joint"]["arms"]:                                                      # D ferret
        for k in S:
            out.append(Run(f"joint__{a}__icnet__seed{k}", "D", "joint", a, "icnet", k))
    for u in SPEC["finch_folds"]:                                                         # D finch
        for k in S:
            out.append(Run(f"finch__{u}__statenet__fold{k}", "D", "single", f"finch_{u}", "statenet", k, split="folds"))
    for m in ("icnet", "statenet"):                                                       # E
        c = SPEC["finetune"][m]
        for t in c["targets"]:
            for arm in SPEC["finetune"]["arms"]:
                for k in S:
                    split = "seeds" if FT_UNIT[t].startswith("finch_") else None
                    out.append(Run(f"ft__{t}__{m}__{arm}__seed{k}", "E", "single", FT_UNIT[t], m, k, split=split,
                                   ft_arm=arm, after=c["source"].format(k=k)))
    for t in ("XL", "L"):          # NS1 from scratch at XL; at L: the reference of the failed-fit rule
        for k in S:
            out.append(Run(f"ns1f__icnet__t{t}__seed{k}", "E", "single", "ns1f", "icnet", k, tier=t))
    for u in SPEC["finch_seeds"]:
        for k in S:
            out.append(Run(f"finch__{u}__statenet__seed{k}", "E", "single", f"finch_{u}", "statenet", k, split="seeds"))
    return out


@functools.lru_cache(maxsize=1)
def _by_id() -> dict:
    return {r.id: r for r in _all()}


def runs(panel: Optional[str] = None) -> list[Run]:
    return [r for r in _by_id().values() if panel is None or r.panel == panel]


def run_ids(**kw) -> list[str]:
    return [r.id for r in runs(**kw)]


def parse(run_id: str) -> Run:
    if run_id not in _by_id():
        m = re.fullmatch(r"size__(\w+?)__\w+__t(\w+)__seed(\d)", run_id)
        hint = " (the benchmark-size runs are the benchmark's own)" if m and NATIVE.get(m.group(1)) == m.group(2) else ""
        raise ValueError(f"not a scaling run id: {run_id!r}{hint}")
    return _by_id()[run_id]
