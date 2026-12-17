"""The benchmark's run list (runs.yaml) and run ids."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from common.models import model_for

SPEC = yaml.safe_load(open(Path(__file__).with_name("runs.yaml")))


@dataclass(frozen=True)
class Run:
    unit: str
    model: str
    seed: int
    head_bn: bool = False
    after: Optional[str] = None       # run id whose output this run starts from (LN <- L)

    @property
    def id(self) -> str:
        return f"{self.unit}__{self.model}__seed{self.seed}"


def _run(unit: str, model: str, seed: int) -> Run:
    model = model_for(unit, model)
    opts = SPEC["options"].get(f"{unit}__{model}", {})
    after = f"{unit}__linear__seed{seed}" if model == "linearnonlinear" else None
    return Run(unit, model, seed, head_bn=bool(opts.get("head_bn")), after=after)


def runs(unit: Optional[str] = None, model: Optional[str] = None) -> list[Run]:
    out = [_run(u, m, s) for u in SPEC["units"] for s in SPEC["seeds"] for m in SPEC["models"]]
    return [r for r in out if (unit is None or r.unit == unit)
            and (model is None or r.model in (model, model_for(r.unit, model)))]


def run_ids(**kw) -> list[str]:
    return [r.id for r in runs(**kw)]


def parse(run_id: str) -> Run:
    unit, model, seed = run_id.split("__")
    r = _run(unit, model, int(seed.removeprefix("seed")))
    if r.id != run_id:
        raise ValueError(f"not a benchmark run id: {run_id!r}")
    return r
