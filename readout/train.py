"""Train the readout figure's joint model.

  python -m readout.train --list
  python -m readout.train joint4__icnet__seed0 [--smoke] [--max-epochs E] [--out DIR] [--device D]

Writes <out>/<run id>/{best.pt, history.json, config.json}; <out> is runs/benchmark, or runs/smoke with --smoke.
A finished run (config.json present) is skipped; one finished with other --smoke / --max-epochs settings is
refused. A killed run resumes from its last epoch. ICNet trains on CUDA or CPU, never on MPS (wrong conv1d
gradients). The paper's run took 985 min (88 epochs) on one A100 and needs about 30 GB of host memory.
"""
import argparse
import json
from pathlib import Path

import yaml

from common.train import fit_joint

RUNS = yaml.safe_load(open(Path(__file__).with_name("runs.yaml")))["runs"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="4 / 2 / 2 sounds per dataset, 2 epochs (checks only)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--out", help="runs/benchmark (runs/smoke with --smoke)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(RUNS))
        return
    root = Path(a.out or ("runs/smoke" if a.smoke else "runs/benchmark"))
    for rid in a.run_ids:
        if rid not in RUNS:
            raise SystemExit(f"unknown run {rid!r}; runs are {RUNS}")
        arm, model, seed = rid.split("__")
        out = root / rid
        if (out / "config.json").exists():
            old = json.load(open(out / "config.json"))
            was = (bool(old.get("smoke")), old.get("max_epochs"))
            if was != (a.smoke, a.max_epochs):
                raise SystemExit(f"{rid}: {out} holds a finished run with smoke={was[0]}, max_epochs={was[1]}; "
                                 f"use another --out or delete it")
            print(f"{rid}: done, skipped", flush=True)
            continue
        print(f"----- {rid}", flush=True)
        cfg = fit_joint(arm, model, int(seed[4:]), out, smoke=a.smoke, device=a.device, max_epochs=a.max_epochs)
        print(f"{rid}: {cfg['epochs']} epochs, best {cfg['best_epoch']}, {cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
