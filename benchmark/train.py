"""Train benchmark runs.

  python -m benchmark.train --list [--unit U] [--model M]     print run ids (L before LN)
  python -m benchmark.train RUN_ID [RUN_ID ...] [--smoke] [--max-epochs E] [--out DIR] [--device D]

Each run writes <out>/<run id>/{best.pt, history.json, config.json}; <out> is runs/benchmark,
or runs/smoke with --smoke. A finished run (config.json present) is skipped; one finished with
other --smoke / --max-epochs settings is refused. A killed run resumes from its last epoch.
LN runs need the finished L run of the same unit and seed in <out>.
"""
import argparse
import json
from pathlib import Path

from benchmark.runs import parse, run_ids
from common.train import fit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--unit")
    ap.add_argument("--model")
    ap.add_argument("--smoke", action="store_true", help="tiny data, 2 epochs (checks only)")
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="stop after this many epochs (a short check against the paper's curves)")
    ap.add_argument("--out", help="runs/benchmark (runs/smoke with --smoke)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(run_ids(unit=a.unit, model=a.model)))
        return
    root = Path(a.out or ("runs/smoke" if a.smoke else "runs/benchmark"))
    for rid in a.run_ids:
        r = parse(rid)
        out = root / r.id
        if (out / "config.json").exists():
            old = json.load(open(out / "config.json"))
            was = (bool(old.get("smoke")), old.get("max_epochs"))
            if was != (a.smoke, a.max_epochs):
                raise SystemExit(f"{r.id}: {out} holds a finished run with smoke={was[0]}, "
                                 f"max_epochs={was[1]}; use another --out or delete it")
            print(f"{r.id}: done, skipped", flush=True)
            continue
        warm = root / r.after if r.after else None
        print(f"----- {r.id}", flush=True)
        cfg = fit(r.unit, r.model, r.seed, out, smoke=a.smoke, warm_from=warm,
                  head_bn=r.head_bn, device=a.device, max_epochs=a.max_epochs)
        print(f"{r.id}: {cfg['epochs']} epochs, best {cfg['best_epoch']}, "
              f"{cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
