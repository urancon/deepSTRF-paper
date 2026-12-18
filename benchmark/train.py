"""Train benchmark runs.

  python -m benchmark.train --list [--unit U] [--model M]     print run ids (L before LN)
  python -m benchmark.train RUN_ID [RUN_ID ...] [--smoke] [--out runs/benchmark] [--device D]

Each run writes <out>/<run id>/{best.pt, history.json, config.json}. A finished run (config.json
present) is skipped. LN runs need the L run of the same unit and seed in <out>.
"""
import argparse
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
    ap.add_argument("--out", default="runs/benchmark")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(run_ids(unit=a.unit, model=a.model)))
        return
    for rid in a.run_ids:
        r = parse(rid)
        out = Path(a.out) / r.id
        if (out / "config.json").exists():
            print(f"{r.id}: done, skipped", flush=True)
            continue
        warm = Path(a.out) / r.after if r.after else None
        print(f"----- {r.id}", flush=True)
        cfg = fit(r.unit, r.model, r.seed, out, smoke=a.smoke, warm_from=warm,
                  head_bn=r.head_bn, device=a.device, max_epochs=a.max_epochs)
        print(f"{r.id}: {cfg['epochs']} epochs, best {cfg['best_epoch']}, "
              f"{cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
