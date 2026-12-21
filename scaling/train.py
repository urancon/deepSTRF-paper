"""Train runs of the scaling figure.

  python -m scaling.train --list [--panel A|B|D|E]
  python -m scaling.train RUN_ID [RUN_ID ...] [--smoke] [--max-epochs E] [--out DIR] [--benchmark DIR] [--device D]

Writes <out>/<run id>/{best.pt, history.json, config.json}; <out> is runs/scaling (runs/smoke with --smoke).
Fine-tuning runs start from their source's best.pt: 'benchmark:<id>' in --benchmark (runs/benchmark, i.e. the
benchmark's ICNet on Wingert, trained with python -m benchmark.train), any other source in <out>; a missing
source stops the run. A finished run is skipped; one finished with other --smoke / --max-epochs settings is
refused; a killed run resumes. Run ids and compute: scaling/runs.yaml (about 1,050 A100-hours of paper runs in
all, 790 of them the ferret joint fits of panel D, most of it the combinations with Wingert).
"""
import argparse
import json
from pathlib import Path

from common.train import fit, fit_joint
from scaling import runs


def source_dir(after: str, out: Path, bench: Path) -> Path:
    return bench / after.split(":", 1)[1] if after.startswith("benchmark:") else out / after


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--panel", choices=["A", "B", "D", "E"])
    ap.add_argument("--smoke", action="store_true", help="a few sounds and neurons, 2 epochs (checks only)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--out", help="runs/scaling (runs/smoke with --smoke)")
    ap.add_argument("--benchmark", "--sources", dest="bench", help="folder of the benchmark runs (runs/benchmark)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(runs.run_ids(panel=a.panel)))
        return
    root = Path(a.out or ("runs/smoke" if a.smoke else "runs/scaling"))
    bench = Path(a.bench or ("runs/smoke" if a.smoke else "runs/benchmark"))
    for rid in a.run_ids:
        try:
            r = runs.parse(rid)
        except ValueError as e:
            raise SystemExit(f"unknown run: {e}")
        out = root / rid
        if (out / "config.json").exists():
            old = json.load(open(out / "config.json"))
            was = (bool(old.get("smoke")), old.get("max_epochs"))
            if was != (a.smoke, a.max_epochs):
                raise SystemExit(f"{rid}: {out} holds a finished run with smoke={was[0]}, max_epochs={was[1]}; "
                                 f"use another --out or delete it")
            print(f"{rid}: done, skipped", flush=True)
            continue
        kw = r.fit_kwargs()
        if "finetune" in kw:
            src = source_dir(r.after, root, bench)
            if not (src / "best.pt").exists():
                raise SystemExit(f"{rid}: source {r.after} not trained yet ({src}/best.pt missing)")
            kw["finetune"]["source"] = str(src)
        print(f"----- {rid}", flush=True)
        if r.kind == "joint":
            cfg = fit_joint(r.arm, r.model, r.seed, out, smoke=a.smoke, device=a.device, max_epochs=a.max_epochs)
        else:
            cfg = fit(r.unit, r.model, r.seed, out, smoke=a.smoke, device=a.device, max_epochs=a.max_epochs, **kw)
        print(f"{rid}: {cfg['epochs']} epochs, best {cfg['best_epoch']}, {cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
