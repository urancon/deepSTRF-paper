"""Regenerate the RSA figure's numbers.

  python -m rsa.evaluate probes  [--probes runs/rsa/probes]
  python -m rsa.evaluate predict [--runs runs/benchmark] [--units U ...] [--seeds 0 1 2 3 4]
  python -m rsa.evaluate tables  [--preds runs/rsa/preds/benchmark] [--out rsa/results]

probes   writes the 128 family sounds per species and the 100 natural clips x 29 versions (about 2 GB;
         ESC-50 and InsectSet459 recordings are read or downloaded, see rsa/sources.py).
predict  seed-mean predictions of the five StateNets of each unit (best-on-val weights, full benchmark
         runs only) on the family probes, the natural probes (ephys units) and, for bagur_ephys, its 18
         kept test sounds plus the two raster examples; cached in runs/rsa/preds/<runs folder name>/.
tables   the small result tables (long format) the figure is drawn from.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsa import analysis, predict, probes

NATURAL_UNITS = ("bagur_ephys", "gosselin_ephys", "aa2")
SPECIES = {"aa2": "finch"}
RASTER_EXAMPLES = ("Up24kHz", "Sin3Hz24kHz")
PANEL_C = ("CN (G)", "IC (G)", "IC (B)", "TH (B)", "MLd", "OV", "Field L", "CM")
NATURAL_REFERENCES = {"mouse (Bagur calibration)": "bagur_ephys", "AA2 input (mel)": "aa2"}


def species(unit):
    return SPECIES.get(unit, "mouse")


def write_probes(root):
    root = Path(root)
    if not (root / "families" / "finch" / "meta.json").exists():
        probes.write_families(root / "families")
    if not (root / "natural" / "finch" / "meta.json").exists():
        probes.write_natural(root / "natural")


def run_predict(runs, units, seeds, device, probe_root, pred_root):
    pred_root = Path(pred_root)
    for unit in units:
        sets = ["families"] + (["natural"] if unit in NATURAL_UNITS else [])
        for s in sets:
            r = predict.seed_mean(unit, Path(probe_root) / s / species(unit), runs=runs, seeds=seeds,
                                  device=device, cache=pred_root / f"{unit}__{s}")
            print(f"{unit} {s}: {r['X'].shape}", flush=True)
        if unit == "bagur_ephys":
            names = analysis.kept_test() + list(RASTER_EXAMPLES)
            predict.seed_mean_dataset(unit, names, runs=runs, seeds=seeds, device=device,
                                      cache=pred_root / f"{unit}__panel_a")
            print(f"{unit} panel A: {len(names)} sounds", flush=True)


def _rows(**cols):
    return pd.DataFrame(cols)


def tables(pred_root, probe_root, out, references=tuple(analysis.REFERENCES)):
    pred_root, probe_root, out = Path(pred_root), Path(probe_root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    perms = {c["clip"]: c["perms"] for c in probes.natural_clips()}
    gaps, curves, brk, pops = [], [], [], []
    loaded = {}

    def pred(unit, s):
        key = (unit, s)
        if key not in loaded:
            d = pred_root / f"{unit}__{s}"
            loaded[key] = predict.load(d) if (d / "meta.json").exists() else None
        return loaded[key]

    def add_natural(label, X, names, idx):
        r = analysis.natural_curves(X, names, perms, idx)
        for m in ("Id", "Sq", "Al"):
            curves.extend(dict(population=label, version=v, measure=m, value=x) for v, x in r[m].items())
            if m != "Sq":
                for path, b in analysis.breaks(r[m], m).items():
                    brk.append(dict(population=label, measure=m, path=path, break_log2=b["break_log2"]))
        return r

    for label, p in analysis.POPULATIONS.items():
        f = pred(p["unit"], "families")
        if f is None:
            continue
        idx = analysis.population(f, label)
        if len(idx) == 0:
            continue
        row = dict(population=label, unit=p["unit"], n=len(idx), latency_ms=None)
        for fam, g in analysis.family_gaps(f, label).items():
            gaps.extend(dict(population=label, family=fam, measure=m, value=g[m]) for m in ("Id", "Sq", "gap"))
        nat = pred(p["unit"], "natural")
        if label in PANEL_C and nat is not None:
            r = add_natural(label, nat["X"], nat["names"], analysis.population(nat, label))
            row["latency_ms"] = r["latency_ms"]
        pops.append(row)
        print(f"{label}: n {len(idx)}", flush=True)

    controls = []
    for ref in references:
        unit = analysis.REFERENCES[ref]
        frames = predict.cached_frames(pred_root / f"{unit}__families")
        for fam, g in analysis.sound_gaps(unit, probe_root / "families" / species(unit), frames).items():
            controls.extend(dict(reference=ref, family=fam, measure=m, value=g[m]) for m in ("Id", "Sq", "gap"))
        if ref in NATURAL_REFERENCES:
            names, X = analysis.sound_input(unit, probe_root / "natural" / species(unit))
            r = add_natural(ref, X, names, None)
            pops.append(dict(population=ref, unit=unit, n=X.shape[1], latency_ms=r["latency_ms"]))
        print(f"sound control {ref}", flush=True)

    pd.DataFrame(gaps, columns=["population", "family", "measure", "value"]).to_csv(out / "family_gaps.csv", index=False)
    pd.DataFrame(curves, columns=["population", "version", "measure", "value"]).to_csv(out / "natural_curves.csv",
                                                                                      index=False)
    pd.DataFrame(brk, columns=["population", "measure", "path", "break_log2"]).to_csv(out / "breaks.csv", index=False)
    pd.DataFrame(pops, columns=["population", "unit", "n", "latency_ms"]).to_csv(out / "populations.csv", index=False)
    if references:
        pd.DataFrame(controls, columns=["reference", "family", "measure", "value"]).to_csv(
            out / "sound_controls.csv", index=False)
    pa = pred("bagur_ephys", "panel_a")
    if pa is not None:
        a = analysis.panel_a(pa, analysis.kept_test())
        ic = np.nonzero(np.asarray(pa["area"]) == "IC")[0]
        X = np.asarray(pa["X"])
        rnd = lambda M: np.round(np.asarray(M, np.float64), 5).tolist()          # noqa: E731
        doc = dict(population="IC (B)", sounds=a["names"], Id=rnd(a["Id"]), Sq=rnd(a["Sq"]),
                   mean_Id=a["mean_Id"], mean_Sq=a["mean_Sq"], gap=a["gap"], t=list(pa["t"]),
                   rasters={n: rnd(X[pa["names"].index(n)][ic]) for n in RASTER_EXAMPLES})
        (out / "panel_a.json").write_text(json.dumps(doc))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=("probes", "predict", "tables"))
    ap.add_argument("--probes", default="runs/rsa/probes")
    ap.add_argument("--runs", default="runs/benchmark")
    ap.add_argument("--preds", help="prediction cache (default runs/rsa/preds/<runs folder name>)")
    ap.add_argument("--units", nargs="+", default=list(predict.UNITS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="rsa/results")
    a = ap.parse_args(argv)
    preds = Path(a.preds or Path("runs/rsa/preds") / Path(a.runs).name)
    if a.step == "probes":
        write_probes(a.probes)
    elif a.step == "predict":
        run_predict(a.runs, a.units, a.seeds, a.device, a.probes, preds)
    else:
        tables(preds, a.probes, a.out)


if __name__ == "__main__":
    main()
