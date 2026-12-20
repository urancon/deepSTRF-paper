"""Score benchmark runs on their test sets.

  python -m benchmark.evaluate RUN_ID [RUN_ID ...] [--runs runs/benchmark] [--device D]
      -> <runs>/<run id>/neurons.csv  (one row per neuron: cell_id, area, in_aa1, snr,
         raw_cc, cc_norm; NaN outside the test cohort)
  python -m benchmark.evaluate --collect [--runs runs/benchmark] --out TABLE.csv.gz
      -> one table of every scored full run (smoke and --max-epochs runs left out), in the
         format of results/neurons.csv.gz
  python -m benchmark.evaluate --hub [--out hub_check.csv]
      -> scores the 18 published seed-0 models (Hugging Face, deepSTRF organisation) and
         compares them with results/neurons.csv.gz
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from benchmark.runs import parse
from common import data, score
from common.train import load_trained, pick_device

RESULTS = Path(__file__).with_name("results") / "neurons.csv.gz"
HUB = {  # repo -> (unit, model)
    "deepSTRF/statenet-ns1": ("ns1", "statenet"), "deepSTRF/statenet-aa2": ("aa2", "statenet"),
    "deepSTRF/statenet-aa4": ("aa4", "statenet"), "deepSTRF/statenet-le": ("le", "statenet"),
    "deepSTRF/statenet-nat4": ("nat4", "statenet"), "deepSTRF/icnet-nat4": ("nat4", "icnet"),
    "deepSTRF/statenet-espejo": ("espejo", "statenet"),
    "deepSTRF/icnet-wingert": ("wingert", "icnet"), "deepSTRF/icnet-downer": ("downer", "icnet"),
    "deepSTRF/statenet-ac1-wehr": ("ac1_wehr", "statenet"),
    "deepSTRF/icnet-ac1-wehr": ("ac1_wehr", "icnet_lin"),
    "deepSTRF/wingertcnn-ac1-asari-a1": ("ac1_asari", "wingertcnn"),
    "deepSTRF/icnet-ac1-asari-a1": ("ac1_asari", "icnet_lin"),
    "deepSTRF/statenet-ac1-asari-mgb": ("ac1_mgb", "statenet"),
    "deepSTRF/icnet-gosselin-ephys": ("gosselin_ephys", "icnet"),
    "deepSTRF/transformer-gosselin-2p": ("gosselin_ac", "transformer_windowed"),
    "deepSTRF/icnet-bagur-ephys": ("bagur_ephys", "icnet"),
    "deepSTRF/transformer-bagur-2p": ("bagur_2p", "transformer_windowed"),
}


def evaluate_run(run_dir: Path, device: str) -> pd.DataFrame:
    cfg = json.load(open(run_dir / "config.json"))
    u = data.build(cfg["unit"], cfg["seed"], smoke=cfg["smoke"],
                   waveform=cfg["audio_fs"] is not None)
    m = load_trained(cfg, torch.load(run_dir / "best.pt", map_location="cpu"), u)
    df = score.score(m, u, device=device)
    df.insert(0, "seed", cfg["seed"])
    df.insert(0, "model", cfg["model"])
    df.insert(0, "unit", cfg["unit"])
    df.to_csv(run_dir / "neurons.csv", index=False)
    return df


class _Unscaled(torch.nn.Module):
    """Hub models carry the input scaling in their first layer: they take raw spectrograms."""
    def __init__(self, m, scale):
        super().__init__()
        self.m, self.scale = m, scale

    def forward(self, x):
        return self.m(x if self.scale is None else x * self.scale)


def check_hub(device: str) -> pd.DataFrame:
    import deepSTRF.models.audio as A
    ref = pd.read_csv(RESULTS)
    rows = []
    for repo, (unit, model) in HUB.items():
        u = data.build(unit, 0, waveform=model.startswith("icnet"))
        cls = {"statenet": A.StateNet, "icnet": A.ICNet, "icnet_lin": A.ICNet,
               "wingertcnn": A.WingertCNN, "transformer_windowed": A.Transformer}[model]
        m = cls.from_pretrained(repo, map_location="cpu")
        net = _Unscaled(m, u.stim_scale)
        if u.frame_pool is not None:
            from common.train import FramePooled
            net = FramePooled(net, u.frame_pool)
        got = score.score(net, u, device=device)
        r = ref[(ref.unit == unit) & (ref.model == model) & (ref.seed == 0)]
        j = got.merge(r, on="cell_id", suffixes=("", "_ref"))
        d = (j.cc_norm - j.cc_norm_ref).abs()
        rows.append(dict(repo=repo, unit=unit, model=model, n=len(j), n_ref=len(r),
                         median_cc_norm=got.cc_norm.median(),
                         median_cc_norm_ref=r.cc_norm.median(),
                         median_abs_diff=d.median(), max_abs_diff=d.max()))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_ids", nargs="*")
    ap.add_argument("--runs", default="runs/benchmark")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--hub", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    if a.hub:
        check_hub(device).to_csv(a.out or "hub_check.csv", index=False)
        return
    if a.collect:
        if not a.out:
            ap.error("--collect needs --out")
        tabs = []
        for p in sorted(Path(a.runs).glob("*/neurons.csv")):
            cfg = json.load(open(p.parent / "config.json"))
            if cfg.get("smoke") or cfg.get("max_epochs") is not None:
                print(f"{p.parent.name}: smoke or --max-epochs run, left out", flush=True)
                continue
            tabs.append(pd.read_csv(p))
        if not tabs:
            raise SystemExit(f"no scored full runs in {a.runs}")
        pd.concat(tabs).to_csv(a.out, index=False, float_format="%.6g")
        return
    for rid in a.run_ids:
        parse(rid)
        df = evaluate_run(Path(a.runs) / rid, device)
        print(f"{rid}: median cc_norm {df.cc_norm.median():.4f} "
              f"over {int(df.cc_norm.notna().sum())} neurons", flush=True)


if __name__ == "__main__":
    main()
