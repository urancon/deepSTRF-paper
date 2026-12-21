"""Time-averaged and time-resolved population codes of the probe responses.

For a set of S sounds and a population of n neurons read on Bagur's window (W: S x n x Tw):
  Id  time-averaged code: one vector per sound, each neuron's mean response over the window;
  Sq  time-resolved code: one vector per sound, neurons x window bins;
each summarised by the mean Pearson r between different sounds; gap = Id - Sq (pairs where both are
defined). A positive gap: sounds are told apart better by when the neurons respond than by how much.
Sound controls treat the model input as a population: one frequency band = one neuron, the same
pre-stimulus subtraction, frames and window as the populations they are compared with.
"""
import json
from pathlib import Path

import numpy as np

from rsa import frontend

GATE_SNR = 0.01
FIELD_L = ("L2a", "L2b", "L1", "L3", "L")
POPULATIONS = {
    "IC 2p": dict(unit="bagur_2p", areas=("IC",)),
    "TH 2p": dict(unit="bagur_2p", areas=("TH",)),
    "AC 2p": dict(unit="bagur_2p", areas=("AC",)),
    "AC 2p (G)": dict(unit="gosselin_ac", areas=("AC",), gated=True),
    "CN (G)": dict(unit="gosselin_ephys", areas=("CN",), gated=True),
    "IC (G)": dict(unit="gosselin_ephys", areas=("IC",), gated=True),
    "IC (B)": dict(unit="bagur_ephys", areas=("IC",)),
    "TH (B)": dict(unit="bagur_ephys", areas=("TH",)),
    "MLd": dict(unit="aa2", areas=("mld",)),
    "OV": dict(unit="aa2", areas=("OV",)),
    "Field L": dict(unit="aa2", areas=FIELD_L),
    "CM": dict(unit="aa2", areas=("CM",)),
}
# sound controls: the unit whose input (and frames) stands for the sounds
REFERENCES = {"mouse 2p (Bagur frames)": "bagur_2p", "AC 2p (G) (Gosselin frames)": "gosselin_ac",
              "mouse (Gosselin calibration)": "gosselin_ephys", "mouse (Bagur calibration)": "bagur_ephys",
              "AA2 input (mel)": "aa2"}
SOUND_REFERENCE = {"IC 2p": "mouse 2p (Bagur frames)", "TH 2p": "mouse 2p (Bagur frames)",
                   "AC 2p": "mouse 2p (Bagur frames)", "AC 2p (G)": "AC 2p (G) (Gosselin frames)",
                   "CN (G)": "mouse (Gosselin calibration)", "IC (G)": "mouse (Gosselin calibration)",
                   "IC (B)": "mouse (Bagur calibration)", "TH (B)": "mouse (Bagur calibration)",
                   "MLd": "AA2 input (mel)", "OV": "AA2 input (mel)", "Field L": "AA2 input (mel)",
                   "CM": "AA2 input (mel)"}
FAMILIES = ("spectral", "temporal", "both", "distinct")
KEPT_TEST = Path(__file__).with_name("bagur_kept_test.json")


def pearson_matrix(V) -> np.ndarray:
    """V (D, S) -> S x S Pearson r between columns, NaN diagonal (and NaN for flat columns)."""
    Z = V - V.mean(0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = Z / np.linalg.norm(Z, axis=0, keepdims=True)
    M = Z.T @ Z
    np.fill_diagonal(M, np.nan)
    return M


def codes(W):
    """W (S, n, Tw) -> (Id, Sq) S x S matrices."""
    S, n, T = W.shape
    W = np.asarray(W, dtype=np.float64)
    return pearson_matrix(W.mean(-1).T), pearson_matrix(W.reshape(S, n * T).T)


def gap(W) -> dict:
    I, Q = codes(W)
    ok = np.isfinite(I) & np.isfinite(Q)
    Id, Sq = float(I[ok].mean()), float(Q[ok].mean())
    return dict(Id=Id, Sq=Sq, gap=Id - Sq)


def population(pred, label) -> np.ndarray:
    """Indices of a population's neurons in a prediction (area match; Gosselin: SNR >= 0.01)."""
    p = POPULATIONS[label]
    keep = np.isin(np.asarray(pred["area"]), p["areas"])
    if p.get("gated"):
        keep &= np.asarray(pred["snr"], dtype=np.float64) >= GATE_SNR
    return np.nonzero(keep)[0]


def family_of(names):
    return np.array([n.split("_")[0] for n in names])


def family_gaps(pred, label) -> dict:
    """{family: gap dict} of one population on the family probes."""
    idx = population(pred, label)
    fam = family_of(pred["names"])
    X = np.asarray(pred["X"])
    return {f: gap(X[fam == f][:, idx]) for f in FAMILIES}


def sound_input(unit, probe_dir, frames=None):
    """Model input of every probe as a population (S, bands, window), plus names. Imaging units go
    through their frames: frames = predict.frames(unit, u) (built from the dataset when None)."""
    probe_dir = Path(probe_dir)
    pm = json.loads((probe_dir / "meta.json").read_text())
    names, fs = [s["name"] for s in pm["sounds"]], int(pm["fs"])
    n = frontend.n_fine(unit)
    t5 = frontend.t5()[:n]
    if unit in ("bagur_2p", "gosselin_ac"):
        if frames is None:
            from common import data
            from rsa import predict
            frames = predict.frames(unit, data.build(unit, 0) if unit == "bagur_2p" else None)
        W, t = frames
    else:
        W, t = None, t5
    a, b = frontend.window(t)
    X = []
    for nm in names:
        x = frontend.unit_input(unit, frontend.trial(np.load(probe_dir / f"{nm}.npy").astype(np.float64), fs),
                                fs)[:, :n]
        x = x - x[:, t5 <= 0].mean(-1, keepdims=True)
        X.append((x if W is None else x @ W.T)[:, a:b + 1])
    return names, np.stack(X)


def sound_gaps(unit, probe_dir, frames=None) -> dict:
    names, X = sound_input(unit, probe_dir, frames)
    fam = family_of(names)
    return {f: gap(X[fam == f]) for f in FAMILIES}


def panel_a(pred, kept_names, areas=("IC",)) -> dict:
    """Id / Sq / difference matrices of a population on the kept test sounds, and their means."""
    pos = {n: i for i, n in enumerate(pred["names"])}
    rows = [pos[n] for n in kept_names]
    neu = np.nonzero(np.isin(np.asarray(pred["area"]), areas))[0]
    W = np.asarray(pred["X"])[rows][:, neu]
    I, Q = codes(W)
    g = gap(W)
    return dict(names=list(kept_names), Id=I, Sq=Q, diff=I - Q, mean_Id=g["Id"], mean_Sq=g["Sq"], gap=g["gap"])


def kept_test() -> list:
    return json.loads(KEPT_TEST.read_text())["kept"]
