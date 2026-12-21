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


# ------------------------------------------------------------------ natural sounds: shuffles and tempo
# Each version is compared with its own clip's original. Id: r between the window-mean codes; aligned
# (Al): the original's response is put through the version's time map before a bin-by-bin r, so a
# response that follows the transformed sound scores 1. Stimulus bin k of a version maps to source bin
# k' of the original: shuffle k' = perm[k // L] L + k % L; tempo x a: k' = a k; bins whose source lies
# past the 750-ms excerpt are left out. Responses are read at k + d, d = the population's latency
# (0-100 ms), the one that maximises the aligned r of the 120-ms shuffle over the first 40 clips.
# Normalisation: Id (r - ref) / (1 - ref), ref = mean r between different clips' originals; Al per clip
# (same - other) / (1 - other), other = mean aligned r against the other clips' originals (same map).
from rsa.probes import NATURAL_VERSIONS, SHUFFLE_MS, TEMPO_OCT, tempo_name     # noqa: E402

N_SOUND = 150                 # 5-ms bins of the 750-ms sound
ONSET_BIN = 2                 # window bin of stimulus [0, 5) ms
LAT = range(0, 21)            # candidate latencies (bins)
LAT_CLIPS = 40


def source_time(version, perm):
    k = np.arange(N_SOUND, dtype=float)
    if version.startswith("shf"):
        L = int(version[3:]) // 5
        src = np.array(perm)[(k // L).astype(int)] * L + k % L
    elif version.startswith("tmp"):
        src = float(version[3:]) * k
    else:
        return None
    src[src > N_SOUND - 1] = np.nan
    return src


def _align_index(src, d, T):
    ok = np.isfinite(src) & (ONSET_BIN + d + np.arange(N_SOUND) < T)
    kv = ONSET_BIN + d + np.arange(N_SOUND)[ok]
    ks = np.clip(ONSET_BIN + d + src[ok], 0, T - 1)
    lo = np.floor(ks).astype(int)
    return kv, lo, np.minimum(lo + 1, T - 1), ks - lo


def aligned(Rv, Ro, src, d):
    """Rv (n, Tw) version response, Ro (..., n, Tw) original(s) -> (version bins, aligned original bins)."""
    kv, lo, hi, w = _align_index(src, d, Rv.shape[-1])
    return Rv[:, kv], Ro[..., lo] * (1 - w) + Ro[..., hi] * w


def _z(x):
    """z-score the last axis to unit norm."""
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).sum(-1, keepdims=True))


def corr_rows(A, B):
    return (_z(A) * _z(B)).sum(-1)


def fit_latency(O, V, srcs) -> int:
    """O, V (C, n, Tw) originals and their 120-ms shuffles, srcs their source maps -> latency (bins)."""
    score = []
    for d in LAT:
        r = [float(_z(a.ravel()) @ _z(b.ravel())) for o, v, s in zip(O, V, srcs) for a, b in [aligned(v, o, s, d)]]
        score.append(np.nanmean(r))
    return int(LAT[int(np.nanargmax(score))])


def natural_curves(X, names, perms, idx=None, versions=None, latency=None) -> dict:
    """Clip-mean normalised similarity of every version to its original, for one population.

    X (S, N, Tw) window responses of probes named '<clip>__<version>'; perms {clip: {shfL: perm}};
    idx = the population's neurons (all when None). latency in bins (fitted when None)."""
    pos = {n: i for i, n in enumerate(names)}
    clips = sorted({n.split("__")[0] for n in names})
    versions = [v for v in (versions or NATURAL_VERSIONS) if v != "orig"]
    sel = slice(None) if idx is None else np.asarray(idx)
    rows = lambda v: np.stack([np.asarray(X[pos[f"{c}__{v}"]], np.float64)[sel] for c in clips])  # noqa: E731
    O = rows("orig")
    oi, os_ = O.mean(-1), O.reshape(len(clips), -1)
    off = ~np.eye(len(clips), dtype=bool)
    ref_i = float(np.nanmean(pearson_matrix(oi.T)[off]))
    ref_s = float(np.nanmean(pearson_matrix(os_.T)[off]))
    src = {(c, v): source_time(v, perms[c].get(v)) for c in clips for v in versions}
    if latency is None:
        lat_clips = clips[:LAT_CLIPS]
        V120 = np.stack([np.asarray(X[pos[f"{c}__shf120"]], np.float64)[sel] for c in lat_clips])
        latency = fit_latency(O[:LAT_CLIPS], V120, [src[(c, "shf120")] if (c, "shf120") in src
                                                     else source_time("shf120", perms[c]["shf120"]) for c in lat_clips])
    out = dict(n_clips=len(clips), latency_ms=5 * latency, ref_Id=ref_i, ref_Sq=ref_s, Id={}, Sq={}, Al={})
    for v in versions:
        V = rows(v)
        ni = (corr_rows(oi, V.mean(-1)) - ref_i) / (1 - ref_i)
        ns = (corr_rows(os_, V.reshape(len(clips), -1)) - ref_s) / (1 - ref_s)
        al = np.full(len(clips), np.nan)
        for j, c in enumerate(clips):
            a, B = aligned(V[j], O, src[(c, v)], latency)          # B: every clip's original, aligned
            r = _z(B.reshape(len(clips), -1)) @ _z(a.ravel())
            other = r[np.arange(len(clips)) != j].mean()
            al[j] = (r[j] - other) / (1 - other)
        out["Id"][v], out["Sq"][v], out["Al"][v] = (float(np.nanmean(ni)), float(np.nanmean(ns)),
                                                    float(np.nanmean(al)))
    return out


def crossing(x, y, thr=0.5):
    """First x where y falls to thr moving along x (linear interpolation); x[0] if y[0] <= thr; None if
    never within the grid."""
    if not np.isfinite(y[0]):
        return None
    if y[0] <= thr:
        return float(x[0])
    for i in range(1, len(y)):
        if np.isfinite(y[i]) and y[i] <= thr:
            return float(x[i - 1] + (y[i - 1] - thr) * (x[i] - x[i - 1]) / (y[i - 1] - y[i]))
    return None


def breaks(curve, measure) -> dict:
    """Break points (log2 units) of one measure's clip-mean curve {version: value}: tempo slow-down and
    speed-up from the original (factor 1, similarity 1), shuffle from long to short segments (Al from
    375 ms: at 480 ms a single slot is usable)."""
    out = {}
    for name, sg in (("tmp_down", -1), ("tmp_up", 1)):
        x = [0.0] + [sg * o for o in TEMPO_OCT]
        y = [1.0] + [curve[tempo_name(sg * o)] for o in TEMPO_OCT]
        out[name] = dict(x=x, curve=y, break_log2=crossing(x, y))
    shf = SHUFFLE_MS[1:] if measure == "Al" else SHUFFLE_MS
    x = [float(np.log2(L)) for L in shf]
    y = [curve[f"shf{L}"] for L in shf]
    out["shf"] = dict(x=x, curve=y, break_log2=crossing(x, y))
    return out
