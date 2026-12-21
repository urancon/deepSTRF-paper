"""Probe sounds of the RSA figure, regenerated deterministically.

Synthetic families: every sound lasts 500 ms, has 5-ms cos^2 ramps and an RMS level of 65 dB SPL,
and is rendered in a 3-octave band per species (mouse 4-32 kHz at 192 kHz, zebra finch 1-8 kHz at
48 kHz). The same abstract sound (octave positions, timing, random seeds) is rendered for both.
  spectral : differ in spectrum only, flat envelope (9 tones, 12 third-octave and 11 one-octave
             pink noise bands).
  temporal : differ in envelope only; pink noise over the whole band, own frozen token per sound
             (sinusoidal AM, damped / ramped, gaps, regular and Poisson burst trains, level ramps).
  both     : random mixtures of 3-7 tone pips, third-octave bursts and log FM sweeps.
  distinct : sound k is confined to its own 3/32-octave band (32 bands tile the 3 octaves) and has
             its own random pattern of 3-7 pink-noise bursts. The paper figure's "both" is this family.
Pink noise: random phases, power density 1/f inside the band, zero outside. Sounds are in pascals,
t = 0 at onset.
"""
import json
from pathlib import Path

import numpy as np

P0 = 20e-6
LEVEL_DB = 65.0
DUR = 0.5
RAMP = 0.005
OCT = 3.0
SPECIES = {"mouse": (4000.0, 192000), "finch": (1000.0, 48000)}   # (lowest frequency, sampling rate)
FAMILY_SEED = {"spectral": 1, "temporal": 2, "both": 3, "distinct": 4}


def ramp(n, fs, r=RAMP):
    w = np.ones(n)
    k = min(int(r * fs), n // 2)
    if k > 0:
        h = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        w[:k], w[-k:] = h, h[::-1]
    return w


def pink(n, fs, f1, f2, rng):
    f = np.fft.rfftfreq(n, 1 / fs)
    amp = np.where((f >= f1) & (f <= f2), 1 / np.sqrt(np.maximum(f, 1.0)), 0.0)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(len(f))), n)
    return x / np.sqrt(np.mean(x ** 2))


def tone(n, fs, f):
    return np.sqrt(2) * np.sin(2 * np.pi * f * np.arange(n) / fs)


def sweep(n, fs, fa, fb):
    t = np.arange(n) / fs
    k = np.log(fb / fa) / (n / fs)
    ph = 2 * np.pi * fa * (np.exp(k * t) - 1) / k if abs(k) > 1e-9 else 2 * np.pi * fa * t
    return np.sqrt(2) * np.sin(ph)


def to_pa(x, fs, level_db=LEVEL_DB):
    x = x * ramp(len(x), fs)
    return x / np.sqrt(np.mean(x ** 2)) * P0 * 10 ** (level_db / 20)


# ------------------------------------------------------------------ specs
def _spectral():
    s = [dict(kind="tone", o=0.16 + 0.323 * k) for k in range(9)]
    s += [dict(kind="noise", o=float(c), w=1 / 3) for c in np.linspace(1 / 6, OCT - 1 / 6, 12)]
    s += [dict(kind="noise", o=float(c), w=1.0) for c in np.linspace(0.5, OCT - 0.5, 11)]
    return s


def _temporal():
    s = [dict(kind="am", rate=r) for r in (2, 4, 8, 16, 32, 64)]
    s += [dict(kind=k, half=h) for k in ("damped", "ramped") for h in (0.0125, 0.025, 0.05)]
    s += [dict(kind="gap", at=a) for a in (0.1, 0.2, 0.3, 0.4)]
    s += [dict(kind="train", rate=r) for r in (4, 8, 16, 32)]
    s += [dict(kind="poisson", token=i) for i in range(4)]
    s += [dict(kind=k, over=d) for k in ("rise", "fall") for d in (0.05, 0.15, 0.3, 0.5)]
    return s


def _both():
    rng = np.random.default_rng(1234)
    specs = []
    for _ in range(32):
        els = []
        for _ in range(rng.integers(3, 8)):
            kind = rng.choice(["pip", "burst", "sweep"])
            on = float(rng.uniform(0, 0.45))
            el = dict(kind=str(kind), on=on, dur=float(min(rng.uniform(0.02, 0.2), DUR - on)),
                      gain_db=float(rng.uniform(-10, 10)), o=float(rng.uniform(1 / 6, OCT - 1 / 6)))
            if kind == "sweep":
                el["o2"] = float(rng.uniform(0, OCT))
            els.append(el)
        specs.append(dict(kind="mix", elements=els))
    return specs


def _distinct():
    rng = np.random.default_rng(4321)
    w = OCT / 32
    bands = rng.permutation(32)
    specs = []
    for i in range(32):
        els = []
        for _ in range(rng.integers(3, 8)):
            on = float(rng.uniform(0, 0.45))
            els.append(dict(on=on, dur=float(min(rng.uniform(0.02, 0.2), DUR - on)),
                            gain_db=float(rng.uniform(-10, 10))))
        lo = float(bands[i] * w)
        specs.append(dict(kind="band", o_lo=lo, o_hi=lo + w, elements=els))
    return specs


def family_specs() -> dict:
    return {"spectral": _spectral(), "temporal": _temporal(), "both": _both(), "distinct": _distinct()}


# ------------------------------------------------------------------ rendering
def _envelope(spec, t, fs):
    k, n = spec["kind"], len(t)
    if k == "am":
        return 0.5 * (1 - np.cos(2 * np.pi * spec["rate"] * t))
    if k in ("damped", "ramped"):
        ph = np.mod(t, 0.1)
        lag = ph if k == "damped" else 0.1 - ph
        return np.exp(-lag * np.log(2) / spec["half"])
    if k == "gap":
        env = np.ones(n)
        env[int(spec["at"] * fs):int((spec["at"] + 0.05) * fs)] = 0
        m = int(0.005 * fs)
        return np.minimum(env, np.convolve(env, np.ones(m) / m, "same"))
    if k in ("train", "poisson"):
        if k == "train":
            ons = np.arange(0, DUR - 0.01, 1 / spec["rate"])
        else:
            ons = np.cumsum(np.random.default_rng(500 + spec["token"]).exponential(1 / 12, 40))
            ons = ons[ons < DUR - 0.01]
        env, m = np.zeros(n), int(0.01 * fs)
        for o in ons:
            a = int(o * fs)
            env[a:a + m] = np.maximum(env[a:a + m], ramp(m, fs, 0.002)[:len(env[a:a + m])])
        return env
    if k == "rise":
        return np.clip(t / spec["over"], 0, 1)
    return np.clip((DUR - t) / spec["over"], 0, 1)          # fall


def render(spec: dict, family: str, idx: int, f_lo: float, fs: int) -> np.ndarray:
    """One abstract sound in arbitrary units (before ramps and levelling)."""
    n = int(DUR * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(10000 * FAMILY_SEED[family] + idx)
    fo = lambda o: f_lo * 2 ** o                                    # noqa: E731
    if family == "spectral":
        if spec["kind"] == "tone":
            return tone(n, fs, fo(spec["o"]))
        return pink(n, fs, fo(spec["o"] - spec["w"] / 2), fo(spec["o"] + spec["w"] / 2), rng)
    if family == "temporal":
        return pink(n, fs, f_lo, f_lo * 2 ** OCT, rng) * _envelope(spec, t, fs)
    y = np.zeros(n)
    for el in spec["elements"]:
        m, a = int(el["dur"] * fs), int(el["on"] * fs)
        if family == "distinct":
            s = pink(m, fs, fo(spec["o_lo"]), fo(spec["o_hi"]), rng)
        elif el["kind"] == "pip":
            s = tone(m, fs, fo(el["o"]))
        elif el["kind"] == "burst":
            s = pink(m, fs, fo(el["o"] - 1 / 6), fo(el["o"] + 1 / 6), rng)
        else:
            s = sweep(m, fs, fo(el["o"]), fo(el["o2"]))
        y[a:a + m] += s * ramp(m, fs) * 10 ** (el["gain_db"] / 20)
    return y


def _named(specs):
    return [(f"{fam}_{i:02d}_{s['kind']}", fam, i, s) for fam, ss in specs.items() for i, s in enumerate(ss)]


def render_family(species: str) -> dict:
    """{name: float32 waveform in Pa} for the 128 family sounds of one species."""
    f_lo, fs = SPECIES[species]
    return {name: to_pa(render(s, fam, i, f_lo, fs), fs).astype(np.float32)
            for name, fam, i, s in _named(family_specs())}


def write_families(out) -> None:
    """<out>/<species>/<name>.npy + meta.json (fs, sounds: [{name, family, spec}])."""
    specs = family_specs()
    for sp, (f_lo, fs) in SPECIES.items():
        d = Path(out) / sp
        d.mkdir(parents=True, exist_ok=True)
        for name, x in render_family(sp).items():
            np.save(d / f"{name}.npy", x)
        meta = dict(species=sp, fs=fs, f_lo=f_lo, level_db_spl=LEVEL_DB, duration_s=DUR,
                    sounds=[dict(name=n, family=fam, spec=s) for n, fam, _, s in _named(specs)])
        (d / "meta.json").write_text(json.dumps(meta, indent=1))


# ------------------------------------------------------------------ natural probes (subset S, 2-8 kHz)
# 100 clips shared by both species (86 ESC-50, 14 InsectSet459), band-passed to 2-8 kHz before any
# transformation. The clip list, onsets and shuffle permutations are frozen in natural_clips.json.
# Versions (750 ms): orig; shf<L>: L-ms segments permuted (stored permutation), timing exact, 5-ms
# sin^2 crossfades (2 ms for L < 30 ms); tmp<a>: tempo x a with pitch kept (phase vocoder).
# All processing at 192 kHz; 5-ms ramps, RMS 65 dB SPL; finch copies are resampled to 48 kHz without
# re-levelling.
NAT_FS = 192000
NAT_DUR = 0.75
NAT_BAND = (2000.0, 8000.0)
NAT_EXCERPT_S = 3.1                 # source used from the onset (tempo x 4 consumes 3 s)
SHUFFLE_MS = (480, 375, 300, 240, 120, 60, 30, 20, 15, 10)
TEMPO_OCT = (1 / 24, 1 / 12, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 1, 3 / 2, 2)
SPECIES_FS = {"mouse": 192000, "finch": 48000}
CLIPS_JSON = Path(__file__).with_name("natural_clips.json")


def _fname(a):
    return f"{a:.3g}"


def tempo_name(octaves: float) -> str:
    return f"tmp{_fname(2.0 ** octaves)}"


NATURAL_VERSIONS = (["orig"] + [f"shf{L}" for L in SHUFFLE_MS]
                    + [tempo_name(s * o) for o in TEMPO_OCT for s in (-1, 1)])


def natural_clips() -> list:
    return json.loads(CLIPS_JSON.read_text())


def _resample(x, a, b):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(a), int(b))
    return resample_poly(x, int(b) // g, int(a) // g)


def _bandpass(x):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, NAT_BAND, btype="band", fs=NAT_FS, output="sos"), x)


def _fit(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def stretch(x, a):
    """Phase vocoder (torchaudio TimeStretch, n_fft 4096, hop 1024): duration x a, pitch kept."""
    import torch
    import torchaudio
    n_fft, hop = 4096, 1024
    win = torch.hann_window(n_fft, dtype=torch.float64)
    X = torch.stft(torch.from_numpy(np.ascontiguousarray(x)), n_fft, hop, window=win, return_complex=True)
    ts = torchaudio.transforms.TimeStretch(hop_length=hop, n_freq=n_fft // 2 + 1, fixed_rate=1.0 / a).double()
    return torch.istft(ts(X[None])[0], n_fft, hop, window=win, length=int(round(len(x) * a))).numpy()


def shuffle(x, L_ms, perm, n):
    """Timing-exact segment shuffle: output slot p = [p L, (p + 1) L) holds source segment perm[p] of
    x[0 : m L); each segment carries xf extra source samples that crossfade into the next slot."""
    L = int(L_ms * NAT_FS / 1000)
    xf = int((0.005 if L_ms >= 30 else 0.002) * NAT_FS)
    fade = np.sin(np.linspace(0, np.pi / 2, xf)) ** 2
    y = np.zeros(len(perm) * L + xf)
    for p, j in enumerate(perm):
        seg = _fit(x[j * L:(j + 1) * L + xf], L + xf).copy()
        if p > 0:
            seg[:xf] *= fade
        seg[L:] *= fade[::-1]
        y[p * L:(p + 1) * L + xf] += seg
    return y[:n]


def _ramp_level(x):
    k = int(RAMP * NAT_FS)
    w = np.ones(len(x))
    h = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    w[:k], w[-k:] = h, h[::-1]
    x = x * w
    return x / np.sqrt(np.mean(x ** 2)) * P0 * 10 ** (LEVEL_DB / 20)


def _excerpt(clip, audio=None):
    from rsa import sources
    if audio is None:
        try:
            audio = sources.audio(clip["src"], clip["file"])
        except FileNotFoundError as e:
            raise FileNotFoundError(f"natural probe {clip['clip']}: {e}") from None
    x, sr = audio
    x = _bandpass(_resample(np.asarray(x, dtype=np.float64), sr, NAT_FS))
    s0 = int(round(clip["onset_s"] * NAT_FS))
    if len(x) - s0 < int(3.0 * NAT_FS):
        raise ValueError(f"natural probe {clip['clip']}: onset {clip['onset_s']} s leaves "
                         f"{(len(x) - s0) / NAT_FS:.2f} s of source, 3 s needed")
    return x[s0:s0 + int(NAT_EXCERPT_S * NAT_FS)]


_TEMPO = {tempo_name(s * o): 2.0 ** (s * o) for o in TEMPO_OCT for s in (-1, 1)}


def _versions_pa(clip, audio=None) -> dict:
    """{version: float64 waveform in Pa at 192 kHz}, ramped and levelled."""
    x = _excerpt(clip, audio)
    n = int(NAT_DUR * NAT_FS)
    V = {"orig": x[:n].copy()}
    for L in SHUFFLE_MS:
        V[f"shf{L}"] = shuffle(x, L, clip["perms"][f"shf{L}"], n)
    for v, a in _TEMPO.items():
        m = int(round(n * a))                                     # tempo x a: m source samples -> n
        V[v] = _fit(stretch(x[:m], n / m), n)
    return {v: _ramp_level(V[v]) for v in NATURAL_VERSIONS}


def _for_species(V, species):
    fs = SPECIES_FS[species]
    return {v: (y if fs == NAT_FS else _resample(y, NAT_FS, fs)).astype(np.float32) for v, y in V.items()}


def render_natural(clip: dict, species: str, audio=None) -> dict:
    """{version: float32 waveform in Pa} for one clip; audio=(waveform, rate) bypasses the source files."""
    return _for_species(_versions_pa(clip, audio), species)


def write_natural(out) -> None:
    """<out>/<species>/<clip>__<version>.npy + meta.json (fs, sounds: [{name, clip, version, perm}])."""
    clips = natural_clips()
    for sp, fs in SPECIES_FS.items():
        (Path(out) / sp).mkdir(parents=True, exist_ok=True)
    meta = {sp: dict(species=sp, fs=fs, sounds=[]) for sp, fs in SPECIES_FS.items()}
    for c in clips:
        V = _versions_pa(c)
        for sp in SPECIES_FS:
            for v, y in _for_species(V, sp).items():
                np.save(Path(out) / sp / f"{c['clip']}__{v}.npy", y)
                meta[sp]["sounds"].append(dict(name=f"{c['clip']}__{v}", clip=c["clip"], version=v,
                                               perm=c["perms"].get(v)))
    for sp in SPECIES_FS:
        (Path(out) / sp / "meta.json").write_text(json.dumps(meta[sp]))
