"""Probe waveform in pascals -> a unit's model input.

Every unit sees the probe on Bagur's trial grid: 0.5 s of silence, the probe, silence to 1.5 s (+20 ms
so every front end yields its frames); 5-ms bins with right edges t = -0.495 .. 1.0 s.
Calibration (a probe in Pa -> the units the dataset's sounds were stored in):
  mouse  Pa = int16 steps x 20 uPa x 10^(-offset / 20), offset = int16 tone RMS dB minus the nominal
         dB SPL of the lab's calibration tones: Bagur -23.66 dB, Gosselin -9.73 dB.
  AA2    song-anchored gain 15.48016 dB, with 0 dBFS (after the gain) = 90 dB SPL (songs at 70 dB SPL
         sit at -20 dBFS).
Front ends: mouse = deepSTRF's trial log spectrogram (2-64 kHz, 6 bands per octave, 192 kHz audio);
AA2 = mel spectrogram at 32 kHz (n_fft 320, hop 160, 32 bands), cube root. Both give back the stored
training inputs (tests/test_rsa_frontend.py).
"""
from math import gcd

import numpy as np
import torch
from scipy.signal import resample_poly

P0 = 20e-6
ONSET_S, DT, N_BINS = 0.5, 5.0, 300
MOUSE_FS = 192000
MOUSE_OFFSET_DB = {"gosselin": -9.73, "bagur": -23.66}
AA2_GAIN_DB = 15.48016059814345
FINCH_FS_DB = 70.0 - (-20.0)            # SONG_SPL - REF_DBFS: 0 dBFS = 90 dB SPL


def t5() -> np.ndarray:
    """Right edges of the 300 5-ms bins minus the onset (s)."""
    return ((np.arange(N_BINS) + 1) * DT / 1000 - ONSET_S).round(6)


def window(t) -> tuple:
    """(first, last) index of Bagur's window: last bin with t < 0 .. first bin with t > 0.75 s."""
    t = np.asarray(t)
    return int(np.nonzero(t < 0)[0][-1]), int(np.nonzero(t > 0.75)[0][0])


def trial(pa, fs) -> np.ndarray:
    buf = np.zeros(int((N_BINS * DT + 20) / 1000 * fs))
    n0 = int(ONSET_S * fs)
    n = min(len(pa), len(buf) - n0)
    buf[n0:n0 + n] = pa[:n]
    return buf


def resample(x, fs_in, fs_out):
    if fs_in == fs_out:
        return np.asarray(x, dtype=np.float64)
    g = gcd(int(fs_in), int(fs_out))
    return resample_poly(np.asarray(x, dtype=np.float64), fs_out // g, fs_in // g)


def mouse_steps_from_pa(pa, lab):
    return pa / (P0 * 10 ** (-MOUSE_OFFSET_DB[lab] / 20))


def mouse_pa_from_steps(steps, lab):
    return steps * P0 * 10 ** (-MOUSE_OFFSET_DB[lab] / 20)


def finch_raw_from_pa(pa, gain_db=AA2_GAIN_DB):
    return pa / (10 ** (gain_db / 20) * P0 * 10 ** (FINCH_FS_DB / 20))


def finch_pa_from_raw(raw, gain_db=AA2_GAIN_DB):
    return raw * 10 ** (gain_db / 20) * P0 * 10 ** (FINCH_FS_DB / 20)


def n_fine(unit) -> int:
    return 298 if unit == "bagur_2p" else N_BINS


def unit_input(unit: str, pa: np.ndarray, fs: int) -> np.ndarray:
    """Unscaled model input (F, T). Mouse units: pa is a trial (onset at 0.5 s); aa2: any waveform."""
    if unit.startswith(("bagur", "gosselin")):
        from deepSTRF.datasets.audio import _trial_audio as ta
        steps = mouse_steps_from_pa(resample(pa, fs, MOUSE_FS), unit.split("_")[0])
        n0 = int(ONSET_S * MOUSE_FS)
        return ta.logspec_trial(steps[n0:], n_fine(unit), DT, 2000.0, 64000.0, 6, n0)
    if unit == "aa2":
        import torchaudio
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=32000, n_fft=320, hop_length=160, n_mels=32)
        raw = finch_raw_from_pa(resample(pa, fs, 32000))
        return torch.pow(mel(torch.from_numpy(raw.astype(np.float32))[None]), 1.0 / 3)[0].numpy()
    raise KeyError(f"no probe front end for unit {unit!r}")


def model_input(u, pa: np.ndarray, fs: int) -> torch.Tensor:
    """(1, 1, F, T) input of a built unit for a probe trial: unit_input / the unit's input scale."""
    x = unit_input(u.name, pa, fs) / u.stim_scale
    return torch.from_numpy(np.ascontiguousarray(x[:, :n_fine(u.name)], dtype=np.float32))[None, None]
