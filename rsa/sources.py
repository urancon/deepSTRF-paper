"""Source recordings of the natural probes.

ESC-50 (Piczak 2015, doi:10.1145/2733373.2806390; 2000 five-second clips, 44.1 kHz, CC BY-NC 3.0): data_paths.json key "esc50" = the
folder holding audio/ and meta/; otherwise the GitHub archive is downloaded (about 600 MB) into the
deepSTRF cache.
InsectSet459 v1.1 (Faiß & Stowell, Zenodo 10.5281/zenodo.18554693, CC BY 4.0; each recording keeps its
own CC licence, listed in rsa/natural_clips.json): data_paths.json key "insectset459" = a folder holding
the WAVs; otherwise only the needed recordings are extracted from the record's Test.zip by HTTP range
requests (no need to fetch the 16 GB archive).
A folder named in data_paths.json is never downloaded into: a missing file there raises.
"""
from pathlib import Path

import soundfile as sf
from deepSTRF.utils.data_download import (default_cache_dir, stream_download, unzip,
                                          zenodo_zip_members_download)

from common.data import data_paths

ESC_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
INSECT_RECORD, INSECT_ZIP = 18554693, "Test.zip"


def _esc(file: str) -> Path:
    root = data_paths().get("esc50")
    if root is not None:
        return Path(root) / "audio" / file
    root = default_cache_dir("ESC-50")
    if not (root / "audio").is_dir():
        z = stream_download(ESC_URL, root.parent / "ESC-50-master.zip")
        unzip(z, root, strip_root=True)
        z.unlink()
    return root / "audio" / file


def _insect(file: str) -> Path:
    root = data_paths().get("insectset459")
    if root is not None:
        return Path(root) / file
    root = default_cache_dir("InsectSet459")
    p = root / "Test" / file
    if not p.exists():
        zenodo_zip_members_download(INSECT_RECORD, INSECT_ZIP, [f"Test/{file}"], root, match="exact")
    return p


def path(src: str, file: str) -> Path:
    p = {"esc": _esc, "ins": _insect}[src](file)
    if not p.exists():
        raise FileNotFoundError(f"{src} recording {file} not found at {p}")
    return p


def audio(src: str, file: str):
    """(mono float64 waveform, sampling rate) of one source recording."""
    x, sr = sf.read(str(path(src, file)), dtype="float64", always_2d=True)
    return x.mean(1), sr
