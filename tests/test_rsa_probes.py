import numpy as np
import pytest

from rsa import probes

P0 = 20e-6


@pytest.fixture(scope="module")
def rendered():
    return {sp: probes.render_family(sp) for sp in probes.SPECIES}


def test_family_sizes_and_names(rendered):
    specs = probes.family_specs()
    assert sorted(specs) == ["both", "distinct", "spectral", "temporal"]
    assert all(len(v) == 32 for v in specs.values())
    for sp, sounds in rendered.items():
        assert len(sounds) == 128
        for fam in specs:
            assert sum(n.startswith(fam + "_") for n in sounds) == 32


def test_family_levels_and_band(rendered):
    for sp, sounds in rendered.items():
        f_lo, fs = probes.SPECIES[sp]
        for name, x in sounds.items():
            assert x.dtype == np.float32 and len(x) == int(0.5 * fs), name
            level = 20 * np.log10(np.sqrt(np.mean(x.astype(float) ** 2)) / P0)
            assert abs(level - 65.0) < 0.01, name
            X = np.abs(np.fft.rfft(x.astype(float))) ** 2
            f = np.fft.rfftfreq(len(x), 1 / fs)
            inband = X[(f >= f_lo) & (f <= 8 * f_lo)].sum() / X.sum()
            assert inband >= 0.97, (name, inband)   # paper log: finch min 0.9725, mouse 0.9905


def test_temporal_family_shares_one_spectrum(rendered):
    # paper log (probe_families.json): median |dev| 0.10 dB mouse, 0.20 dB finch
    for sp, limit in (("mouse", 0.11), ("finch", 0.21)):
        f_lo, fs = probes.SPECIES[sp]
        edges = f_lo * 2 ** np.arange(0, 3 + 1e-9, 1 / 6)
        B = []
        for name, x in rendered[sp].items():
            if not name.startswith("temporal_"):
                continue
            X = np.abs(np.fft.rfft(x.astype(float))) ** 2
            f = np.fft.rfftfreq(len(x), 1 / fs)
            B.append([10 * np.log10(X[(f >= a) & (f < b)].sum()) for a, b in zip(edges[:-1], edges[1:])])
        B = np.array(B)
        assert np.median(np.abs(B - B.mean(0))) < limit


def test_families_are_deterministic(rendered):
    again = probes.render_family("finch")
    assert all(np.array_equal(again[n], rendered["finch"][n]) for n in again)


def test_write_families(tmp_path):
    probes.write_families(tmp_path)
    import json
    meta = json.loads((tmp_path / "finch" / "meta.json").read_text())
    assert meta["fs"] == 48000 and len(meta["sounds"]) == 128
    s = meta["sounds"][0]
    assert set(s) == {"name", "family", "spec"}
    assert (tmp_path / "mouse" / f"{s['name']}.npy").exists()


# ------------------------------------------------------------------ natural probes
import json
import math
import os
from pathlib import Path

FS = 192000
N = int(0.75 * FS)


def test_clip_list():
    clips = probes.natural_clips()
    assert len(clips) == 100
    assert sum(c["src"] == "esc" for c in clips) == 86 and sum(c["src"] == "ins" for c in clips) == 14
    for c in clips:
        assert set(c["perms"]) == {f"shf{L}" for L in probes.SHUFFLE_MS}
        for v, perm in c["perms"].items():
            m = math.ceil(750 / int(v[3:]))
            assert sorted(perm) == list(range(m)), (c["clip"], v)


def test_natural_versions():
    V = probes.NATURAL_VERSIONS
    assert len(V) == 29 and V[0] == "orig"
    assert sum(v.startswith("shf") for v in V) == 10 and sum(v.startswith("tmp") for v in V) == 18
    assert {"tmp0.25", "tmp4", "tmp0.972", "tmp1.03", "shf480", "shf10"} <= set(V)


def test_shuffle_is_timing_exact():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(3.1 * FS))
    for L_ms in (10, 120, 480):
        L = int(L_ms * FS / 1000)
        m = math.ceil(N / L)
        perm = list(rng.permutation(m))
        y = probes.shuffle(x, L_ms, perm, N)
        assert len(y) == N
        xf = int((0.005 if L_ms >= 30 else 0.002) * FS)
        for p, j in enumerate(perm):
            a, b = p * L + xf, min((p + 1) * L, N)
            if a < b:
                np.testing.assert_array_equal(y[a:b], x[j * L + xf:j * L + (b - p * L)])


def _fake_clip():
    return dict(clip="S-esc-fake", src="esc", file="fake.wav", category="x", onset_s=0.01,
                perms={f"shf{L}": list(range(math.ceil(750 / L)))[::-1] for L in probes.SHUFFLE_MS})


def test_rendered_versions_keep_length_and_level():
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(4 * 44100), 44100)
    for sp, fs in (("mouse", 192000), ("finch", 48000)):
        out = probes.render_natural(_fake_clip(), sp, audio=audio)
        assert list(out) == list(probes.NATURAL_VERSIONS)
        for v, y in out.items():
            assert y.dtype == np.float32 and len(y) == int(0.75 * fs), v
        lvl = 20 * np.log10(np.sqrt(np.mean(out["orig"].astype(float) ** 2)) / P0)
        assert abs(lvl - 65) < (0.01 if sp == "mouse" else 1.0)


def test_onset_that_no_longer_fits_raises():
    clip = dict(_fake_clip(), onset_s=1.5)
    with pytest.raises(ValueError, match="S-esc-fake"):
        probes.render_natural(clip, "mouse", audio=(np.ones(4 * 44100), 44100))


def test_missing_source_raises(tmp_path, monkeypatch):
    paths = tmp_path / "paths.json"
    paths.write_text(json.dumps({"esc50": str(tmp_path / "esc"), "insectset459": str(tmp_path / "ins")}))
    monkeypatch.setenv("DEEPSTRF_PAPER_DATA", str(paths))
    for clip in (_fake_clip(), dict(_fake_clip(), clip="S-ins-fake", src="ins")):
        with pytest.raises(FileNotFoundError, match=clip["clip"]):
            probes.render_natural(clip, "mouse")


PAPER_PROBES = os.environ.get("RSA_PAPER_PROBES")   # untracked/rsa_gap/probes of the paper


@pytest.mark.data
@pytest.mark.skipif(not PAPER_PROBES, reason="set RSA_PAPER_PROBES to the paper's probes folder")
def test_natural_probes_match_the_paper():
    clips = probes.natural_clips()
    pick = [clips[0], clips[50], next(c for c in clips if c["src"] == "ins")]
    for c in pick:
        for sp in ("mouse", "finch"):
            out = probes.render_natural(c, sp)
            for v, folder in (("orig", "bands_fine"), ("shf120", "bands_fine"), ("tmp1.26", "bands_fine"),
                              ("tmp2", "bands")):
                ref = np.load(Path(PAPER_PROBES) / folder / sp / f"{c['clip']}__{v}.npy").astype(float)
                rms = np.sqrt(np.mean(ref ** 2))
                assert np.abs(out[v] - ref).max() < 1e-6 * rms, (c["clip"], sp, v)
