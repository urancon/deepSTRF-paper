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
