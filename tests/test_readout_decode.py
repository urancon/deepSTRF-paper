import numpy as np
import pytest

from readout import decode


def _sites(n_sites=24, per=15, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_sites, 16))
    X = np.repeat(centres, per, 0) + 0.05 * rng.standard_normal((n_sites * per, 16))
    site = np.repeat(np.arange(n_sites), per).astype(str)
    y = np.repeat(rng.integers(0, 2, n_sites), per).astype(float)        # a label constant within a site
    return X, y, site


def test_site_label_leaks_under_random_split():
    X, y, site = _sites()
    animal = np.array([f"a{int(s) % 4}" for s in site])
    p_rand = decode.cv_predict("readout", X, y, True, "random neurons", site, animal)
    p_site = decode.cv_predict("readout", X, y, True, "unseen sites", site, animal)
    assert decode.score(y, p_rand, True) > 0.95
    assert decode.score(y, p_site, True) < 0.7        # no site leak (pooled group-CV AUC can fall below 0.5)


def test_bootstrap_resamples_sites():
    rng = np.random.default_rng(1)
    def width(n_sites, per):
        site = np.repeat(np.arange(n_sites), per).astype(str)
        y = rng.integers(0, 2, len(site)).astype(float)
        p = y + rng.normal(0, 1.5, len(y))
        ci, _, _ = decode.bootstrap(y, {"readout": p, "baseline": p}, site, True, np.random.default_rng(0), n=300)
        return ci["readout"][1] - ci["readout"][0]
    assert width(40, 10) < width(10, 10)


def test_baseline_fills_missing_snr_with_dataset_median():
    ds = np.array(["a", "a", "a", "b", "b"])
    rate = np.ones(5)
    snr = np.array([0.1, np.nan, 0.3, np.nan, 0.5])
    X = decode.baseline_features(rate, snr, ds)
    assert X[1, 1] == pytest.approx(np.log(0.2)) and X[3, 1] == pytest.approx(np.log(0.5))
    assert np.isfinite(X).all()
    snr2 = snr.copy(); snr2[0] = 1e-6
    assert decode.baseline_features(rate, snr2, ds)[0, 1] == pytest.approx(np.log(1e-3))   # clipped
