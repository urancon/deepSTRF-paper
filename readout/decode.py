"""Decoding labels the model never saw from the readout vectors.

Readout decoder: k-nearest neighbours with the cosine distance on the readout vectors (unit norm), distance-
weighted, k in {5, 15, 40, 100} by an inner cross-validation (AUC for binary labels, MSE for depth). Baseline: the
same kNN (euclidean) on z-scored [log rate, log SNR] (SNR clipped at 1e-3; a neuron without SNR takes its dataset's
median), because rate and SNR differ between cell types and organise the map.
Within Wingert, three cross-validation schemes of increasing stringency: neurons at random (KFold 10, inner KFold 5),
unseen recording sites (GroupKFold 10 by site, inner GroupKFold 5 by site), an unseen animal (leave one animal out,
inner GroupKFold 5 by site). Out-of-fold predictions are pooled and scored once (AUC; Spearman for depth).
Transfer: decoders fitted on all Wingert neurons (inner GroupKFold 5 by site), scored on NAT4 area, NS1 isolation
(Yes vs No) and NS1 depth.
95 % intervals: percentile bootstrap over recording sites (2000 resamples of sites with replacement, predictions
fixed; NS1 sites = its recording sessions); readout and baseline share the resamples, which gives the interval of
their difference too. One generator (seed 0) serves every bootstrap, in the order within (labels x schemes), then
transfer.
Narrow-spike inference: kNN and an L2 logistic regression (z-scored readouts, C by inner GroupKFold 5) fitted on all
Wingert neurons give each neuron of the other datasets a probability of being narrow-spiking; agreement of the two
decoders = share of neurons classified alike at P > 0.5, with Cohen's kappa.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import spearmanr

KS = [5, 15, 40, 100]
NB = 2000
LABELS = ("spike width", "area", "single unit", "depth")
SCHEMES = ("random neurons", "unseen sites", "unseen animal")


def _sk():
    from sklearn import model_selection, neighbors, pipeline, preprocessing, metrics, linear_model  # noqa: F401
    return model_selection, neighbors, pipeline, preprocessing, metrics, linear_model


def model(feat: str, clf: bool):
    _, nb, pl, pre, _, _ = _sk()
    if feat == "readout":
        return (nb.KNeighborsClassifier if clf else nb.KNeighborsRegressor)(metric="cosine", weights="distance"), \
            "n_neighbors"
    k = (nb.KNeighborsClassifier if clf else nb.KNeighborsRegressor)(weights="distance")
    return pl.make_pipeline(pre.StandardScaler(), k), f"{type(k).__name__.lower()}__n_neighbors"


def fit(feat, X, y, g, clf, inner):
    ms = _sk()[0]
    m, key = model(feat, clf)
    gs = ms.GridSearchCV(m, {key: KS}, cv=inner, scoring="roc_auc" if clf else "neg_mean_squared_error", n_jobs=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(X, y.astype(int) if clf else y, groups=g)
    return gs.best_estimator_


def predict(e, X, clf):
    return e.predict_proba(X)[:, 1] if clf else e.predict(X)


def score(y, p, clf):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y.astype(int), p)) if clf else float(spearmanr(y, p)[0])


def _schemes():
    ms = _sk()[0]
    return {"random neurons": (lambda: ms.KFold(10, shuffle=True, random_state=0), None,
                               lambda: ms.KFold(5, shuffle=True, random_state=0)),
            "unseen sites": (lambda: ms.GroupKFold(10), "site", lambda: ms.GroupKFold(5)),
            "unseen animal": (lambda: ms.LeaveOneGroupOut(), "animal", lambda: ms.GroupKFold(5))}


def cv_predict(feat, X, y, clf, scheme, site, animal):
    outer, gk, inner = _schemes()[scheme]
    g = {None: None, "site": site, "animal": animal}[gk]
    p = np.full(len(y), np.nan)
    for tr, te in outer().split(X, groups=g):
        p[te] = predict(fit(feat, X[tr], y[tr], site[tr], clf, inner()), X[te], clf)
    return p


def bootstrap(y, ps, groups, clf, rng, n=NB):
    """Percentile 95 % intervals over resampled groups: per predictor, and of readout - baseline."""
    ug = np.unique(groups)
    members = [np.where(groups == g)[0] for g in ug]
    out, diff = {k: [] for k in ps}, []
    for _ in range(n):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])
        if clf and len(np.unique(y[idx])) < 2:
            continue
        s = {k: score(y[idx], p[idx], clf) for k, p in ps.items()}
        for k in ps:
            out[k].append(s[k])
        diff.append(s["readout"] - s["baseline"])
    q = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]       # noqa: E731
    return {k: q(v) for k, v in out.items()}, q(diff), len(diff)


def baseline_features(rate, snr, ds):
    snr = np.asarray(snr, dtype=np.float64).copy()
    for k in np.unique(ds):
        m = ds == k
        snr[m & np.isnan(snr)] = np.nanmedian(snr[m])
    X = np.c_[np.log(rate), np.log(np.clip(snr, 1e-3, None))]
    assert np.isfinite(X).all(), "rate or SNR missing for a whole dataset"
    return X


def labels(t):
    w = t[t.dataset == "wingert"]
    return {"spike width": ((w.sw.to_numpy(float) < 0.35) * 1.0, True),
            "area": ((w.area.to_numpy() == "PEG") * 1.0, True),
            "single unit": ((w.iso.to_numpy(float) >= 50) * 1.0, True),
            "depth": (w.depth.to_numpy(float), False)}


def run(W, t, rate, snr) -> dict:
    """within + transfer, as the panel D results (t: the neuron table in run order)."""
    ds = t.dataset.to_numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    feats = {"readout": Wn, "baseline": baseline_features(rate, snr, ds)}
    iw = np.where(ds == "wingert")[0]
    site, animal = t.site.to_numpy(), t.animal.to_numpy()
    rng = np.random.default_rng(0)
    res = {"within": {}, "transfer": {}}
    L = labels(t)
    for lab, (y, c) in L.items():
        ok = np.isfinite(y)
        yo, so, ao = y[ok], site[iw][ok], animal[iw][ok]
        for sch in SCHEMES:
            P = {f: cv_predict(f, X[iw][ok], yo, c, sch, so, ao) for f, X in feats.items()}
            s = {k: score(yo, p, c) for k, p in P.items()}
            ci, dci, nb = bootstrap(yo, P, so, c, rng)
            res["within"].setdefault(lab, {})[sch] = dict(score=s, ci=ci, diff_ci=dci, n=int(ok.sum()), n_boot=nb)
    ms = _sk()[0]
    i4, i1 = np.where(ds == "nat4")[0], np.where(ds == "ns1")[0]
    su1 = t.single_t.to_numpy()[i1]
    dep1 = t.depth_um.to_numpy(float)[i1]
    T = [("area", "NAT4", i4, (t.area.to_numpy()[i4] == "PEG") * 1.0, np.ones(len(i4), bool)),
         ("single unit", "NS1", i1, (su1 == "Yes") * 1.0, su1 != "Maybe"),
         ("depth", "NS1", i1, dep1, np.isfinite(dep1))]
    for lab, dname, it, yt, m in T:
        y, c = L[lab]
        ok = np.isfinite(y)
        P = {f: predict(fit(f, X[iw][ok], y[ok], site[iw][ok], c, ms.GroupKFold(5)), X[it][m], c)
             for f, X in feats.items()}
        yy = yt[m]
        s = {k: score(yy, p, c) for k, p in P.items()}
        ci, dci, nb = bootstrap(yy, P, site[it][m], c, rng)
        res["transfer"][f"{lab} -> {dname}"] = dict(label=lab, dataset=dname, score=s, ci=ci, diff_ci=dci,
                                                    n=int(m.sum()), n_sites=int(len(np.unique(site[it][m]))),
                                                    n_boot=nb)
    return res


def narrow_inference(W, t) -> dict:
    ms, _, pl, pre, metrics, lm = _sk()
    ds = t.dataset.to_numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    iw = np.where(ds == "wingert")[0]
    y = t.narrow.to_numpy(float)[iw]
    ok = np.isfinite(y)
    site = t.site.to_numpy()[iw][ok]
    X = Wn[iw][ok]
    P = {}
    knn = ms.GridSearchCV(model("readout", True)[0], {"n_neighbors": KS}, cv=ms.GroupKFold(5), scoring="roc_auc",
                          n_jobs=-1)
    lin = ms.GridSearchCV(pl.make_pipeline(pre.StandardScaler(), lm.LogisticRegression(max_iter=3000)),
                          {"logisticregression__C": 10.0 ** np.arange(-4, 2)}, cv=ms.GroupKFold(5),
                          scoring="roc_auc", n_jobs=-1)
    for name, gs in (("knn", knn), ("logistic", lin)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs.fit(X, y[ok].astype(int), groups=site)
        P[name] = gs.best_estimator_.predict_proba(Wn)[:, 1]
    out = {"wingert_narrow_share": float(np.nanmean(y))}
    for name, p in P.items():
        out[name] = {d: dict(mean_p=float(p[ds == d].mean()), frac_over_half=float((p[ds == d] > 0.5).mean()))
                     for d in ("nat4", "espejo", "ns1")}
    i4 = ds == "nat4"
    a, b = P["knn"][i4] > 0.5, P["logistic"][i4] > 0.5
    out["nat4_agreement"] = float((a == b).mean())
    out["nat4_kappa"] = float(metrics.cohen_kappa_score(a, b))
    return out
