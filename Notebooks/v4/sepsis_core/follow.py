"""What does attention follow? Tools for notebook 07 (EXPLORATORY; plan fixed in Docs/PLAN_07_WHAT_ATTENTION_FOLLOWS.md).

Notebook 03 asked one question: does attention follow SOFA beyond control networks? This module asks the same question of a fixed list
of nine properties of the key hour, with the same estimator, the same stays, the same (t, j) pairs and the same control networks, and
adds four other views that need no new model:

    targets       joint within-row regression of the row-centred logit on the nine properties (TARGETS), per stay and head, pooled across
                  stays (DerSimonian-Laird), judged with v3's head rule against three bands: untrained + label-shuffled (+ circular shift),
                  untrained only, label-shuffled only. The three bands give the three levels of the answer (see `level`).
    variance      how much of the within-row variation of the logits each family of properties explains on its own (unique Delta R^2)
    fingerprint   attention-weighted mean of each property minus its plain mean over the visible hours, in within-row SD units ("lift"),
                  and the over-weighting of the first hour, the current hour and the last six hours (x uniform)
    variables     the same for each of the 36 variables: was it measured at that hour (share, percentage points), how abnormal was its value
    deletion      the deletion test of 05 with rankings built from the properties themselves, beside raw attention and Integrated Gradients;
                  signed and unsigned; per-readout agreement of attention with IG and with each property
    intervention  do(a lab test was taken at hour k, showing the value the model was already using) = FLAG, against do(the measured lab
                  values of hour k moved 1 SD further from normal) = VALUE. Both change the embedding of hour k only (site S1 of 04).

Notation as in 03/04: t = query (readout) hour, j = key hour, positions inside the stay's analysis window (most recent MAX_SEQ_LEN hours).
DV = clr = z_tj - mean_{i<=t} z_ti, the pre-normaliser logit centred within its row: the normaliser cancels, so it is the same quantity
in both arms (03's cross-arm DV).
Governance: aggregates only. Per-stay coefficients and per-pair effects stay in memory or in Drive artefacts; nothing row-level is printed.
"""
import hashlib, warnings
from contextlib import contextmanager

import numpy as np
import torch

from . import config as C
from . import attention as AT
from . import correlational as CO
from . import causal as CA
from . import explain as EX
from .dataset import collate
from .engine import RT, to_dev
from .models import attention_modules

# ---------------------------------------------------------------- fixed lists (Docs/PLAN_07, section 2) ----------------------------------------------------------------
VARIABLE_GROUPS = {
    "vitals": ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"],
    "blood gas / ventilation": ["EtCO2", "BaseExcess", "FiO2", "pH", "PaCO2", "SaO2", "PF_ratio"],
    "chemistry": ["HCO3", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
                  "Magnesium", "Phosphate", "Potassium", "Bilirubin_total"],
    "haematology": ["Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"],
    "neuro / urine": ["GCS", "UrineOut_mL"],
}
GROUP_OF = {v: g for g, vs in VARIABLE_GROUPS.items() for v in vs}
LAB_VARS = VARIABLE_GROUPS["chemistry"] + VARIABLE_GROUPS["haematology"]
TARGETS = ("recency", "first_hour", "current_hour", "density", "lab_draw", "staleness", "abnormality", "change", "severity")
HOUR_TARGETS = ("density", "lab_draw", "staleness", "abnormality", "change", "severity")        # depend on the key hour only (circular-shift surrogate)
FAMILIES = {"time": ("recency", "first_hour", "current_hour"), "measurement": ("density", "lab_draw", "staleness"),
            "physiology": ("abnormality", "change"), "severity": ("severity",)}
LABELS = {"recency": "hours back from the query, log(t - j + 1)", "first_hour": "first hour of the window", "current_hour": "the query hour itself",
          "density": "share of the 36 variables measured", "lab_draw": "any lab (chemistry or haematology) measured", "staleness": "age of the data, mean log(1 + hours since measured)",
          "abnormality": "distance from normal, mean |z| of the 14 core variables", "change": "hour-on-hour change, mean |dz| of the 14 core variables",
          "severity": "SOFA total (analysis only)"}
DIRECTION = {  # what a positive / negative coefficient (or lift) means, in words
    "recency": ("older hours", "more recent hours"), "first_hour": ("the first hour", "away from the first hour"),
    "current_hour": ("the current hour", "away from the current hour"), "density": ("hours with more measurements", "hours with fewer measurements"),
    "lab_draw": ("lab-draw hours", "hours without a lab draw"), "staleness": ("hours with older data", "hours with fresher data"),
    "abnormality": ("more abnormal hours", "more normal hours"), "change": ("hours with bigger changes", "steadier hours"),
    "severity": ("higher-SOFA hours", "lower-SOFA hours")}
RATIOS = ("first_hour_x_uniform", "current_hour_x_uniform", "last6h_x_uniform")
RANKINGS = ("raw_attention", "integrated_gradients", "random", "density", "lab_draw", "freshness", "recency", "abnormality", "normality", "severity")
PROPERTY_RANKINGS = ("density", "lab_draw", "freshness", "recency", "abnormality", "normality", "severity")
AGREE_WITH = ("integrated_gradients", "abs_integrated_gradients", "density", "lab_draw", "freshness", "recency", "abnormality", "severity")
CHAR_PROPS = ("density", "lab_draw", "staleness", "abnormality", "change", "severity", "hours_back")
CONDITIONS = {"insert": ("flag_s1", "carry_s1", "carry_s0"), "value": ("value_s1",)}
COND_LABELS = {"flag_s1": "FLAG: lab draw inserted at hour k, value = what the model was already using (embedding of hour k only)",
               "carry_s1": "CARRY: lab draw inserted at hour k, value = last measured value (embedding of hour k only)",
               "carry_s0": "CARRY, raw input: the same, with time-since-measurement recomputed for later hours",
               "value_s1": "VALUE: measured lab values of hour k moved 1 SD further from normal (embedding of hour k only)"}


@contextmanager
def _quiet():
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore"); yield


def _l(a, nd=6): return [None if (x is None or not np.isfinite(x)) else round(float(x), nd) for x in np.asarray(a, float).ravel()]
def _f(x): return None if x is None or not np.isfinite(x) else float(x)


# ---------------------------------------------------------------- properties of the key hour ----------------------------------------------------------------
def hour_targets(store, i, a, n, sev, feats):
    """The six hour-level properties of rows a..a+n-1 of stay i. -> {name: (n,) float64}. Built from what the model reads (observed mask,
    forward-filled z-score, time since measurement) plus the analysis-only severity, which is never an input."""
    fi = {f: k for k, f in enumerate(feats)}; core = [fi[c] for c in C.ENG_CORE if c in fi]; lab = [fi[c] for c in LAB_VARS if c in fi]
    s0 = int(store.starts[i]); rows = np.arange(a, a + n); prev = np.maximum(rows - 1, s0)
    Mw = store.M[a:a + n]; XL = store.XL[a:a + n].astype(np.float64); Dl = store.D[a:a + n].astype(np.float64)
    return dict(density=Mw.mean(1).astype(np.float64), lab_draw=(Mw[:, lab].sum(1) > 0).astype(np.float64),
                staleness=np.log1p(np.clip(Dl[:, core], 0.0, None)).mean(1), abnormality=np.abs(XL[:, core]).mean(1),
                change=np.abs(XL[:, core] - store.XL[prev][:, core].astype(np.float64)).mean(1),
                severity=np.asarray(sev[a:a + n], np.float64))


def design(inf, Hs, shift=0):
    """(P, 9) properties of the key hour j for every analysed pair (t, j). shift > 0 rolls the hour-level properties within the window
    (circular-shift surrogate); the three time properties are never shifted."""
    tt, jj = inf["tt"], inf["jj"]; cols = []
    for nm in TARGETS:
        if nm == "recency": x = np.log(tt - jj + 1.0)
        elif nm == "first_hour": x = (jj == 0).astype(np.float64)
        elif nm == "current_hour": x = (jj == tt).astype(np.float64)
        else: x = (np.roll(Hs[nm], shift) if shift else Hs[nm])[jj]
        cols.append(np.asarray(x, np.float64))
    return np.stack(cols, 1)


def row_center(X, rid, nrow):
    """Subtract the mean over the visible keys of each query row (query fixed effects): the within-row estimator."""
    cnt = np.maximum(np.bincount(rid, minlength=nrow), 1).astype(np.float64)
    M = np.stack([np.bincount(rid, weights=X[:, c], minlength=nrow) for c in range(X.shape[1])], 1) / cnt[:, None]
    return X - M[rid]


def _offset(inf, cfg=None):
    cfg = cfg or C.CFG; n = int(inf["n"]); r = np.random.default_rng((cfg.SEED * 1_000_003 + int(inf["sid"]) + 7) % (2 ** 32))
    return int(r.integers(n // 4, 3 * n // 4 + 1))


def ols_all(Xc, Y, families=None):
    """Within-stay standardised OLS of every DV column on every property. Xc (P,p), Y (P,K), both row-centred.
    -> coef (p,K), se (p,K) [OLS, as v3], r2 (K,), unique Delta R^2 per family {name: (K,)}. A property constant within the stay gets NaN."""
    P, p = Xc.shape; K = Y.shape[1]; nan = np.full((p, K), np.nan)
    if P <= p + 2: return nan, nan.copy(), np.full(K, np.nan), {f: np.full(K, np.nan) for f in (families or {})}
    sd = Xc.std(0); ok = sd > 1e-8
    Xs = np.zeros_like(Xc); Xs[:, ok] = (Xc[:, ok] - Xc[:, ok].mean(0)) / sd[ok]
    ysd = Y.std(0); yok = ysd > 1e-8
    Ys = np.zeros_like(Y); Ys[:, yok] = (Y[:, yok] - Y[:, yok].mean(0)) / ysd[yok]
    A = Xs[:, ok]; G = np.linalg.pinv(A.T @ A); Bq = G @ (A.T @ Ys); R = Ys - A @ Bq
    dof = max(1, P - A.shape[1] - 1); s2 = (R ** 2).sum(0) / dof
    coef, se = nan.copy(), nan.copy(); coef[ok] = Bq; se[ok] = np.sqrt(np.outer(np.clip(np.diag(G), 0, None), s2))
    coef[:, ~yok] = np.nan; se[:, ~yok] = np.nan
    sst = np.maximum((Ys ** 2).sum(0), 1e-12); r2 = np.where(yok, 1.0 - (R ** 2).sum(0) / sst, np.nan); uniq = {}
    for f, idx in (families or {}).items():
        keep = [c for c in np.flatnonzero(ok) if c not in idx]
        if keep:
            A2 = Xs[:, keep]; B2 = np.linalg.lstsq(A2, Ys, rcond=None)[0]; r2f = 1.0 - ((Ys - A2 @ B2) ** 2).sum(0) / sst
        else: r2f = np.zeros(K)
        uniq[f] = np.where(yok, r2 - r2f, np.nan)
    return coef, se, r2, uniq


def describe_targets(info, splits, targets_of):
    """Aggregate description of the properties over every analysed (t, j) pair: means of the raw hour-level properties, the pooled
    within-row correlation matrix of the nine properties and their variance inflation factors (collinearity check)."""
    p = len(TARGETS); XtX = np.zeros((p, p)); n_pairs = 0; sums = {nm: [0.0, 0] for nm in HOUR_TARGETS}
    for split, idx in splits.items():
        for i in idx:
            inf = info[split][int(i)]; Hs = targets_of(int(i), inf); ts = np.asarray(inf["ts"]); R = len(ts)
            if R == 0: continue
            X = design(inf, Hs); Xc = row_center(X, np.repeat(np.arange(R), ts + 1), R)
            XtX += Xc.T @ Xc; n_pairs += len(Xc)
            for nm in HOUR_TARGETS: sums[nm][0] += float(np.nansum(Hs[nm][inf["jj"]])); sums[nm][1] += len(inf["jj"])
    with _quiet():
        d = np.sqrt(np.diag(XtX)); corr = XtX / np.outer(d, d); vif = np.diag(np.linalg.pinv(corr))
    off = np.abs(corr - np.eye(p)); a, b = np.unravel_index(np.nanargmax(off), off.shape)
    return dict(n_pairs=int(n_pairs), means={nm: sums[nm][0] / max(sums[nm][1], 1) for nm in HOUR_TARGETS},
                corr=[[round(float(x), 3) for x in r] for r in corr], vif=dict(zip(TARGETS, _l(vif, 3))),
                max_abs_corr=dict(pair=[TARGETS[a], TARGETS[b]], r=round(float(corr[a, b]), 3)))


def with_extra_queries(inf, last=7, cfg=None):
    """Add the last `last` hours of the window as query rows (septic sample: the hours just before onset are always analysed)."""
    cfg = cfg or C.CFG; n = int(inf["n"]); extra = np.arange(max(cfg.CORR_MIN_T, n - last), n)
    ts = np.union1d(np.asarray(inf["ts"], np.int64), extra).astype(np.int64)
    out = dict(inf); out.update(ts=ts, tt=np.repeat(ts, ts + 1), jj=np.concatenate([np.arange(t + 1) for t in ts])); return out


def onset_groups(inf, hto_rows, lead=None):
    """Query-row groups for the fingerprint: hours to onset <= LEAD_HOURS ('near_onset') vs earlier hours of septic stays."""
    lead = C.CFG.LEAD_HOURS if lead is None else lead; h = hto_rows[int(inf["a"]) + np.asarray(inf["ts"], np.int64)]
    return {"all": np.ones(len(h), bool), "near_onset": np.isfinite(h) & (h <= lead), "earlier": np.isfinite(h) & (h > lead)}


# ---------------------------------------------------------------- one pass of one model ----------------------------------------------------------------
def _lift(Wn, vis, c, Xrows):
    """Wn (L,h,R,n) row-normalised weights (0 beyond t), vis (R,n), c (R,) visible counts, Xrows (R,n) property per row and key.
    -> (L,h,R): (attention-weighted mean - plain mean over visible keys) / SD over visible keys; NaN where the property does not vary."""
    X = np.where(vis, Xrows, 0.0); uni = X.sum(-1) / c
    sd = np.sqrt(np.where(vis, (Xrows - uni[:, None]) ** 2, 0.0).sum(-1) / c); att = (Wn * X[None, None]).sum(-1)
    with _quiet(): out = (att - uni[None, None]) / sd[None, None]
    return np.where((sd > 1e-8)[None, None], out, np.nan)


def _fingerprint(out, w, ts, n, Hs, store, a, groups):
    R = len(ts); j = np.arange(n); vis = j[None, :] <= ts[:, None]
    Wr = np.where(vis[None, None], w[:, :, ts, :].astype(np.float64), 0.0)
    Wn = Wr / np.maximum(Wr.sum(-1, keepdims=True), 1e-30); c = (ts + 1).astype(np.float64)
    rows = {"recency": np.log(np.maximum(ts[:, None] - j[None, :], 0) + 1.0), "first_hour": np.broadcast_to((j == 0)[None, :], (R, n)).astype(np.float64),
            "current_hour": (j[None, :] == ts[:, None]).astype(np.float64)}
    for nm in HOUR_TARGETS: rows[nm] = np.broadcast_to(np.asarray(Hs[nm], np.float64)[None, :], (R, n))
    lift = np.stack([_lift(Wn, vis, c, rows[nm]) for nm in TARGETS], -1)                                  # (L,h,R,p)
    m6 = vis & (j[None, :] > ts[:, None] - 6)
    ratio = np.stack([Wn[..., 0] * c, Wn[:, :, np.arange(R), ts] * c, (Wn * m6).sum(-1) / (m6.sum(-1) / c)], -1)     # (L,h,R,3)
    with _quiet():
        for g, msk in (groups or {"all": np.ones(R, bool)}).items():
            if not np.any(msk): continue
            for key, arr in (("lift", lift), ("ratio", ratio)):
                v = np.nanmean(arr[:, :, msk], 2); ok = np.isfinite(v)
                s = out[key].setdefault(g, [np.zeros(v.shape), np.zeros(v.shape)]); s[0] += np.where(ok, v, 0.0); s[1] += ok
    Mv = store.M[a:a + n].astype(np.float64); Av = np.abs(store.XL[a:a + n]).astype(np.float64); vf = vis.astype(np.float64)
    uniM = vf @ Mv / c[:, None]; attM = np.einsum("lhrn,nv->lhrv", Wn, Mv, optimize=True); okM = (uniM > 0) & (uniM < 1)
    out["var_flag"][0] += np.where(okM[None, None], attM - uniM[None, None], 0.0).sum(2); out["var_flag"][1] += okM.sum(0)
    uniA = vf @ Av / c[:, None]; sdA = np.sqrt(np.maximum(vf @ (Av ** 2) / c[:, None] - uniA ** 2, 0.0)); okA = sdA > 1e-6
    attA = np.einsum("lhrn,nv->lhrv", Wn, Av, optimize=True)
    with _quiet(): lA = (attA - uniA[None, None]) / np.where(okA, sdA, 1.0)[None, None]
    out["var_value"][0] += np.where(okA[None, None], lA, 0.0).sum(2); out["var_value"][1] += okA.sum(0)


def run(model, store, info, subject, splits, targets_of, row_groups=None, surrogate=False, cfg=None):
    """Capture one model on the stays of `splits` ({name: stay indices}) at the analysed pairs of `info` ({name: {stay: info}}, the
    Screen's info for the main sample). -> dict(fits={split: per-stay arrays}, lift, ratio, var_flag, var_value, L, H, K). In memory or Drive only."""
    cfg = cfg or C.CFG; mh = attention_modules(model); L_, H_ = len(mh), mh[0].num_heads; K = L_ * H_; V = store.M.shape[1]
    fam = list(FAMILIES); fam_idx = {f: [TARGETS.index(x) for x in FAMILIES[f]] for f in fam}
    out = dict(L=L_, H=H_, K=K, targets=list(TARGETS), families=fam, fits={}, lift={}, ratio={},
               var_flag=[np.zeros((L_, H_, V)), np.zeros(V)], var_value=[np.zeros((L_, H_, V)), np.zeros(V)])
    for split, idx in splits.items():
        acc = {k: [] for k in ("coef", "se", "coef_sh", "se_sh", "r2", "uniq", "stays")}
        for i, z, w, _ in CO.capture_stays(model, store, np.asarray(idx), cfg=cfg):
            inf = info[split][i]; Hs = targets_of(i, inf); ts = np.asarray(inf["ts"], np.int64); n = int(inf["n"]); R = len(ts)
            if R == 0: continue
            tt, jj = inf["tt"], inf["jj"]; rid = np.repeat(np.arange(R), ts + 1)
            tri = np.tril(np.ones((n, n), bool)); cnt = np.arange(1, n + 1, dtype=np.float64)
            zf = np.where(tri, z, 0.0).astype(np.float64); rowmean = zf.sum(-1) / cnt
            Y = (zf[:, :, tt, jj] - rowmean[:, :, tt]).reshape(K, -1).T                                    # (P, K) clr at the analysed pairs
            coef, se, r2, uq = ols_all(row_center(design(inf, Hs), rid, R), Y, fam_idx)
            acc["coef"].append(coef); acc["se"].append(se); acc["r2"].append(r2); acc["uniq"].append(np.stack([uq[f] for f in fam])); acc["stays"].append(int(i))
            if surrogate:
                cs, ss, _, _ = ols_all(row_center(design(inf, Hs, _offset(inf, cfg)), rid, R), Y); acc["coef_sh"].append(cs); acc["se_sh"].append(ss)
            _fingerprint(out, w, ts, n, Hs, store, int(inf["a"]), row_groups(inf) if row_groups else None)
        st_ = np.asarray(acc["stays"], np.int64)
        f = dict(coef=np.asarray(acc["coef"], np.float32), se=np.asarray(acc["se"], np.float32), r2=np.asarray(acc["r2"], np.float32),
                 uniq=np.asarray(acc["uniq"], np.float32), stays=st_, groups=np.array([int(subject[int(s)]) for s in st_], np.int64))
        if surrogate: f.update(coef_sh=np.asarray(acc["coef_sh"], np.float32), se_sh=np.asarray(acc["se_sh"], np.float32))
        out["fits"][split] = f
    return out


# ---------------------------------------------------------------- decisions (v3 head rule, three bands) ----------------------------------------------------------------
def _pool(fit, t, key="coef", se_key="se"):
    return CO.dl_meta(fit[key][:, t, :].astype(np.float64), fit[se_key][:, t, :].astype(np.float64), groups=fit["groups"])


def analyse(tr, init, shuf, feats, cfg=None):
    """One trained model against its own untrained network (init.pt) and the arm's v3-protocol label-shuffled network, per property:
      band 'both'      P95 of |pooled b| over every head of both controls (+ the trained model with circularly shifted properties, for the
                       six hour-level properties): the 03 rule. E = trained heads passing - max(control heads passing).
      band 'untrained' the untrained network (+ circular shift) only: is the pattern learned at all?
      band 'shuffled'  the label-shuffled network (+ circular shift) only: does it need the sepsis labels?
    Head rule (v3): pass on DISCOVERY iff |b| > max(band, 0.05) and both CIs exclude 0; confirmed on SCREEN iff same sign, |b| > 0.05, CI excludes 0."""
    cfg = cfg or C.CFG; rec = dict(K=tr["K"], L=tr["L"], H=tr["H"], targets={})
    for t, nm in enumerate(TARGETS):
        disc, scr = _pool(tr["fits"]["DISCOVERY"], t), _pool(tr["fits"]["SCREEN"], t)
        ctl = {role: (_pool(r["fits"]["DISCOVERY"], t), _pool(r["fits"]["SCREEN"], t)) for role, r in (("untrained", init), ("shuffled", shuf))}
        sur = (_pool(tr["fits"]["DISCOVERY"], t, "coef_sh", "se_sh")["est"] if (nm in HOUR_TARGETS and "coef_sh" in tr["fits"]["DISCOVERY"]) else None)
        res = {}
        for label, roles in (("both", ("untrained", "shuffled")), ("untrained", ("untrained",)), ("shuffled", ("shuffled",))):
            mem = [np.abs(ctl[r][0]["est"]) for r in roles] + ([np.abs(sur)] if sur is not None else []); v = np.concatenate(mem)
            band = float(np.nanpercentile(v, cfg.CORR_BAND_Q)) if np.isfinite(v).any() else float("nan")
            thr = max(band, cfg.CORR_SESOI) if np.isfinite(band) else cfg.CORR_SESOI
            p, c = CO.pass_confirm(disc, scr, thr, cfg.CORR_SESOI); ok = p & c
            n_ctl = {r: int(np.logical_and(*CO.pass_confirm(ctl[r][0], ctl[r][1], thr, cfg.CORR_SESOI)).sum()) for r in roles}
            res[label] = dict(band=band, threshold=thr, n_trained=int(ok.sum()), n_controls=n_ctl, E=int(ok.sum()) - max(n_ctl.values()),
                              heads=[int(k) for k in np.flatnonzero(ok)], n_pos=int((ok & (disc["est"] > 0)).sum()), n_neg=int((ok & (disc["est"] < 0)).sum()))
        nz = lambda d: int((((d["lo"] > 0) | (d["hi"] < 0)) & (np.abs(d["est"]) > cfg.CORR_SESOI)).sum())
        with _quiet():
            rec["targets"][nm] = dict(**res, mean_est=_f(np.nanmean(disc["est"])), share_positive=_f(np.nanmean(disc["est"][np.isfinite(disc["est"])] > 0)),
                                      median_abs=dict(trained=_f(np.nanmedian(np.abs(disc["est"]))), **{r: _f(np.nanmedian(np.abs(ctl[r][0]["est"]))) for r in ctl}),
                                      n_beyond_sesoi=dict(trained=nz(disc), **{r: nz(ctl[r][0]) for r in ctl}),
                                      surrogate_max_abs=_f(np.nanmax(np.abs(sur))) if sur is not None else None,
                                      est=_l(disc["est"]), est_untrained=_l(ctl["untrained"][0]["est"]), est_shuffled=_l(ctl["shuffled"][0]["est"]),
                                      n_stays_disc=int(np.nanmax(disc["k"])) if np.isfinite(disc["k"]).any() else 0)
    rec["variance"] = {role: variance_summary(r) for role, r in (("trained", tr), ("untrained", init), ("shuffled", shuf))}
    rec["fingerprint"] = {role: {g: fingerprint(r, g) for g in r["lift"]} for role, r in (("trained", tr), ("untrained", init), ("shuffled", shuf))}
    rec["variables"] = {role: variables(r, feats) for role, r in (("trained", tr), ("untrained", init), ("shuffled", shuf))}
    return rec


def variance_summary(r):
    """Mean over stays, then over heads, of the within-row R^2 of the nine properties and of each family's unique Delta R^2."""
    r2 = np.concatenate([f["r2"] for f in r["fits"].values()]).astype(np.float64); uq = np.concatenate([f["uniq"] for f in r["fits"].values()]).astype(np.float64)
    with _quiet():
        r2h = np.nanmean(r2, 0); uqh = np.nanmean(uq, 0)
        return dict(r2=_f(np.nanmean(r2h)), r2_by_layer=_l(np.nanmean(r2h.reshape(r["L"], r["H"]), 1)),
                    unique={f: _f(np.nanmean(uqh[g])) for g, f in enumerate(r["families"])},
                    unique_by_layer={f: _l(np.nanmean(uqh[g].reshape(r["L"], r["H"]), 1)) for g, f in enumerate(r["families"])})


def fingerprint(r, group="all"):
    if group not in r["lift"]: return None
    s, c = r["lift"][group]; s2, c2 = r["ratio"][group]
    with _quiet():
        m = np.where(c > 0, s / np.maximum(c, 1), np.nan); q = np.where(c2 > 0, s2 / np.maximum(c2, 1), np.nan)
        return dict(lift={nm: _f(np.nanmean(m[..., k])) for k, nm in enumerate(TARGETS)}, lift_last_layer={nm: _f(np.nanmean(m[-1, :, k])) for k, nm in enumerate(TARGETS)},
                    lift_by_layer={nm: _l(np.nanmean(m[..., k], 1)) for k, nm in enumerate(TARGETS)},
                    ratio={nm: _f(np.nanmean(q[..., k])) for k, nm in enumerate(RATIOS)}, ratio_last_layer={nm: _f(np.nanmean(q[-1, :, k])) for k, nm in enumerate(RATIOS)},
                    n_stays=int(np.nanmax(c)) if c.size else 0)


def variables(r, feats):
    sF, cF = r["var_flag"]; sV, cV = r["var_value"]
    with _quiet():
        mF = np.where(cF > 0, sF / np.maximum(cF, 1), np.nan); mV = np.where(cV > 0, sV / np.maximum(cV, 1), np.nan)
        return dict(flag_pp={f: _f(100.0 * np.nanmean(mF[..., v])) for v, f in enumerate(feats)}, value_lift={f: _f(np.nanmean(mV[..., v])) for v, f in enumerate(feats)},
                    flag_pp_last_layer={f: _f(100.0 * np.nanmean(mF[-1, :, v])) for v, f in enumerate(feats)}, rows_flag={f: int(cF[v]) for v, f in enumerate(feats)})


def level(v_both, v_untr, v_shuf):
    """The answer in three levels (Docs/PLAN_07 section 4)."""
    vs = (v_both, v_untr, v_shuf)
    if any(str(v).startswith("INCOMPLETE") for v in vs): return "incomplete (fewer than 5 seeds)"
    if v_both == "PRESENT": return "L2: beyond untrained AND label-shuffled networks (needs the sepsis labels)"
    if v_untr == "PRESENT" and v_shuf == "PRESENT": return "L1-L2 borderline: beyond each control alone, not beyond the combined band"
    if v_untr == "PRESENT": return "L1: learned from the inputs (beyond the untrained network; a label-shuffled network learns it too)"
    if v_shuf == "PRESENT": return "L1b: beyond the label-shuffled network only (already present at initialisation)"
    if v_untr == "ABSENT" and v_shuf == "ABSENT": return "L0: not beyond the control networks"
    return "unresolved (seed-dependent)"


def direction(nm, n_pos, n_neg, mean_est):
    pos, neg = DIRECTION[nm]
    if n_pos + n_neg > 0:
        if n_pos >= 2 * max(n_neg, 1) or (n_neg == 0): return f"toward {pos} ({n_pos} heads +, {n_neg} -)"
        if n_neg >= 2 * max(n_pos, 1) or (n_pos == 0): return f"toward {neg} ({n_pos} heads +, {n_neg} -)"
        return f"mixed ({n_pos} heads +, {n_neg} -)"
    m = [x for x in mean_est if x is not None and np.isfinite(x)]
    if len(m) and sum(x > 0 for x in m) >= len(m) - 1 and np.mean(m) > 0: return f"no passing head; mean over heads leans toward {pos}"
    if len(m) and sum(x < 0 for x in m) >= len(m) - 1 and np.mean(m) < 0: return f"no passing head; mean over heads leans toward {neg}"
    return "no passing head; no consistent lean"


def verdicts(recs, arms, seeds):
    """Seed rule (pre-registration 5.6, unchanged) for every property and every band. recs: {(arm, seed): analyse(...)}."""
    out = {}
    for arm in arms:
        rs = [recs[(arm, s)] for s in seeds if (arm, s) in recs]
        if not rs: continue
        out[arm] = {}
        for nm in TARGETS:
            T = [r["targets"][nm] for r in rs]; E = {b: [x[b]["E"] for x in T] for b in ("both", "untrained", "shuffled")}
            v = {b: CO.seed_verdict(E[b]) for b in E}; pos = sum(x["both"]["n_pos"] for x in T); neg = sum(x["both"]["n_neg"] for x in T)
            me = [x["mean_est"] for x in T]
            out[arm][nm] = dict(E=E["both"], verdict=v["both"], E_untrained=E["untrained"], verdict_untrained=v["untrained"], E_shuffled=E["shuffled"],
                                verdict_shuffled=v["shuffled"], level=level(v["both"], v["untrained"], v["shuffled"]), heads_pos=pos, heads_neg=neg, mean_est=me,
                                direction=direction(nm, pos, neg, me), n_trained_both=[x["both"]["n_trained"] for x in T],
                                n_beyond_sesoi_trained=[x["n_beyond_sesoi"]["trained"] for x in T], median_abs_trained=[x["median_abs"]["trained"] for x in T],
                                median_abs_untrained=[x["median_abs"]["untrained"] for x in T], median_abs_shuffled=[x["median_abs"]["shuffled"] for x in T])
    return out


def line(name, rec):
    return f"{name:<16s} E (both controls) " + " ".join(f"{nm[:9]}:{rec['targets'][nm]['both']['E']:+d}" for nm in TARGETS)


def _mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else None


def _recs(recs, arm, seeds): return [recs[(arm, s)] for s in seeds if (arm, s) in recs]


def variance_table(recs, arms, seeds):
    """Mean over seeds of the variance summary of every role (the shuffled network is the same for every seed)."""
    out = {}
    for arm in arms:
        rs = _recs(recs, arm, seeds)
        if rs: out[arm] = {role: dict(r2=_mean([r["variance"][role]["r2"] for r in rs]), unique={f: _mean([r["variance"][role]["unique"][f] for r in rs]) for f in FAMILIES})
                           for role in ("trained", "untrained", "shuffled")}
    return out


def fingerprint_table(recs, arms, seeds, group="all"):
    """Per arm: trained and untrained lift / ratio per seed (lists), the shuffled network's (one value), and the trained last-layer lift."""
    out = {}
    for arm in arms:
        rs = [r for r in _recs(recs, arm, seeds) if (r["fingerprint"]["trained"].get(group))]
        if not rs: continue
        g = lambda r, role: r["fingerprint"][role].get(group) or {}
        sh = g(rs[0], "shuffled")
        out[arm] = dict(trained=dict(lift={nm: [g(r, "trained").get("lift", {}).get(nm) for r in rs] for nm in TARGETS},
                                     ratio={nm: [g(r, "trained").get("ratio", {}).get(nm) for r in rs] for nm in RATIOS}),
                        untrained=dict(lift={nm: [g(r, "untrained").get("lift", {}).get(nm) for r in rs] for nm in TARGETS},
                                       ratio={nm: [g(r, "untrained").get("ratio", {}).get(nm) for r in rs] for nm in RATIOS}),
                        shuffled=dict(lift=sh.get("lift") or {}, ratio=sh.get("ratio") or {}),
                        trained_last={nm: [g(r, "trained").get("lift_last_layer", {}).get(nm) for r in rs] for nm in TARGETS})
    return out


def group_fingerprint(recs, arms, seeds, groups=("near_onset", "earlier")):
    """Mean over seeds of the trained lift and ratios in each query-row group (septic sample)."""
    out = {}
    for arm in arms:
        rs = _recs(recs, arm, seeds)
        if not rs: continue
        out[arm] = {}
        for gname in groups:
            fps = [r["fingerprint"]["trained"].get(gname) for r in rs]; fps = [f for f in fps if f]
            if fps: out[arm][gname] = {**{nm: _mean([f["lift"][nm] for f in fps]) for nm in TARGETS}, **{nm: _mean([f["ratio"][nm] for f in fps]) for nm in RATIOS}}
    return out


def variables_table(recs, arms, seeds, feats):
    """Per variable: excess share of attended hours in which it was measured (pp) = trained - max(untrained, shuffled), mean over seeds,
    the number of seeds in which it is in the top 10, the trained share, the value lift and the number of query rows behind the estimate."""
    out = {}
    for arm in arms:
        rs = _recs(recs, arm, seeds)
        if not rs: continue
        per = []
        for r in rs:
            tr, ui, sh = (r["variables"][k]["flag_pp"] for k in ("trained", "untrained", "shuffled"))
            per.append({f: (tr[f] - max(ui[f], sh[f])) if None not in (tr[f], ui[f], sh[f]) else None for f in feats})
        top = [set(sorted([f for f in feats if p[f] is not None], key=lambda f: -p[f])[:10]) for p in per]
        rows = [dict(variable=f, group=GROUP_OF.get(f, ""), excess_pp=_mean([p[f] for p in per]), trained_pp=_mean([r["variables"]["trained"]["flag_pp"][f] for r in rs]),
                     seeds_top10=f"{sum(f in t for t in top)}/{len(top)}", value_lift=_mean([r["variables"]["trained"]["value_lift"][f] for r in rs]),
                     rows=int(rs[0]["variables"]["trained"]["rows_flag"][f])) for f in feats]
        rows.sort(key=lambda d: -np.inf if d["excess_pp"] is None else -d["excess_pp"])
        rows = [d for d in rows if d["excess_pp"] is not None] + [d for d in rows if d["excess_pp"] is None]
        out[arm] = dict(table=rows)
    return out


# ---------------------------------------------------------------- deletion and agreement on the 05 readouts ----------------------------------------------------------------
def readout_targets(store, pts, sev, feats):
    """Hour-level properties of window positions 0..t of every readout (same readouts as 05)."""
    return [hour_targets(store, int(pts["stay"][i]), int(pts["a"][i]), int(pts["t"][i]) + 1, sev, feats) for i in range(len(pts["a"]))]


def property_scores(RTg, pts, name, seed=0):
    """A ranking of hours built from a property (largest first); ties broken at random with a fixed seed."""
    rng = np.random.default_rng(seed); out = []
    for i, Hs in enumerate(RTg):
        n = int(pts["t"][i]) + 1; jit = 1e-6 * rng.random(n)
        if name == "recency": s = np.arange(n, dtype=np.float64)
        elif name == "freshness": s = -Hs["staleness"] + jit
        elif name == "normality": s = -Hs["abnormality"] + jit
        else: s = np.asarray(Hs[name], np.float64) + jit
        out.append(s)
    return out


def _top(s, k):
    v = np.nan_to_num(np.asarray(s, float), nan=-np.inf); return np.argsort(-v, kind="stable")[:k]


def deletion_and_agreement(model, store, pts, RTg, horizon_index=2, rand_seed=0, jitter_seed=0):
    """Per readout: the signed change of the chosen logit when the top 20% of hours of each ranking are set to 'not measured'
    (comprehensiveness, as in 05), Spearman agreement of raw attention with IG / |IG| / each property, top-20% overlap, and the
    properties of the hours each explanation puts in its top 20%. -> dict of per-readout arrays (Drive only)."""
    from scipy.stats import spearmanr
    sc = {"raw_attention": EX.explain(model, store, pts, "raw_attention", horizon_index=horizon_index),
          "integrated_gradients": EX.explain(model, store, pts, "integrated_gradients", horizon_index=horizon_index),
          "random": EX.random_scores(pts, seed=rand_seed)}
    for k_, nm in enumerate(PROPERTY_RANKINGS): sc[nm] = property_scores(RTg, pts, nm, jitter_seed + k_)
    comp = {}; full = None
    for nm in RANKINGS:
        F = EX.faithfulness(model, store, pts, sc[nm], fracs=[0.0, C.CFG.DELETE_FRACTION], horizon_index=horizon_index)
        comp[nm] = F["comprehensiveness"]; full = F["full"]
    N = len(pts["a"]); agree = {k_: np.full(N, np.nan) for k_ in AGREE_WITH}; overlap = {k_: np.full(N, np.nan) for k_ in AGREE_WITH}; chance = np.full(N, np.nan)
    char = {s_: {p_: np.full(N, np.nan) for p_ in CHAR_PROPS} for s_ in ("raw_attention", "integrated_gradients", "abs_integrated_gradients")}
    with _quiet():
        for i in range(N):
            n = int(pts["t"][i]) + 1; att = np.asarray(sc["raw_attention"][i], float); ig = np.asarray(sc["integrated_gradients"][i], float); Hs = RTg[i]
            other = {"integrated_gradients": ig, "abs_integrated_gradients": np.abs(ig), "density": Hs["density"], "lab_draw": Hs["lab_draw"],
                     "freshness": -Hs["staleness"], "recency": np.arange(n, dtype=float), "abnormality": Hs["abnormality"], "severity": Hs["severity"]}
            k = int(round(C.CFG.DELETE_FRACTION * n)); ta = _top(att, k) if k > 0 else None
            if k > 0: chance[i] = k / n
            for nm, x in other.items():
                x = np.asarray(x, float); ok = np.isfinite(att) & np.isfinite(x)
                if ok.sum() >= 3 and np.std(att[ok]) > 0 and np.std(x[ok]) > 0: agree[nm][i] = spearmanr(att[ok], x[ok])[0]
                if k > 0: overlap[nm][i] = len(np.intersect1d(ta, _top(x + 1e-9 * np.random.default_rng(jitter_seed + i).random(n), k))) / k
            props = {"density": Hs["density"], "lab_draw": Hs["lab_draw"], "staleness": Hs["staleness"], "abnormality": Hs["abnormality"],
                     "change": Hs["change"], "severity": Hs["severity"], "hours_back": (n - 1 - np.arange(n)).astype(float)}
            if k > 0:
                for s_, x in (("raw_attention", att), ("integrated_gradients", ig), ("abs_integrated_gradients", np.abs(ig))):
                    top = _top(x, k)
                    for p_, v in props.items():
                        v = np.asarray(v, float); sd = v.std()
                        if sd > 1e-8: char[s_][p_][i] = (v[top].mean() - v.mean()) / sd
    return dict(comp=comp, full=full, agree=agree, overlap=overlap, chance=chance, char=char)


def _pooled(D, names, fn, groups):
    """Per-readout mean over seeds, then a subject-level bootstrap (as 05, call C51)."""
    with _quiet(): X = np.nanmean(np.stack([np.asarray(fn(D[n]), float) for n in names if n in D]), 0)
    m, lo, hi = CA.boot_mean(X, groups); return dict(mean=_f(m), lo=_f(lo), hi=_f(hi))


def deletion_summary(D, arm, seeds, groups):
    names = [f"{arm}_s{s}" for s in seeds if f"{arm}_s{s}" in D]
    if not names: return None
    out = dict(models=names, signed={}, unsigned={}, minus_random_signed={}, minus_random_unsigned={}, agree={}, overlap_minus_chance={}, overlap_ratio={}, char={})
    for nm in RANKINGS:
        out["signed"][nm] = _pooled(D, names, lambda d: d["comp"][nm], groups)
        out["unsigned"][nm] = _pooled(D, names, lambda d: np.abs(d["comp"][nm]), groups)
        if nm != "random":
            out["minus_random_signed"][nm] = _pooled(D, names, lambda d: d["comp"][nm] - d["comp"]["random"], groups)
            out["minus_random_unsigned"][nm] = _pooled(D, names, lambda d: np.abs(d["comp"][nm]) - np.abs(d["comp"]["random"]), groups)
    out["share_attention_deletion_raises_risk"] = _pooled(D, names, lambda d: (d["comp"]["raw_attention"] < 0).astype(float), groups)
    for nm in AGREE_WITH:
        out["agree"][nm] = _pooled(D, names, lambda d: d["agree"][nm], groups)
        out["overlap_minus_chance"][nm] = _pooled(D, names, lambda d: d["overlap"][nm] - d["chance"], groups)
        with _quiet(): out["overlap_ratio"][nm] = _f(np.nanmean([np.nanmean(D[n]["overlap"][nm]) / np.nanmean(D[n]["chance"]) for n in names]))
    for s_ in ("raw_attention", "integrated_gradients", "abs_integrated_gradients"):
        out["char"][s_] = {p_: _pooled(D, names, lambda d: d["char"][s_][p_], groups) for p_ in CHAR_PROPS}
    first = names[0]
    out["primary_seed"] = {nm: _f(np.mean(D[first]["comp"][nm])) for nm in ("raw_attention", "integrated_gradients", "random")}
    return out


# ---------------------------------------------------------------- intervention: a lab draw without new information (FLAG) vs new values (VALUE) ----------------------------------------------------------------
def lab_pairs(store, stay_idx, feats, kind, n_max, seed, subj_of_stay, per_stay=2, min_vars=5, cfg=None):
    """Pairs (stay, k, t) on the analysis window. kind 'insert': no lab variable measured at hour k, and at least `min_vars` lab variables
    have an earlier value in the stay (those are the ones inserted). kind 'value': at least `min_vars` lab variables measured at hour k
    (those are moved). k >= CAUSAL_MIN_K; t drawn in [max(CAUSAL_MIN_T, k + CAUSAL_MIN_GAP), window end], as in 04. At most `per_stay`
    pairs per stay. Halves for discovery / confirmation by a fixed hash of the subject. -> dict of arrays (never printed)."""
    cfg = cfg or C.CFG; fi = {f: k for k, f in enumerate(feats)}; lab = np.array([fi[c] for c in LAB_VARS if c in fi], np.int64); F = store.M.shape[1]
    rng = np.random.default_rng(seed); rec = {k: [] for k in ("a", "k", "t", "stay", "subj")}; masks = []
    for i in rng.permutation(np.asarray(stay_idx)):
        if len(rec["a"]) >= n_max: break
        i = int(i); s0, l = int(store.starts[i]), int(store.lens[i]); n = min(l, cfg.MAX_SEQ_LEN); a = s0 + l - n
        Ms = store.M[s0:s0 + l][:, lab] > 0; before = ((np.cumsum(Ms, 0) - Ms) > 0)[l - n:]; Mw = Ms[l - n:]
        ks = np.arange(cfg.CAUSAL_MIN_K, n); ks = ks[np.maximum(cfg.CAUSAL_MIN_T, ks + cfg.CAUSAL_MIN_GAP) <= n - 1]
        if not len(ks): continue
        if kind == "insert": ok = (Mw[ks].sum(1) == 0) & (before[ks].sum(1) >= min_vars); sel = before
        elif kind == "value": ok = Mw[ks].sum(1) >= min_vars; sel = Mw
        else: raise ValueError(kind)
        ks = ks[ok]
        if not len(ks): continue
        for k in rng.choice(ks, size=min(per_stay, len(ks)), replace=False):
            if len(rec["a"]) >= n_max: break
            k = int(k); t = int(rng.integers(max(cfg.CAUSAL_MIN_T, k + cfg.CAUSAL_MIN_GAP), n)); m = np.zeros(F, bool); m[lab[sel[k]]] = True
            for key, v in (("a", a), ("k", k), ("t", t), ("stay", i), ("subj", int(subj_of_stay.get(int(store.ids[s0]), -1)))): rec[key].append(v)
            masks.append(m)
    P = {k: np.asarray(v, np.int64) for k, v in rec.items()}; P["vars"] = np.stack(masks) if masks else np.zeros((0, F), bool)
    P["half"] = np.array([int(hashlib.sha1(f"{int(s)}|07".encode()).hexdigest(), 16) % 2 for s in P["subj"]], np.int64)
    info = dict(kind=kind, pairs=int(len(P["a"])), stays=int(len(np.unique(P["stay"]))) if len(P["a"]) else 0, subjects=int(len(np.unique(P["subj"]))) if len(P["a"]) else 0,
                mean_vars_changed=float(P["vars"].sum(1).mean()) if len(P["a"]) else None, half_sizes=[int((P["half"] == h).sum()) for h in (0, 1)])
    return P, info


@torch.no_grad()
def run_lab_intervention(model, store, P, kind, value_sd=1.0, batch=16):
    """Per pair and head, at the readout row t and the intervened key k (04 notation, logits in units of the SD of the base row):
         shift  = (dz_tk - mean_{j<=t} dz_tj) / sd   the change of the row-centred logit of hour k: attention moving toward k (+) or away (-)
         d      = dz_tk / sd                          as 04
         dshare = change of the share of the row's attention mass on hour k
       and dlogit (3) at t. Conditions: insert -> flag_s1, carry_s1, carry_s0; value -> value_s1. -> dict of per-pair arrays (Drive only)."""
    N = len(P["a"]); conds = CONDITIONS[kind]; mh = attention_modules(model); L_, H_ = len(mh), mh[0].num_heads; dev = RT.device
    out = {f"{c}__{s}": np.full((N, L_, H_), np.nan) for c in conds for s in ("shift", "d", "dshare")}
    out.update({f"{c}__dlogit": np.full((N, 3), np.nan) for c in conds}); out["base_logit"] = np.full((N, 3), np.nan); out["carry_minus_imputed"] = np.full(N, np.nan)
    was = model.training; model.eval()
    for s in range(0, N, batch):
        ix = np.arange(s, min(N, s + batch)); items = [CA._item(store, int(P["a"][i]), int(P["t"][i]) + 1) for i in ix]
        b = to_dev(collate(items)); B = len(ix); bi = torch.arange(B, device=dev)
        kv = torch.as_tensor(P["k"][ix], device=dev); tv = torch.as_tensor(P["t"][ix], device=dev); vm = torch.as_tensor(P["vars"][ix], device=dev)
        sel = torch.zeros(b["M"].shape, dtype=torch.bool, device=dev); sel[bi, kv] = vm
        base = CA.forward(model, b); e = AT.embed(model, b)
        X, M, D, XL = b["X"].float(), b["M"].float(), b["D"].float(), b["XL"].float()
        def spliced(X2, M2, D2, XL2):
            with torch.autocast(device_type=dev.type, enabled=False):
                e2 = model.embed(X2, M2, D2, XL2, b["S"].float(), b["G"], b["hrs"].float(), b["E"].float())
            e1 = e.clone(); e1[bi, kv] = e2[bi, kv]; return CA.forward(model, b, e=e1)
        res = {}
        if kind == "insert":
            with torch.autocast(device_type=dev.type, enabled=False): xh, _ = model.decay(X, M, D, XL)
            M2 = torch.where(sel, torch.ones_like(M), M); D2 = torch.where(sel, torch.zeros_like(D), D)
            res["flag_s1"] = spliced(torch.where(sel, xh, X), M2, D2, torch.where(sel, xh, XL))       # continuous pathway unchanged at hour k
            X3 = torch.where(sel, XL, X); res["carry_s1"] = spliced(X3, M2, D2, XL)
            Dn = D2.clone(); dh = (b["hrs"][:, 1:] - b["hrs"][:, :-1]).float(); T = X.shape[1]
            for j in range(1, T):
                upd = (j > kv)[:, None] & vm
                Dn[:, j] = torch.where(upd, torch.where(M2[:, j] > 0, torch.zeros_like(Dn[:, j]), Dn[:, j - 1] + dh[:, j - 1, None]), Dn[:, j])
            b0 = dict(b); b0.update(X=X3, M=M2, D=Dn); res["carry_s0"] = CA.forward(model, b0)
            cm = torch.where(sel, (XL - xh).abs(), torch.zeros_like(XL)).sum((1, 2)) / sel.sum((1, 2)).clamp(min=1)
            out["carry_minus_imputed"][ix] = cm.double().cpu().numpy()
        elif kind == "value":
            sg = torch.where(X >= 0, torch.ones_like(X), -torch.ones_like(X)); X2 = torch.where(sel, X + float(value_sd) * sg, X)
            res["value_s1"] = spliced(X2, M, D, torch.where(sel, X2, XL))
        else: raise ValueError(kind)
        zb = base["Z"][bi, :, :, tv, :]; ab = base["A"][bi, :, :, tv, :]; T = zb.shape[-1]
        vis = (torch.arange(T, device=dev)[None, :] <= tv[:, None])[:, None, None, :]; nvis = vis.sum(-1).clamp(min=1).float()
        zb0 = torch.where(vis, zb, torch.zeros_like(zb)); mu = zb0.sum(-1) / nvis
        sd = (torch.where(vis, (zb0 - mu[..., None]) ** 2, torch.zeros_like(zb0)).sum(-1) / nvis).sqrt().clamp(min=1e-6)
        shb = torch.where(vis, ab, torch.zeros_like(ab)); shb = shb / shb.sum(-1, keepdim=True).clamp(min=1e-30)
        for c, r in res.items():
            zc = r["Z"][bi, :, :, tv, :]; ac = r["A"][bi, :, :, tv, :]
            dz = torch.where(vis, zc - zb, torch.zeros_like(zb)); dk = dz[bi, :, :, kv]; cmn = dz.sum(-1) / nvis
            shc = torch.where(vis, ac, torch.zeros_like(ac)); shc = shc / shc.sum(-1, keepdim=True).clamp(min=1e-30)
            out[f"{c}__shift"][ix] = ((dk - cmn) / sd).double().cpu().numpy(); out[f"{c}__d"][ix] = (dk / sd).double().cpu().numpy()
            out[f"{c}__dshare"][ix] = (shc[bi, :, :, kv] - shb[bi, :, :, kv]).double().cpu().numpy()
            out[f"{c}__dlogit"][ix] = (r["logits"][bi, tv] - base["logits"][bi, tv]).double().cpu().numpy()
        out["base_logit"][ix] = base["logits"][bi, tv].double().cpu().numpy()
        del base, res
    if was: model.train()
    return out


def _eff(raw, P, cond, m, stat="shift"):
    mean, lo, hi = CA.boot_mean(raw[f"{cond}__{stat}"][m], P["subj"][m]); return dict(mean=mean, lo=lo, hi=hi)


def intervention_record(tr, init, shuf, P, cond, cfg=None):
    """Discovery on half 0, confirmation on half 1 (subject hash), with the rules of 04 (CA.passes / CA.confirms) and three bands as in `analyse`."""
    cfg = cfg or C.CFG; A_, B_ = P["half"] == 0, P["half"] == 1; g = P["subj"]; roles = (("trained", tr), ("untrained", init), ("shuffled", shuf))
    e = {role: (_eff(r, P, cond, A_), _eff(r, P, cond, B_)) for role, r in roles}; res = {}
    for label, members in (("both", ("untrained", "shuffled")), ("untrained", ("untrained",)), ("shuffled", ("shuffled",))):
        v = np.concatenate([np.abs(e[r][0]["mean"]).ravel() for r in members])
        band = float(np.nanpercentile(v, cfg.CORR_BAND_Q)) if np.isfinite(v).any() else float("nan"); thr = max(band, cfg.CORR_SESOI) if np.isfinite(band) else cfg.CORR_SESOI
        ok = lambda role: CA.passes(e[role][0], thr) & CA.confirms(e[role][0], e[role][1], cfg)
        okt = ok("trained"); n_ctl = {r: int(ok(r).sum()) for r in members}
        res[label] = dict(band=band, threshold=thr, n_trained=int(okt.sum()), n_controls=n_ctl, E=int(okt.sum()) - max(n_ctl.values()),
                          n_toward=int((okt & (e["trained"][0]["mean"] > 0)).sum()), n_away=int((okt & (e["trained"][0]["mean"] < 0)).sum()))
    def mm(raw, stat, absval=False):
        x = raw[f"{cond}__{stat}"]; x = np.abs(x) if absval else x; m, lo, hi = CA.boot_mean(x.reshape(len(x), -1).mean(1), g); return dict(mean=_f(m), lo=_f(lo), hi=_f(hi))
    def ml(raw, k=2, std=False):
        x = raw[f"{cond}__dlogit"][:, k]
        if std: x = x / max(float(np.nanstd(raw["base_logit"][:, k])), 1e-12)
        m, lo, hi = CA.boot_mean(x, g); return dict(mean=_f(m), lo=_f(lo), hi=_f(hi))
    with _quiet():
        by_layer = {role: _l(np.nanmean(r[f"{cond}__shift"], (0, 2))) for role, r in roles}
    return dict(cond=cond, n_pairs=int(len(g)), n_half=[int(A_.sum()), int(B_.sum())], **res, mean_shift={role: mm(r, "shift") for role, r in roles},
                mean_abs_shift={role: mm(r, "shift", True) for role, r in roles}, mean_dshare={role: mm(r, "dshare") for role, r in roles},
                dlogit_t6={role: ml(r) for role, r in roles}, dlogit_t6_sd={role: ml(r, std=True) for role, r in roles}, shift_by_layer=by_layer)


def intervention_verdicts(recs, arms, seeds, conds):
    out = {}
    for arm in arms:
        for cond in conds:
            rs = [recs[(arm, s, cond)] for s in seeds if (arm, s, cond) in recs]
            if not rs: continue
            E = {b: [r[b]["E"] for r in rs] for b in ("both", "untrained", "shuffled")}; v = {b: CO.seed_verdict(E[b]) for b in E}
            out.setdefault(arm, {})[cond] = dict(E=E["both"], verdict=v["both"], E_untrained=E["untrained"], verdict_untrained=v["untrained"], E_shuffled=E["shuffled"],
                                                 verdict_shuffled=v["shuffled"], level=level(v["both"], v["untrained"], v["shuffled"]),
                                                 toward=sum(r["both"]["n_toward"] for r in rs), away=sum(r["both"]["n_away"] for r in rs),
                                                 mean_shift=[r["mean_shift"]["trained"]["mean"] for r in rs], mean_abs_shift=[r["mean_abs_shift"]["trained"]["mean"] for r in rs],
                                                 mean_abs_shift_untrained=[r["mean_abs_shift"]["untrained"]["mean"] for r in rs],
                                                 dlogit_t6=[r["dlogit_t6"]["trained"]["mean"] for r in rs], dlogit_t6_untrained=[r["dlogit_t6"]["untrained"]["mean"] for r in rs],
                                                 dlogit_t6_sd=[r["dlogit_t6_sd"]["trained"]["mean"] for r in rs])
    return out


# ---------------------------------------------------------------- the fill-in tables, printed in the order of Docs/RESULTS_07_FILL_IN.md ----------------------------------------------------------------
def _fmt(x, nd=3, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(d, nd=3):
    if not d or d.get("mean") is None: return "n/a"
    return f"{d['mean']:+.{nd}f} [{_fmt(d['lo'], nd)}, {_fmt(d['hi'], nd)}]"


def _rng(vals, nd=3):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return "n/a" if not v else (f"{np.mean(v):+.{nd}f} ({min(v):+.{nd}f} to {max(v):+.{nd}f})")


def report_tables(S, only=None):
    """All fill-in tables as one markdown string (or only the sections named in `only`: describe, targets, variance, fingerprint, variables,
    deletion, septic, intervention, headline). S = the summary dict that notebook 07 saves as reports/07_summary.json."""
    L = []; P = L.append; arms = list(S.get("arms") or ("softmax", "sigmoid")); want = lambda k: only is None or k in only
    if only is None: P(f"# Notebook 07 results (EXPLORATORY, FIT/VAL only) | core {str(S.get('core_commit'))[:12]} | plan sha256 {str(S.get('plan_sha256'))[:12]} | seeds {S.get('seeds')}\n")
    d = S.get("describe") or {}
    if d and want("describe"):
        P(f"Analysis pairs: {d.get('n_pairs'):,} (t, j) pairs on {S.get('n_stays_main')} stays. Largest within-row correlation between two properties: "
          f"{d['max_abs_corr']['pair']} r = {d['max_abs_corr']['r']}. VIF: " + ", ".join(f"{k} {v}" for k, v in d["vif"].items()) + "\n")
    T = S.get("targets") or {}
    for arm in [a for a in arms if a in T and want("targets")]:
        P(f"\n## Table 7.1{'a' if arm == 'softmax' else 'b'} · What does attention follow? {arm} (head screen, v3 rule, 5 seeds)\n")
        P("| Property | E per seed, both controls | Verdict | vs untrained only | vs shuffled only | Level | Direction | median abs(b): trained / untrained / shuffled |")
        P("|---|---|---|---|---|---|---|---|")
        for nm in TARGETS:
            r = T[arm][nm]
            mags = " / ".join(_fmt(_mean(r[k]), 3, False) for k in ("median_abs_trained", "median_abs_untrained", "median_abs_shuffled"))
            P(f"| {nm} | {r['E']} | {r['verdict']} | {r['E_untrained']} {r['verdict_untrained']} | {r['E_shuffled']} {r['verdict_shuffled']} | {r['level'].split(':')[0]} | {r['direction']} | {mags} |")
    V = S.get("variance") or {}
    if V and want("variance"):
        va = [a for a in arms if a in V]
        P("\n## Table 7.2 · Share of the within-row variation of attention logits explained (unique Delta R^2, mean over heads and seeds)\n")
        P("| Family | " + " | ".join(f"{a} trained | {a} untrained | {a} shuffled" for a in va) + " |"); P("|---|" + "---|" * (3 * len(va)))
        for f in list(FAMILIES) + ["all nine (R^2)"]:
            cells = []
            for a in va:
                for role in ("trained", "untrained", "shuffled"):
                    x = V[a][role]["r2"] if f.startswith("all") else V[a][role]["unique"].get(f); cells.append(_fmt(x, 3, False))
            P(f"| {f} | " + " | ".join(cells) + " |")
    FP = S.get("fingerprint") or {}
    if FP and want("fingerprint"):
        P("\n## Table 7.3 · Attention fingerprint: attended hours vs the average visible hour (lift in within-row SD units; mean over all heads; trained = mean (range) over seeds)\n")
        fa = [a for a in arms if a in FP]
        P("| Property | " + " | ".join(f"{a} trained | {a} untrained | {a} shuffled" for a in fa) + " |"); P("|---|" + "---|" * (3 * len(fa)))
        for nm in TARGETS + RATIOS:
            cells = []; key = "lift" if nm in TARGETS else "ratio"
            for a in fa: cells += [_rng(FP[a]["trained"][key][nm]), _fmt(_mean(FP[a]["untrained"][key][nm])), _fmt(FP[a]["shuffled"][key].get(nm))]
            P(f"| {nm} | " + " | ".join(cells) + " |")
        P("\nRows 1-9: lift in SD units (+ = attended hours have more of the property than the average visible hour). Last three rows: weight on that hour (or block) "
          "divided by its uniform share (1 = no preference).")
        P("\nLast layer only (trained, mean over seeds): " + "; ".join(f"{a}: " + ", ".join(f"{nm} {_fmt(_mean(FP[a]['trained_last'][nm]), 2)}" for nm in TARGETS) for a in fa))
    VA = S.get("variables") or {}
    if VA and want("variables"):
        P("\n## Table 7.4 · Which variables? Excess share of attended hours in which the variable was measured (percentage points, trained minus the larger control; mean over seeds)\n")
        for a in arms:
            if a not in VA: continue
            P(f"\n**{a}** · top 10, then the 5 most avoided\n"); P("| Rank | Variable | Group | Excess (pp) | Trained (pp) | Seeds in top 10 | Value lift (trained) | Query rows used |"); P("|---|---|---|---|---|---|---|---|")
            rows = [r for r in VA[a]["table"] if r["excess_pp"] is not None]
            for k_, r in enumerate(rows[:10] + rows[-5:]):
                P(f"| {k_ + 1 if k_ < 10 else 'avoided'} | {r['variable']} | {r['group']} | {_fmt(r['excess_pp'], 2)} | {_fmt(r['trained_pp'], 2)} | {r['seeds_top10']} | {_fmt(r['value_lift'], 3)} | {r['rows']:,} |")
    DL = S.get("deletion") or {}
    if DL and want("deletion"):
        P("\n## Table 7.5 · Deletion test with rankings built from each property (t+6 logit, top 20% of hours set to 'not measured', 05 readouts, seeds pooled per readout)\n")
        P("Signed = f(full) - f(deleted): negative means the predicted risk ROSE. Unsigned = |signed|.\n")
        P("| Ranking | " + " | ".join(f"{a} signed | {a} unsigned | {a} unsigned minus random" for a in arms if DL.get(a)) + " |"); P("|---|" + "---|" * (3 * len([a for a in arms if DL.get(a)])))
        for nm in RANKINGS:
            cells = []
            for a in arms:
                if not DL.get(a): continue
                cells += [_ci(DL[a]["signed"][nm]), _ci(DL[a]["unsigned"][nm]), _ci(DL[a]["minus_random_unsigned"].get(nm)) if nm != "random" else "ref"]
            P(f"| {nm} | " + " | ".join(cells) + " |")
        for a in arms:
            if DL.get(a):
                P(f"\n{a}: share of readouts where deleting the most-attended hours RAISES the risk: {_ci(DL[a]['share_attention_deletion_raises_risk'])} | "
                  f"primary seed (05 check): raw attention {_fmt(DL[a]['primary_seed']['raw_attention'], 4)}, IG {_fmt(DL[a]['primary_seed']['integrated_gradients'], 4)}, random {_fmt(DL[a]['primary_seed']['random'], 4)}")
        P("\n## Table 7.6 · Does raw attention point at the same hours as IG, or as a property? (per-readout Spearman; top-20% overlap vs chance)\n")
        P("| Compared with | " + " | ".join(f"{a} Spearman | {a} top-20% overlap minus chance | {a} overlap / chance" for a in arms if DL.get(a)) + " |"); P("|---|" + "---|" * (3 * len([a for a in arms if DL.get(a)])))
        for nm in AGREE_WITH:
            cells = []
            for a in arms:
                if DL.get(a): cells += [_ci(DL[a]["agree"][nm]), _ci(DL[a]["overlap_minus_chance"][nm]), _fmt(DL[a]["overlap_ratio"][nm], 2, False)]
            P(f"| {nm} | " + " | ".join(cells) + " |")
        P("\nWhat the top-20% hours of each explanation look like (SD units vs the average visible hour):\n")
        for a in arms:
            if not DL.get(a): continue
            P(f"\n**{a}**\n"); P("| Property | raw attention top 20% | IG top 20% (raise risk) | abs(IG) top 20% |"); P("|---|---|---|---|")
            for p_ in CHAR_PROPS: P(f"| {p_} | " + " | ".join(_ci(DL[a]["char"][s_][p_]) for s_ in ("raw_attention", "integrated_gradients", "abs_integrated_gradients")) + " |")
    SP = S.get("septic") or {}
    if SP and want("septic"):
        P(f"\n## Table 7.7 · Septic-enriched sample (G7). Eligible septic VAL stays: {SP.get('n_septic_eligible')}; matched non-septic: {SP.get('n_matched')}; "
          f"{'UNDERPOWERED (< 200 septic stays): describe only' if SP.get('underpowered') else 'powered as planned'}\n")
        if SP.get("verdicts"):
            P("| Property | " + " | ".join(f"{a} septic: E / verdict | {a} matched non-septic: E / verdict" for a in arms) + " |"); P("|---|" + "---|" * (2 * len(arms)))
            for nm in TARGETS:
                cells = []
                for a in arms:
                    for smp in ("septic", "nonseptic"):
                        r = (SP["verdicts"].get(smp) or {}).get(a, {}).get(nm); cells.append(f"{r['E']} {r['verdict']}" if r else "n/a")
                P(f"| {nm} | " + " | ".join(cells) + " |")
        if SP.get("near_onset"):
            P("\nNear onset (query hours within 6 h of onset) vs earlier hours of the same septic stays, trained models, lift (mean over seeds):\n")
            P("| Property | " + " | ".join(f"{a} near onset | {a} earlier" for a in arms) + " |"); P("|---|" + "---|" * (2 * len(arms)))
            for nm in TARGETS + RATIOS:
                cells = []
                for a in arms:
                    for g in ("near_onset", "earlier"): cells.append(_fmt((SP["near_onset"].get(a) or {}).get(g, {}).get(nm)))
                P(f"| {nm} | " + " | ".join(cells) + " |")
    IV = S.get("intervention") or {}
    if IV.get("verdicts") and want("intervention"):
        npairs = lambda x: x.get("pairs") if isinstance(x, dict) else x
        P(f"\n## Table 7.8 · Intervention on hour k: a lab draw that brings no new value (FLAG) vs new lab values (VALUE). Pairs: insert {npairs(IV.get('pairs_insert'))}, value {npairs(IV.get('pairs_value'))}\n")
        P("shift = change of hour k's row-centred logit at the readout, in SD of the row (+ = attention moves toward hour k).\n")
        P("| Condition | Arm | E per seed, both | Verdict | vs untrained | vs shuffled | Heads toward / away | Mean shift (seeds) | Mean shift, untrained | Delta t+6 logit (seeds) | Delta t+6 logit, untrained |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for cond in ("flag_s1", "carry_s1", "carry_s0", "value_s1"):
            for a in arms:
                r = (IV["verdicts"].get(a) or {}).get(cond)
                if not r: continue
                P(f"| {cond} | {a} | {r['E']} | {r['verdict']} | {r['verdict_untrained']} | {r['verdict_shuffled']} | {r['toward']} / {r['away']} | {_rng(r['mean_shift'])} | "
                  f"{_rng(r['mean_abs_shift_untrained'])} (abs) | {_rng(r['dlogit_t6'])} | {_rng(r['dlogit_t6_untrained'])} |")
        if IV.get("flag_vs_value"):
            P("\nFLAG vs VALUE, mean |shift| over heads (trained, per seed): " + "; ".join(f"{a}: flag {_rng(v['flag'])}, value {_rng(v['value'])}, ratio flag/value {_rng(v['ratio'], 2)}" for a, v in IV["flag_vs_value"].items()))
        if IV.get("carry_minus_imputed") is not None:
            P(f"\nDiagnostic: in CARRY the inserted value differs from the value the model was already using by {IV['carry_minus_imputed']} SD on average (FLAG differs by 0 by construction).")
    H = S.get("headline") or []
    if H and want("headline"):
        P("\n## Headline (generated from the pre-specified reading rules of Docs/PLAN_07, section 4)\n"); [P(f"- {h}") for h in H]
    return "\n".join(L)


def headline(S):
    """Sentences generated mechanically from the verdicts, so the reading cannot drift after the results are seen."""
    out = []; T = S.get("targets") or {}
    for arm, tab in T.items():
        l2 = [nm for nm, r in tab.items() if r["level"].startswith("L2")]; l1 = [nm for nm, r in tab.items() if r["level"].startswith("L1:") or r["level"].startswith("L1-L2")]
        named = lambda names: ", ".join(nm + " (" + tab[nm]["direction"] + ")" for nm in names)
        if l2: out.append(f"{arm}: attention follows {named(l2)} beyond both control networks (level 2).")
        if l1: out.append(f"{arm}: attention follows {named(l1)} beyond the untrained network, but a label-shuffled network learns the same (level 1: a property of the inputs, not of sepsis).")
        if not l2 and not l1: out.append(f"{arm}: none of the nine properties is followed beyond the control networks in 5 of 5 seeds.")
        if "severity" in tab: out.append(f"{arm}: severity in the joint model: {tab['severity']['verdict']} (03's pre-registered verdict is unchanged by this exploratory analysis).")
    V = S.get("variance") or {}
    for arm, v in V.items():
        fam = v["trained"]["unique"]; best = max((k for k in fam if fam[k] is not None), key=lambda k: fam[k], default=None)
        if best: out.append(f"{arm}: the family that explains most within-row variation of trained attention on its own is '{best}' (unique R^2 {fam[best]:.3f}; all nine together {_fmt(v['trained']['r2'], 3, False)}).")
    DL = S.get("deletion") or {}
    for arm, d in DL.items():
        if not d: continue
        u = d["minus_random_unsigned"]["raw_attention"]
        word = "more than" if (u["lo"] is not None and u["lo"] > 0) else ("less than" if (u["hi"] is not None and u["hi"] < 0) else "no more than")
        out.append(f"{arm}: deleting the most-attended hours moves the prediction {word} deleting random hours, ignoring direction (unsigned minus random {_ci(u)}).")
    IV = (S.get("intervention") or {}).get("verdicts") or {}
    for arm, v in IV.items():
        f, val = v.get("flag_s1"), v.get("value_s1")
        if f: out.append(f"{arm}: inserting a lab draw that adds no new value: attention shift {f['verdict']} ({f['level'].split(':')[0]}), heads toward/away {f['toward']}/{f['away']}.")
        if val: out.append(f"{arm}: moving lab values 1 SD from normal: attention shift {val['verdict']} ({val['level'].split(':')[0]}), heads toward/away {val['toward']}/{val['away']}.")
    return out
