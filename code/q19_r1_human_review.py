"""q19 - R1 Phase 1B: the classifier and the primary contrast against the single-rater
human review (amendment A39, revision 3). POST HOC, prompted by the R1 reviews.

    python -P q19_r1_human_review.py

Reads the sealed q17 keys and the q18 labels (never the workbooks), the frozen cohort and
the A35/A37 reference files. Every Unclear answer is carried through three readings, as
Section 4.4 of R1_REVISED_ANALYSIS_PLAN.md fixes them:

    confirmed  Unclear counts as 0   (primary for every model and prevalence)
    decided    Unclear set aside, decided weights scaled up to the stratum frame
    upper      Unclear counts as 1

No answer is edited, recoded or resolved, and the rater's notes are not read.

Estimation unit. The q17 strata are kept, except that the take-all stratum is split by
classifier class: it is the union of the census of class A and C serious-harm events and of
every other death, so each part is its own census. Weights are frame / n within that cell.

Writes
    11_ANALYSIS/R1_HUMAN_REVIEW_RESULTS.json
    11_ANALYSIS/R1_TABLES/H01..H12 *.csv
    11_ANALYSIS/R1_TABLES/R1_PAIR_FRAME_FULL.csv  (the full candidate pair frame, rebuilt
                                                   with the q16 code and checked against q16)
"""
from __future__ import annotations
import os, sys, json, hashlib, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
import paths as P
import statlib as S

RV = os.path.join(P.ANNOT(), "R1_REVIEW")
OUT = os.path.join(P.ANALYSIS(), "R1_HUMAN_REVIEW_RESULTS.json")
TAB = os.path.join(P.ANALYSIS(), "R1_TABLES")
PAIR_CACHE = os.path.join(TAB, "R1_PAIR_FRAME_FULL.csv")
SEED = 20261115
NB = 2000
M_IMP = 50
N_PBA = 1000
EPP_FLOOR = 10
COMPARED = ["A_ROBOTIC", "B_NAVIGATION", "C_INTEGRATED"]
CLASSES = COMPARED + ["D_UNCERTAIN", "E_IMAGING"]
PRIORITY = ["C_INTEGRATED", "A_ROBOTIC", "B_NAVIGATION", "E_IMAGING", "D_UNCERTAIN"]
SYS2CLS = {"Robot": "A_ROBOTIC", "Navigation": "B_NAVIGATION",
           "Robot + navigation": "C_INTEGRATED", "Imaging only": "E_IMAGING",
           "Can't tell": "D_UNCERTAIN"}
READINGS = ["confirmed", "decided", "upper"]
LEVELS = {"cls": ("B_NAVIGATION", ["A_ROBOTIC", "C_INTEGRATED"]),
          "era": ("2023_2026", ["2018_2022", "2012_2017", "pre2012"]),
          "source": ("manufacturer", ["other"])}
UNLINKED = ["CAP", "XB", "NM", "LO"]
HARMS = ["Death", "Cord or nerve injury", "Bleeding or vessel injury",
         "Dural tear or CSF leak", "Organ injury", "Later operation", "Lasting disability",
         "Other"]
# classifier components grouped as the R1 questions group them (Section 4.2)
CLF_COMPONENT = {
    "Death": ["pat_death"],
    "Cord or nerve injury": ["pat_spinal_cord_injury", "pat_neuro_injury_any", "pat_motor_deficit"],
    "Bleeding or vessel injury": ["pat_vascular_injury", "pat_hemorrhage"],
    "Dural tear or CSF leak": ["pat_dural_injury", "pat_csf_leak"],
    "Organ injury": ["pat_visceral_injury"],
    "Later operation": ["pat_reoperation"],
    "Lasting disability": ["pat_permanent_impairment"],
}


# ------------------------------------------------------------------ helpers
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def era(y):
    if not np.isfinite(y):
        return "unknown"
    return "pre2012" if y < 2012 else "2012_2017" if y < 2018 else "2018_2022" if y < 2023 else "2023_2026"


def source(code):
    return "manufacturer" if "manufacturer" in str(code).lower() else "other"


def rnd(x, k=6):
    # 6 decimals by default (A39 number check): the deliverables print 2, or 1 as a percentage, and a value
    # stored at 4 can sit on a tie that then rounds the wrong way.
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), k)


def cp(k, n):
    if n == 0:
        return None, None, None
    p, lo, hi = S.clopper_pearson(int(k), int(n))
    return p, lo, hi


def pct_ci(series):
    s = pd.Series(series).dropna()
    if len(s) < 50:
        return None, None
    return float(s.quantile(0.025)), float(s.quantile(0.975))


# ------------------------------------------------------------------ weighted logistic
def build_X(cols, covars, dom):
    X, names, dropped = [np.ones(len(dom))], ["intercept"], []
    for c in covars:
        ref, others = LEVELS[c]
        v = np.asarray(cols[c])
        for lv in others:
            col = (v == lv).astype(float)
            if col[dom].sum() == 0:
                dropped.append(f"{c}[{lv}] absent from the domain")
                continue
            X.append(col)
            names.append(f"{c}[{lv} vs {ref}]")
    return np.column_stack(X), names, dropped


def _fit(X, y, w, firth):
    p = X.shape[1]
    beta, conv = np.zeros(p), False
    for _ in range(300):
        pr = expit(X @ beta)
        W = w * pr * (1 - pr)
        inv = np.linalg.pinv(X.T @ (X * W[:, None]))
        u = X.T @ (w * (y - pr))
        if firth:
            h = W * np.einsum("ij,jk,ik->i", X, inv, X)
            u = u + X.T @ (h * (0.5 - pr))
        step = inv @ u
        mx = float(np.max(np.abs(step)))
        if mx > 2.0:
            step *= 2.0 / mx
        beta = beta + step
        if mx < 1e-9:
            conv = True
            break
    return beta, conv


def wlogit(X, y, w, strata, names, variance="sandwich", check_sep=True):
    """Weighted logistic regression. Firth when any p03 trigger fires. Variance either the
    stratified linearisation (with-replacement approximation, no finite-population
    correction) or model-based."""
    dom = w > 0
    n_ev = int(((y > 0.5) & dom).sum())
    n_par = X.shape[1] - 1
    sep, why = (S.has_separation(X[dom], np.round(y[dom]), detail=True) if check_sep
                else (False, "not checked"))
    beta, conv = _fit(X, y, w, False)
    big = bool(np.max(np.abs(beta[1:])) > 5) if n_par else False
    trig = [t for t, f in (("events per parameter below 10", n_ev < EPP_FLOOR * n_par),
                           ("separation", bool(sep)), ("non-convergence", not conv),
                           ("coefficient above 5", big)) if f]
    if trig:
        beta, conv = _fit(X, y, w, True)
    pr = expit(X @ beta)
    Ainv = np.linalg.pinv(X.T @ (X * (w * pr * (1 - pr))[:, None]))
    if variance == "sandwich":
        U = X * (w * (y - pr))[:, None]
        B = np.zeros((X.shape[1], X.shape[1]))
        for s in np.unique(strata):
            m = strata == s
            nh = int(m.sum())
            if nh < 2:
                continue
            D = U[m] - U[m].mean(axis=0)
            B += nh / (nh - 1) * D.T @ D
        V = Ainv @ B @ Ainv
    else:
        V = Ainv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    return {"n_rows": int(dom.sum()), "n_events_unweighted": n_ev,
            "weighted_n": rnd(w[dom].sum(), 1), "weighted_events": rnd((w * y)[dom].sum(), 1),
            "n_parameters": n_par, "estimator": "Firth penalized" if trig else "maximum likelihood",
            "firth_triggers": trig, "separation_detail": why if sep else "", "converged": bool(conv),
            "variance": variance, "beta": beta.tolist(), "vcov": V.tolist(),
            "estimates": [{"term": nm, "beta": rnd(b, 5), "se": rnd(s_, 5), "or": rnd(np.exp(b)),
                           "lci": rnd(np.exp(b - 1.96 * s_)), "uci": rnd(np.exp(b + 1.96 * s_)),
                           "p": rnd(pp, 6)}
                          for nm, b, s_, pp in zip(names, beta, se, p)]}


def term(rec, name):
    for e in rec["estimates"]:
        if e["term"].startswith(name):
            return e
    return None


def rubin(betas, varis, names):
    b, v = np.asarray(betas), np.asarray(varis)
    M = len(b)
    Q, U, B = b.mean(0), v.mean(0), b.var(0, ddof=1)
    T = U + (1 + 1 / M) * B
    out = []
    for j, nm in enumerate(names):
        r = (1 + 1 / M) * B[j] / U[j] if U[j] > 0 else np.inf
        nu = (M - 1) * (1 + 1 / r) ** 2 if r > 0 else 1e9
        t = stats.t.ppf(0.975, nu)
        se = np.sqrt(T[j])
        out.append({"term": nm, "beta": rnd(Q[j], 5), "se": rnd(se, 5), "or": rnd(np.exp(Q[j])),
                    "lci": rnd(np.exp(Q[j] - t * se)), "uci": rnd(np.exp(Q[j] + t * se)),
                    "p": rnd(2 * (1 - stats.t.cdf(abs(Q[j] / se), nu)), 6),
                    "fraction_missing_info": rnd(r / (1 + r), 3) if np.isfinite(r) else None})
    return out


# ------------------------------------------------------------------ data
def load_sample():
    k = pd.read_csv(os.path.join(RV, "_SEALED_R1_SIMPLE_KEY_EVENTS.csv"), dtype=str,
                    keep_default_na=False)
    lab = pd.read_csv(os.path.join(RV, "R1_RATER2_LABELS_EVENTS.csv"), dtype=str,
                      keep_default_na=False)
    d = k.merge(lab, on="review_id", how="inner", validate="1:1")
    if not (len(d) == len(k) == len(lab) == 577):
        raise SystemExit("q19 REFUSED: key and labels do not join one to one")
    d["cls"] = d["technology_class_primary"]
    d["hcls"] = d["SYSTEM"].map(SYS2CLS).fillna("")
    d["cell"] = np.where(d["stratum2"] == "POS_TAKEALL", "POS_TAKEALL_" + d["cls"].str[0],
                         d["stratum2"])
    n_cell = d.groupby("cell")["cell"].transform("size").astype(float)
    d["frame"] = np.where(d["stratum2"] == "POS_TAKEALL", n_cell, d["frame2_n"].astype(float))
    if not np.allclose(d["frame"] / n_cell, d["weight_final"].astype(float)):
        raise SystemExit("q19 REFUSED: weights do not equal frame over sample within cell")
    d["pos"] = d["stratum2"].str.startswith("POS")
    if not (d["pos"] == (pd.to_numeric(d["serious_harm"]) == 1)).all():
        raise SystemExit("q19 REFUSED: positive strata do not match the classifier label")
    d["abc"] = d["cls"].isin(COMPARED)
    d["era"] = pd.to_numeric(d["year_received"], errors="coerce").map(era)
    d["source"] = d["report_source_code"].map(source)
    d["tier"] = pd.to_numeric(d["pedicle_tier"], errors="coerce").astype("Int64")
    d["keys"] = [[a] + [x for x in str(b).split(";") if x and x != a]
                 for a, b in zip(d["mdr_report_key"], d["linked_report_keys"])]
    return d


def arrays(d):
    cells = sorted(d["cell"].unique())
    return {"cell": d["cell"].map({c: i for i, c in enumerate(cells)}).to_numpy(),
            "cells": cells, "frame": d["frame"].to_numpy(float),
            "sh": d["SERIOUS_HARM"].to_numpy(), "pos": d["pos"].to_numpy(),
            "cls": d["cls"].to_numpy(), "hcls": d["hcls"].to_numpy(), "abc": d["abc"].to_numpy()}


def read_y(a, ans, r):
    nc = len(a["cells"])
    cell, frame = a["cell"], a["frame"]
    n_cell = np.bincount(cell, minlength=nc).astype(float)
    if r == "decided":
        keep = ans != "Unclear"
        nd = np.bincount(cell, weights=keep.astype(float), minlength=nc)[cell]
        w = np.where(keep & (nd > 0), frame / np.where(nd > 0, nd, 1), 0.0)
        y = (ans == "Yes").astype(float)
    else:
        w = frame / n_cell[cell]
        y = ((ans == "Yes") | ((ans == "Unclear") & (r == "upper"))).astype(float)
    return y, w


def est(a, r):
    y, w = read_y(a, a["sh"], r)
    pos, cls, hcls, abc = a["pos"], a["cls"], a["hcls"], a["abc"]
    o = {}

    def ratio(num, den):
        dd = (w * den).sum()
        return (w * y * num).sum() / dd if dd > 0 else np.nan

    for k in CLASSES:
        m = pos & (cls == k)
        o[f"ppv|{k}"] = ratio(m, m)
        o[f"tp|{k}"] = (w * y * m).sum()
    o["ppv|all"] = ratio(pos, pos)
    o["tp|all"] = (w * y * pos).sum()
    for k in COMPARED:
        mp, mn = pos & (cls == k), ~pos & (cls == k)
        TP, FP = (w * y * mp).sum(), (w * (1 - y) * mp).sum()
        FN, TN = (w * y * mn).sum(), (w * (1 - y) * mn).sum()
        o[f"fp|{k}"], o[f"fn|{k}"], o[f"tn|{k}"] = FP, FN, TN
        o[f"sens|{k}"] = TP / (TP + FN) if TP + FN > 0 else np.nan
        o[f"spec|{k}"] = TN / (TN + FP) if TN + FP > 0 else np.nan
        o[f"npv|{k}"] = TN / (TN + FN) if TN + FN > 0 else np.nan
        o[f"prev|{k}"] = (TP + FN) / (TP + FP + FN + TN)
        o[f"harm|{k}"] = TP + FN
        m = abc & (hcls == k)
        o[f"hprev|{k}"] = ratio(m, m)
        o[f"hN|{k}"] = (w * m).sum()
        o[f"hharm|{k}"] = (w * y * m).sum()
    for k in ("A_ROBOTIC", "C_INTEGRATED"):
        for tag in ("prev", "hprev"):
            a_, b_ = o[f"{tag}|{k}"], o[f"{tag}|B_NAVIGATION"]
            o[f"rr_{tag}|{k}"] = a_ / b_ if b_ > 0 else np.nan
            o[f"or_{tag}|{k}"] = (a_ / (1 - a_)) / (b_ / (1 - b_)) if 0 < b_ < 1 and a_ < 1 else np.nan
    return o


def bootstrap(a):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(a["cell"] == c) for c in range(len(a["cells"]))]
    reps = {r: [] for r in READINGS}
    for _ in range(NB):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        ab = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        for r in READINGS:
            reps[r].append(est(ab, r))
    return {r: pd.DataFrame(v) for r, v in reps.items()}


def load_cohort(d):
    import q16_build_r1_review_workbook as Q16
    ar = pd.read_csv(os.path.join(P.COHORT(), "rnps_ANALYSIS_READY_V1.csv"), dtype=str,
                     keep_default_na=False, na_filter=False, low_memory=False)
    ar["sh"] = pd.to_numeric(ar["serious_harm"]).astype(int)
    ar["year"] = pd.to_numeric(ar["year_received"], errors="coerce")
    ar["era"] = ar["year"].map(era)
    ar["source"] = ar["report_source_code"].map(source)
    ar["tier"] = pd.to_numeric(ar["pedicle_tier"]).astype(int)
    ar["sev"] = pd.to_numeric(ar["severity_rank"], errors="coerce").fillna(0)
    ar["hi"] = Q16.high_signal(ar).to_numpy()
    take = set(d.loc[d["stratum2"] == "POS_TAKEALL", "event_id"])
    c = ar["technology_class_primary"]
    pos_cell = np.where(ar["event_id"].isin(take), "POS_TAKEALL_" + c.str[0],
                        np.where(ar["tier"] == 1, "POS_" + c.str[0] + "_T1", "POS_" + c.str[0] + "_T2"))
    neg_cell = np.where(ar["hi"], "NEG_HI_", "NEG_LO_") + c.str[0]
    ar["cell"] = np.where(ar["sh"] == 1, pos_cell, neg_cell)
    ar["abc"] = c.isin(COMPARED)
    # the frame must reproduce the q16/q17 frames
    fr = d.groupby("cell")["frame"].first()
    got = ar[ar["abc"] | (ar["sh"] == 1)].groupby("cell").size()
    diff = {k: (int(got.get(k, 0)), int(v)) for k, v in fr.items() if int(got.get(k, 0)) != int(v)}
    allowed = {"NEG_HI_B", "NEG_LO_B"}           # the 5 development-inspected keys q16 excluded
    extra = set(got.index) - set(fr.index)
    if extra or set(diff) - allowed or sum(g - f for g, f in diff.values()) != 5:
        raise SystemExit(f"q19 REFUSED: cohort cells do not reproduce the sampling frames {diff} {extra}")
    miss = set(d["event_id"]) - set(ar["event_id"])
    if miss:
        raise SystemExit(f"q19 REFUSED: {len(miss)} reviewed events are not in the cohort")
    return ar, diff


# ------------------------------------------------------------------ analyses
def classifier_performance(d, a, reps):
    point = {r: est(a, r) for r in READINGS}
    ci = {r: {k: pct_ci(reps[r][k]) for k in reps[r].columns} for r in READINGS}
    rows = []
    for k in CLASSES + ["all"]:
        m = d["pos"] & ((d["cls"] == k) if k != "all" else True)
        cnt = d.loc[m, "SERIOUS_HARM"].value_counts()
        yes, no, unc = int(cnt.get("Yes", 0)), int(cnt.get("No", 0)), int(cnt.get("Unclear", 0))
        census = k in ("A_ROBOTIC", "C_INTEGRATED")
        frame = int(d.loc[m].groupby("cell")["frame"].first().sum())
        row = {"class": k, "classifier_positives_in_frame": frame, "reviewed": int(m.sum()),
               "yes": yes, "no": no, "unclear": unc,
               "design": "census" if census else "weighted sample"}
        for r in READINGS:
            row[f"ppv_{r}"] = rnd(point[r][f"ppv|{k}"])
            if census:
                n = yes + no if r == "decided" else yes + no + unc
                kk = yes + unc if r == "upper" else yes
                _, lo, hi = cp(kk, n)
                row[f"ppv_{r}_lci"], row[f"ppv_{r}_uci"] = rnd(lo), rnd(hi)
                row[f"ppv_{r}_ci_method"] = "Clopper-Pearson"
            else:
                lo, hi = ci[r][f"ppv|{k}"]
                row[f"ppv_{r}_lci"], row[f"ppv_{r}_uci"] = rnd(lo), rnd(hi)
                row[f"ppv_{r}_ci_method"] = f"stratified bootstrap, {NB} replicates"
            row[f"confirmed_harm_events_{r}"] = rnd(point[r][f"tp|{k}"], 1)
        rows.append(row)
    ppv = pd.DataFrame(rows)

    acc = []
    for k in COMPARED:
        for r in READINGS:
            p, c = point[r], ci[r]
            row = {"class": k, "reading": r,
                   "TP": rnd(p[f"tp|{k}"], 1), "FP": rnd(p[f"fp|{k}"], 1),
                   "FN": rnd(p[f"fn|{k}"], 1), "TN": rnd(p[f"tn|{k}"], 1)}
            for m_ in ("sens", "spec", "npv", "ppv", "prev"):
                row[m_] = rnd(p[f"{m_}|{k}"])
                row[f"{m_}_lci"], row[f"{m_}_uci"] = map(rnd, c[f"{m_}|{k}"])
            row["human_harm_events"] = rnd(p[f"harm|{k}"], 1)
            row["human_harm_events_lci"], row["human_harm_events_uci"] = map(lambda x: rnd(x, 1), c[f"harm|{k}"])
            row["human_class_prevalence"] = rnd(p[f"hprev|{k}"])
            row["human_class_prevalence_lci"], row["human_class_prevalence_uci"] = map(rnd, c[f"hprev|{k}"])
            row["human_class_events"] = rnd(p[f"hN|{k}"], 1)
            acc.append(row)
    acc = pd.DataFrame(acc)
    crude = {r: {f"{tag}|{k}": {"est": rnd(point[r][f"{tag}|{k}"]),
                                  "ci": [rnd(x) for x in ci[r][f"{tag}|{k}"]]}
                 for tag in ("rr_prev", "or_prev", "rr_hprev", "or_hprev")
                 for k in ("A_ROBOTIC", "C_INTEGRATED")} for r in READINGS}
    # by stratum: where the missed harm sits
    strat = d.groupby(["cell", "SERIOUS_HARM"]).size().unstack(fill_value=0)
    strat["frame"] = d.groupby("cell")["frame"].first()
    strat["weight"] = d.groupby("cell")["frame"].first() / d.groupby("cell").size()
    for c_ in ("Yes", "Unclear"):
        strat[f"est_{c_.lower()}_in_frame"] = (strat.get(c_, 0) * strat["weight"]).round(1)
    return ppv, acc, crude, strat.reset_index(), point


def sample_models(d, a):
    out = {}
    cols = {"era": d["era"].to_numpy(), "source": d["source"].to_numpy()}
    for r in READINGS:
        y, w = read_y(a, a["sh"], r)
        for expo, e in (("human_class", a["hcls"]), ("classifier_class", a["cls"])):
            dom = a["abc"] & np.isin(e, COMPARED) & (w > 0)
            ww = np.where(dom, w, 0.0)
            for covs, lab in ((["cls", "era", "source"], "adjusted"), (["cls"], "crude")):
                X, names, dropped = build_X(cols | {"cls": e}, covs, dom)
                rec = wlogit(X, y, ww, a["cell"], names)
                rec["dropped_terms"] = dropped
                rec.pop("vcov"); rec.pop("beta")
                out[f"{expo}|{lab}|{r}"] = rec
    return out


def observed_y(ar, d, r):
    lab = d.set_index("event_id")
    ans = ar["event_id"].map(lab["SERIOUS_HARM"])
    rev = ans.notna().to_numpy()
    ans = ans.fillna("").to_numpy()
    if r == "decided":
        y = (ans == "Yes").astype(float)
        miss = ~rev | (ans == "Unclear")
    else:
        y = ((ans == "Yes") | ((ans == "Unclear") & (r == "upper"))).astype(float)
        miss = ~rev
    hc = ar["event_id"].map(lab["hcls"]).fillna("").to_numpy()
    return y, miss, rev, hc


def fit_full(cls_arr, y, era_arr, src_arr, dom, check_sep=False):
    X, names, _ = build_X({"cls": cls_arr, "era": era_arr, "source": src_arr},
                          ["cls", "era", "source"], dom)
    rec = wlogit(X, y, dom.astype(float), np.zeros(len(y)), names, variance="model",
                 check_sep=check_sep)
    return rec, names


def mi_models(ar, d, r, rng):
    """Full cohort (classifier A, B, C), human label multiply imputed for unreviewed events
    from the cell-specific distribution of the reviewed ones (proper imputation: Jeffreys
    Beta or Dirichlet draw of the cell parameters, then Bernoulli or categorical draws)."""
    abc = ar[ar["abc"]].reset_index(drop=True)
    y0, miss, rev, hc0 = observed_y(abc, d, r)
    cells = abc["cell"].to_numpy()
    era_a, src_a, cls_a = abc["era"].to_numpy(), abc["source"].to_numpy(), \
        abc["technology_class_primary"].to_numpy()
    hc_levels = COMPARED + ["X"]
    hc0x = np.where(np.isin(hc0, COMPARED), hc0, np.where(rev, "X", ""))
    res = {}
    for variant in ("classifier_class", "human_class"):
        betas, varis, firth, names_, n_ev = [], [], 0, None, []
        for m in range(M_IMP):
            y, hc = y0.copy(), hc0x.copy()
            for c in np.unique(cells):
                inc = cells == c
                obs = inc & ~miss
                if variant == "classifier_class":
                    yes = y[obs].sum()
                    p = rng.beta(0.5 + yes, 0.5 + obs.sum() - yes)
                    mm = inc & miss
                    y[mm] = (rng.random(mm.sum()) < p).astype(float)
                else:
                    # unreviewed: joint draw of (human class, harm)
                    combo = np.array([f"{h}|{int(v)}" for h, v in zip(hc[obs], y[obs])])
                    cats = [f"{h}|{v}" for h in hc_levels for v in (0, 1)]
                    cnt = np.array([(combo == k).sum() for k in cats], float)
                    pr = rng.dirichlet(0.5 + cnt)
                    un = inc & ~rev
                    draw = rng.choice(len(cats), size=un.sum(), p=pr)
                    hc[un] = [cats[i].split("|")[0] for i in draw]
                    y[un] = [float(cats[i].split("|")[1]) for i in draw]
                    # reviewed with harm Unclear (decided reading only): harm given class
                    ru = inc & rev & miss
                    for i in np.flatnonzero(ru):
                        same = obs & (hc == hc[i])
                        base = same if same.sum() >= 5 else obs
                        yes = y[base].sum()
                        y[i] = float(rng.random() < rng.beta(0.5 + yes, 0.5 + base.sum() - yes))
            e = cls_a if variant == "classifier_class" else hc
            dom = np.isin(e, COMPARED)
            rec, names = fit_full(e, y, era_a, src_a, dom, check_sep=(m == 0))
            if names_ is None:
                names_ = names
            elif names != names_:
                continue
            betas.append(rec["beta"])
            varis.append(np.diag(np.asarray(rec["vcov"])))
            firth += rec["estimator"] != "maximum likelihood"
            n_ev.append((int(dom.sum()), float(y[dom].sum()),
                         {k: [int((e == k).sum()), float(y[e == k].sum())] for k in COMPARED}))
        res[variant] = {"imputations": len(betas), "imputations_using_firth": firth,
                        "n_in_model_mean": rnd(np.mean([x[0] for x in n_ev]), 1),
                        "events_in_model_mean": rnd(np.mean([x[1] for x in n_ev]), 1),
                        "by_class_mean_n_events": {k: [rnd(np.mean([x[2][k][0] for x in n_ev]), 1),
                                                       rnd(np.mean([x[2][k][1] for x in n_ev]), 1)]
                                                   for k in COMPARED},
                        "estimates": rubin(betas, varis, names_)}
    res["n_unreviewed_imputed"] = int((~rev).sum())
    res["n_reviewed_used_as_observed"] = int(rev.sum())
    return res


def pba(ar, rep_df, r, rng):
    """Record-level probabilistic bias analysis: each classifier positive is true with the
    class PPV and each negative with 1 - NPV, both drawn jointly from one bootstrap
    replicate; conventional random error added from the model standard error."""
    abc = ar[ar["abc"]].reset_index(drop=True)
    cls = abc["technology_class_primary"].to_numpy()
    pos = abc["sh"].to_numpy() == 1
    era_a, src_a = abc["era"].to_numpy(), abc["source"].to_numpy()
    dom = np.ones(len(abc), bool)
    sysA, sysC, totA, totC = [], [], [], []
    for i in range(N_PBA):
        row = rep_df.iloc[rng.integers(len(rep_df))]
        p = np.where(pos, [row[f"ppv|{k}"] for k in cls], [1 - row[f"npv|{k}"] for k in cls])
        y = (rng.random(len(p)) < p).astype(float)
        rec, _ = fit_full(cls, y, era_a, src_a, dom)
        a_, c_ = term(rec, "cls[A_ROBOTIC"), term(rec, "cls[C_INTEGRATED")
        sysA.append(a_["beta"]); sysC.append(c_["beta"])
        totA.append(a_["beta"] + rng.normal() * a_["se"]); totC.append(c_["beta"] + rng.normal() * c_["se"])

    def summ(v):
        v = np.exp(np.asarray(v, float))
        return {"median": rnd(np.median(v)), "lci": rnd(np.quantile(v, 0.025)),
                "uci": rnd(np.quantile(v, 0.975))}
    return {"iterations": N_PBA,
            "A_vs_B": {"systematic_only": summ(sysA), "total_error": summ(totA)},
            "C_vs_B": {"systematic_only": summ(sysC), "total_error": summ(totC)}}


def exposure(d, a, ar):
    _, w = read_y(a, a["sh"], "confirmed")
    d = d.assign(w=w)
    t_unw = pd.crosstab(d["cls"], d["SYSTEM"], margins=True)
    t_w = pd.crosstab(d.loc[d["abc"], "cls"], d.loc[d["abc"], "SYSTEM"],
                      values=d.loc[d["abc"], "w"], aggfunc="sum").fillna(0).round(1)
    agree = {}
    for k in CLASSES:
        m = d["cls"] == k
        agree[k] = {"reviewed": int(m.sum()),
                    "same_class_unweighted": rnd((d.loc[m, "hcls"] == k).mean()),
                    "same_class_weighted": rnd((d.loc[m, "w"] * (d.loc[m, "hcls"] == k)).sum()
                                               / d.loc[m, "w"].sum())}
        for pos_ in (True, False):
            mm = m & (d["pos"] == pos_)
            if mm.sum():
                agree[k][f"same_class_{'positives' if pos_ else 'negatives'}"] = rnd(
                    (d.loc[mm, "hcls"] == k).mean())
    tok = d["platforms"].str.split(r"[|;,\s]+", regex=True)
    d["mazor_x"] = tok.map(lambda t: "MAZOR_X" in t and "MAZOR_X_STEALTH" not in t)
    d["mazor_x_se"] = tok.map(lambda t: "MAZOR_X_STEALTH" in t)
    d["cirq"] = d["platforms"].str.contains("CIRQ")
    d["yr"] = pd.to_numeric(d["year_received"])
    rows = []
    for lab, m in (("Mazor X (brand without Stealth), all years", d["mazor_x"]),
                   ("Mazor X, received 2018 to 2021", d["mazor_x"] & d["yr"].between(2018, 2021)),
                   ("Mazor X, received 2022 to 2026", d["mazor_x"] & (d["yr"] >= 2022)),
                   ("Mazor X Stealth Edition", d["mazor_x_se"]),
                   ("Brainlab Cirq", d["cirq"])):
        for k in CLASSES:
            mm = m & (d["cls"] == k)
            if not mm.sum():
                continue
            row = {"group": lab, "classifier_class": k, "reviewed": int(mm.sum())}
            for s_ in SYS2CLS:
                row[f"n_{s_}"] = int((d.loc[mm, "SYSTEM"] == s_).sum())
                row[f"wpct_{s_}"] = rnd(100 * (d.loc[mm, "w"] * (d.loc[mm, "SYSTEM"] == s_)).sum()
                                        / d.loc[mm, "w"].sum(), 1)
            rows.append(row)
    mz = pd.DataFrame(rows)
    recent = d["mazor_x"] & (d["yr"] >= 2022) & (d["cls"] == "A_ROBOTIC")
    node = {"mazor_x_class_A_2022_2026_reviewed": int(recent.sum()),
            "weighted_share_robot_plus_navigation": rnd((d.loc[recent, "w"] * (d.loc[recent, "SYSTEM"] == "Robot + navigation")).sum() / d.loc[recent, "w"].sum()),
            "weighted_share_robot": rnd((d.loc[recent, "w"] * (d.loc[recent, "SYSTEM"] == "Robot")).sum() / d.loc[recent, "w"].sum())}
    node["mostly_integrated"] = (None if node["weighted_share_robot_plus_navigation"] is None
                                 else bool(node["weighted_share_robot_plus_navigation"] > 0.5))
    # class D: what humans call the reviewed unclassifiable harms
    dd = d[d["cls"] == "D_UNCERTAIN"]
    dist = {s_: {"n": int((dd["SYSTEM"] == s_).sum()),
                 "weighted": rnd((dd["w"] * (dd["SYSTEM"] == s_)).sum(), 1)} for s_ in SYS2CLS}
    return t_unw, t_w, agree, mz, node, dist


def tier_table(d, a):
    _, w = read_y(a, a["sh"], "confirmed")
    d = d.assign(w=w)
    rows = []
    for k in CLASSES:
        for t in (1, 2):
            m = (d["cls"] == k) & (d["tier"] == t)
            if not m.sum():
                continue
            row = {"classifier_class": k, "classifier_tier": t, "reviewed": int(m.sum()),
                   "weighted_basis": "ABC frame" if k in COMPARED else "classifier positives only"}
            for s_ in ("Yes", "Probably", "No"):
                row[f"n_{s_}"] = int((d.loc[m, "SCREWS"] == s_).sum())
                row[f"wpct_{s_}"] = rnd(100 * (d.loc[m, "w"] * (d.loc[m, "SCREWS"] == s_)).sum() / d.loc[m, "w"].sum(), 1)
            ok = ["Yes"] if t == 1 else ["Yes", "Probably"]
            row["tier_precision_weighted"] = rnd((d.loc[m, "w"] * d.loc[m, "SCREWS"].isin(ok)).sum() / d.loc[m, "w"].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def components(d, a):
    rows = []
    for r in READINGS:
        y, w = read_y(a, a["sh"], r)
        for k in COMPARED:
            m = d["abc"].to_numpy() & (d["cls"] == k).to_numpy()
            N = w[m].sum()
            for h in HARMS:
                hum = ((d["MAIN_HARM"] == h) | (d["SECOND_HARM"] == h)).to_numpy() & (d["SERIOUS_HARM"] == "Yes").to_numpy()
                row = {"reading": r, "classifier_class": k, "component": h,
                       "human_events_weighted": rnd((w * hum)[m].sum(), 1),
                       "human_pct": rnd(100 * (w * hum)[m].sum() / N, 2)}
                if h in CLF_COMPONENT:
                    clf = (d[CLF_COMPONENT[h]].apply(pd.to_numeric).fillna(0) > 0).any(axis=1).to_numpy()
                    row["classifier_events_weighted"] = rnd((w * clf)[m].sum(), 1)
                    row["classifier_pct"] = rnd(100 * (w * clf)[m].sum() / N, 2)
                    both = clf & hum
                    row["human_given_classifier"] = rnd((w * both)[m].sum() / (w * clf)[m].sum()) if (w * clf)[m].sum() else None
                rows.append(row)
    comp = pd.DataFrame(rows)
    _, w = read_y(a, a["sh"], "confirmed")
    yes = (d["SERIOUS_HARM"] == "Yes") & d["abc"]
    src = pd.crosstab(d.loc[yes, "cls"], d.loc[yes, "HARM_IN"], values=w[yes.to_numpy()],
                      aggfunc="sum", normalize="index").round(6)
    src_n = pd.crosstab(d.loc[yes, "cls"], d.loc[yes, "HARM_IN"])
    return comp, src, src_n


def course(d, a):
    _, w = read_y(a, a["sh"], "confirmed")
    d = d.assign(w=w)
    abc = d[d["abc"]]
    tab = pd.crosstab(abc["cls"], abc["OUTCOME"], values=abc["w"], aggfunc="sum",
                      normalize="index").round(6)
    n = pd.crosstab(abc["cls"], abc["OUTCOME"])
    agree = {}
    for lab, hum, clf in (("switched method vs classifier conversion",
                           abc["OUTCOME"] == "Switched method", abc["proc_conversion_manual"]),
                          ("stopped vs classifier abort", abc["OUTCOME"] == "Stopped",
                           abc["proc_procedure_aborted"])):
        clf = pd.to_numeric(clf).fillna(0) > 0
        rows = {}
        for k in COMPARED:
            m = abc["cls"] == k
            ww = abc.loc[m, "w"]
            h_, c_ = hum[m], clf[m]
            rows[k] = {"human_weighted_pct": rnd(100 * (ww * h_).sum() / ww.sum(), 2),
                       "classifier_weighted_pct": rnd(100 * (ww * c_).sum() / ww.sum(), 2),
                       "classifier_ppv": rnd((ww * (h_ & c_)).sum() / (ww * c_).sum()) if (ww * c_).sum() else None,
                       "classifier_sensitivity": rnd((ww * (h_ & c_)).sum() / (ww * h_).sum()) if (ww * h_).sum() else None}
        agree[lab] = rows
    return tab, n, agree


def mal_consequence(d, a):
    _, w = read_y(a, a["sh"], "confirmed")
    d = d.assign(w=w)
    cons = np.select([d["SERIOUS_HARM"] == "Yes", d["MISPLACED"] == "Yes",
                      d["OUTCOME"] == "Stopped", d["OUTCOME"] == "Switched method",
                      d["OUTCOME"] == "Paused then continued", d["SERIOUS_HARM"] == "Unclear"],
                     ["5 serious harm", "4 screw misplaced", "3 surgery stopped",
                      "2 switched method", "1 paused", "6 harm unclear"], "0 none stated")
    d["consequence"] = cons
    rows = []
    for k in COMPARED:
        m = d["abc"] & (d["cls"] == k)
        t = pd.crosstab(d.loc[m, "DEVICE_PROBLEM"], d.loc[m, "consequence"],
                        values=d.loc[m, "w"], aggfunc="sum").fillna(0)
        n = pd.crosstab(d.loc[m, "DEVICE_PROBLEM"], d.loc[m, "consequence"])
        for dp in t.index:
            for c in t.columns:
                rows.append({"classifier_class": k, "device_problem": dp, "consequence": c,
                             "n": int(n.loc[dp, c]) if c in n.columns and dp in n.index else 0,
                             "weighted": rnd(t.loc[dp, c], 1),
                             "weighted_pct_of_class": rnd(100 * t.loc[dp, c] / d.loc[m, "w"].sum(), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ linkage
def pair_frame():
    q = pd.read_csv(os.path.join(RV, "R1_PAIR_FRAME_COUNTS.csv"))
    if os.path.exists(PAIR_CACHE):
        pr = pd.read_csv(PAIR_CACHE, dtype={"key_x": str, "key_y": str, "event_x": str, "event_y": str})
    else:
        import q16_build_r1_review_workbook as Q16
        print("q19: rebuilding the candidate pair frame with the q16 code ...")
        _, rep, _ = Q16.load()
        pr = Q16.candidate_pairs(rep)
        ev = rep.drop_duplicates("mdr_report_key").set_index("mdr_report_key")["event_id"]
        pr["event_x"], pr["event_y"] = pr["key_x"].map(ev), pr["key_y"].map(ev)
        pr = pr[pr["stratum"] != "OTHER"].copy()
        pr["ac"] = pr["class_x"].isin(["A_ROBOTIC", "C_INTEGRATED"]) | pr["class_y"].isin(["A_ROBOTIC", "C_INTEGRATED"])
        pr["substratum"] = pr["stratum"] + np.where(pr["ac"], "_AC", "_OTHER")
        os.makedirs(TAB, exist_ok=True)
        pr.to_csv(PAIR_CACHE, index=False)
    got = pr.groupby(["stratum", "class_x"]).size()
    want = q.set_index(["stratum", "class_x"])["n"]
    if not got.reindex(want.index).fillna(-1).astype(int).equals(want.astype(int)):
        raise SystemExit("q19 REFUSED: the rebuilt pair frame does not reproduce q16")
    return pr


def linkage(pr, ar, rng):
    kp = pd.read_csv(os.path.join(RV, "_SEALED_R1_SIMPLE_KEY_PAIRS.csv"), dtype=str, keep_default_na=False)
    lp = pd.read_csv(os.path.join(RV, "R1_RATER2_LABELS_PAIRS.csv"), dtype=str, keep_default_na=False)
    s = kp.merge(lp, on="review_id", validate="1:1")
    s["w"] = s["weight_final"].astype(float)
    s["frame_n"] = s["frame_n"].astype(float)
    s["jac"] = s["jaccard"].astype(float)
    pr = pr.copy()
    pr["pid"] = pr["key_x"] + "~" + pr["key_y"]
    s["pid"] = s["key_x"] + "~" + s["key_y"]
    if not s["pid"].isin(pr["pid"]).all():
        raise SystemExit("q19 REFUSED: sampled pairs missing from the rebuilt frame")
    fr = pr.groupby("substratum").size()
    chk = s.groupby("substratum")["frame_n"].first()
    if not (fr.reindex(chk.index) == chk).all():
        raise SystemExit("q19 REFUSED: pair substratum frames differ from q17")

    rows = []
    for sub, g in s.groupby("substratum"):
        c = g["SAME_EVENT"].value_counts()
        row = {"substratum": sub, "frame": int(g["frame_n"].iloc[0]), "reviewed": len(g),
               "yes": int(c.get("Yes", 0)), "no": int(c.get("No", 0)), "unclear": int(c.get("Unclear", 0))}
        for r in READINGS:
            yy = (g["SAME_EVENT"] == "Yes") | ((g["SAME_EVENT"] == "Unclear") & (r == "upper"))
            n = len(g) - (row["unclear"] if r == "decided" else 0)
            k = row["yes"] + (row["unclear"] if r == "upper" else 0)
            p_, lo, hi = cp(k, n) if n else (None, None, None)
            row[f"same_event_{r}"], row[f"lci_{r}"], row[f"uci_{r}"] = rnd(p_), rnd(lo), rnd(hi)
            row[f"est_same_event_pairs_in_frame_{r}"] = rnd(p_ * row["frame"], 1) if p_ is not None else None
        rows.append(row)
    sub_tab = pd.DataFrame(rows)

    dec = s["SAME_EVENT"] != "Unclear"
    n_dec = dec.groupby(s["substratum"]).transform("sum")
    s["w_decided"] = np.where(dec, s["frame_n"] / n_dec.where(n_dec > 0, 1), 0.0)

    def wrate(m, r):
        g = s[m]
        ww = g["w_decided"] if r == "decided" else g["w"]
        yy = (g["SAME_EVENT"] == "Yes") | ((g["SAME_EVENT"] == "Unclear") & (r == "upper"))
        return (ww * yy).sum() / ww.sum(), (ww * yy).sum(), ww.sum()

    summary = {}
    for r in READINGS:
        lk = wrate(s["stratum"] == "LINKED", r)
        rule = wrate((s["jac"] >= 0.8) & s["stratum"].isin(["LINKED", "CAP", "XB"]), r)
        unl = {st: wrate(s["stratum"] == st, r) for st in UNLINKED}
        summary[r] = {"linked_precision": rnd(lk[0]),
                      "jaccard_080_rule_precision_if_applied_everywhere": rnd(rule[0]),
                      "missed_link_rate": {st: rnd(v[0]) for st, v in unl.items()},
                      "est_missed_same_event_pairs": {st: rnd(v[1], 1) for st, v in unl.items()},
                      "est_missed_same_event_pairs_total": rnd(sum(v[1] for v in unl.values()), 1),
                      "est_false_links_in_linked_pairs": rnd(lk[2] - lk[1], 1)}
        bycls = {}
        for k in CLASSES:
            m = s["stratum"].isin(UNLINKED) & ((s["class_x"] == k) | (s["class_y"] == k))
            if m.sum():
                bycls[k] = rnd(wrate(m, r)[1], 1)
        summary[r]["est_missed_pairs_touching_class"] = bycls

    # audit-informed linkage, multiply imputed, and the primary model under it
    unl = pr[pr["stratum"].isin(UNLINKED)].reset_index(drop=True)
    in_coh = unl["event_x"].astype(str).isin(ar["event_id"]) & unl["event_y"].astype(str).isin(ar["event_id"])
    outside = unl.loc[~in_coh, ["key_x", "key_y", "stratum"]].to_dict("records")
    if len(outside) > 5:
        raise SystemExit(f"q19 REFUSED: {len(outside)} unlinked pairs touch events outside the cohort")
    unl = unl[in_coh].reset_index(drop=True)      # a Tier 3 report cannot change a cohort event
    ans = unl["pid"].map(s.set_index("pid")["SAME_EVENT"]).fillna("")
    sub = unl["substratum"].to_numpy()
    ex, ey = unl["event_x"].astype(str).to_numpy(), unl["event_y"].astype(str).to_numpy()
    mi = {}
    for r in READINGS:
        obs = ans.isin(["Yes", "No"]).to_numpy() | ((ans == "Unclear").to_numpy() & (r != "decided"))
        yobs = ((ans == "Yes") | ((ans == "Unclear") & (r == "upper"))).to_numpy()
        betas, varis, n_ev, n_abc, names_ = [], [], [], [], None
        for m in range(M_IMP):
            link = yobs.copy() & obs
            for sb in np.unique(sub):
                inc = sub == sb
                o = inc & obs
                k = yobs[o].sum()
                p = rng.beta(0.5 + k, 0.5 + o.sum() - k)
                mm = inc & ~obs
                link[mm] = rng.random(mm.sum()) < p
            merged = collapse(ar, ex[link], ey[link])
            mabc = merged[merged["technology_class_primary"].isin(COMPARED)]
            dom = np.ones(len(mabc), bool)
            rec, names = fit_full(mabc["technology_class_primary"].to_numpy(), mabc["sh"].to_numpy(float),
                                  mabc["era"].to_numpy(), mabc["source"].to_numpy(), dom)
            names_ = names_ or names
            if names != names_:
                continue
            betas.append(rec["beta"]); varis.append(np.diag(np.asarray(rec["vcov"])))
            n_ev.append(len(merged)); n_abc.append(mabc["technology_class_primary"].value_counts().to_dict())
        mi[r] = {"imputations": len(betas), "events_total_mean": rnd(np.mean(n_ev), 1),
                 "events_total_range": [int(min(n_ev)), int(max(n_ev))],
                 "events_by_class_mean": {k: rnd(np.mean([x.get(k, 0) for x in n_abc]), 1) for k in COMPARED},
                 "estimates": rubin(betas, varis, names_)}
    # observed links only (no imputation)
    yes = (ans == "Yes").to_numpy()
    merged = collapse(ar, ex[yes], ey[yes])
    mabc = merged[merged["technology_class_primary"].isin(COMPARED)]
    rec, _ = fit_full(mabc["technology_class_primary"].to_numpy(), mabc["sh"].to_numpy(float),
                      mabc["era"].to_numpy(), mabc["source"].to_numpy(), np.ones(len(mabc), bool), True)
    rec.pop("vcov"); rec.pop("beta")
    observed = {"pairs_merged": int(yes.sum()), "events_total": len(merged),
                "unlinked_pairs_outside_cohort_not_merged": outside,
                "events_by_class": mabc["technology_class_primary"].value_counts().to_dict(), "model": rec}
    return sub_tab, summary, mi, observed, s


def collapse(ar, xs, ys):
    """Merge events joined by same-event pairs: union-find; the merged event carries the
    highest harm, the class by the prespecified priority C > A > B > E > D, and the era and
    source of its most severe, earliest member."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(xs, ys):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    cols = ["event_id", "technology_class_primary", "sh", "era", "source", "sev", "year"]
    e = ar[cols].copy()
    e["root"] = e["event_id"].map(lambda k: find(k) if k in parent else k)
    multi = e["root"].duplicated(keep=False)
    single, grp = e[~multi], e[multi]
    if len(grp):
        grp = grp.assign(_pri=grp["technology_class_primary"].map(PRIORITY.index))
        g = grp.sort_values(["root", "sh", "sev", "year"], ascending=[True, False, False, True])
        rep_ = g.drop_duplicates("root").set_index("root")
        agg = grp.groupby("root").agg(sh=("sh", "max"), _pri=("_pri", "min"))
        rep_["sh"] = agg["sh"]
        rep_["technology_class_primary"] = agg["_pri"].map(lambda i: PRIORITY[i])
        grp = rep_.reset_index()
    return pd.concat([single, grp[single.columns]], ignore_index=True)


# ------------------------------------------------------------------ agreement
def agreement(d):
    out, rows = {}, []
    adj = pd.read_csv(os.path.join(P.ANNOT(), "ADJUDICATION", "ADJUDICATION_LABELS.csv"),
                      dtype=str, keep_default_na=False)
    amap = dict(zip(adj["mdr_report_key"], adj["SH"]))
    a37 = [next((amap[k] for k in ks if k in amap), None) for ks in d["keys"]]
    d = d.assign(a37=a37)
    m = d["a37"].notna()
    t = pd.crosstab(d.loc[m, "SERIOUS_HARM"], d.loc[m, "a37"].map({"1": "Yes", "0": "No", "U": "Unclear"}))
    both = m & d["SERIOUS_HARM"].isin(["Yes", "No"]) & d["a37"].isin(["1", "0"])
    r2 = (d.loc[both, "SERIOUS_HARM"] == "Yes").astype(int).to_numpy()
    a3 = d.loc[both, "a37"].astype(int).to_numpy()
    out["A37"] = {"description": "Rater 2 against the A37 adjudication (first author), serious harm, "
                                 "events whose MAUDE report both read; two human readings",
                  "overlap_events": int(m.sum()), "both_decided": int(both.sum()),
                  "agreement_both_decided": rnd((r2 == a3).mean()) if both.sum() else None,
                  "kappa_both_decided": (S.cohen_kappa(r2, a3) if both.sum() > 1 and len(set(r2)) > 1 else None),
                  "table_rater2_rows_a37_columns": t.to_dict()}
    # A35 language-model consensus
    key = pd.read_csv(os.path.join(P.ANNOT(), "ANNOTATION_KEY.csv"), dtype=str, keep_default_na=False)
    a2k = dict(zip(key["annotation_id"], key["mdr_report_key"]))
    cons = {}
    for line in open(os.path.join(P.ANNOT(), "LLM", "GOLD_LABELS_LLM_CONSENSUS.txt"), encoding="utf-8"):
        if line.startswith("#") or "|" not in line:
            continue
        parts = [x.strip() for x in line.split("|")]
        f = dict(x.split("=", 1) for x in parts[1:] if "=" in x)
        if parts[0] in a2k:
            cons[a2k[parts[0]]] = f
    lab = [next((cons[k] for k in ks if k in cons), None) for ks in d["keys"]]
    d = d.assign(a35=lab)
    m = d["a35"].notna()
    yn = {"Yes": "1", "No": "0"}
    fields = {"SH": ("SERIOUS_HARM", yn), "MAL": ("DEVICE_PROBLEM", yn), "MALP": ("MISPLACED", yn),
              "CLS": ("SYSTEM", {s_: c[0] for s_, c in SYS2CLS.items()}),
              "TIER": ("SCREWS", {"Yes": "1", "Probably": "2", "No": "3"}),
              "CONV": ("OUTCOME", {"Switched method": "1", "Stopped": "1", "Continued": "0",
                                   "Paused then continued": "0"})}
    a35 = {"description": "Rater 2 against the A35 consensus of two language-model readers, "
                          "descriptive only; a field the two models disagreed on is absent",
           "overlap_events": int(m.sum()), "fields": {}}
    for f, (col, mp) in fields.items():
        h = d.loc[m, col].map(mp)
        l = d.loc[m, "a35"].map(lambda x: x.get(f))
        ok = h.notna() & l.notna() & l.isin(set(mp.values()))
        if ok.sum() < 2:
            continue
        hh, ll = h[ok].to_numpy(), l[ok].to_numpy()
        k_ = S.cohen_kappa(hh, ll) if len(set(hh) | set(ll)) > 1 else None
        a35["fields"][f] = {"n": int(ok.sum()), "agreement": rnd((hh == ll).mean()),
                            "kappa": (rnd(k_["kappa"]) if k_ else None),
                            "kappa_ci": ([rnd(k_["low"]), rnd(k_["high"])] if k_ else None)}
        rows.append({"reference": "A35 language-model consensus", "field": f, "n": int(ok.sum()),
                     "agreement": rnd((hh == ll).mean()), "kappa": rnd(k_["kappa"]) if k_ else None})
    out["A35"] = a35
    if out["A37"]["kappa_both_decided"]:
        k_ = out["A37"]["kappa_both_decided"]
        out["A37"]["kappa_both_decided"] = {"kappa": rnd(k_["kappa"]), "low": rnd(k_["low"]), "high": rnd(k_["high"])}
    rows.insert(0, {"reference": "A37 human adjudication", "field": "SH",
                    "n": out["A37"]["both_decided"], "agreement": out["A37"]["agreement_both_decided"],
                    "kappa": (out["A37"]["kappa_both_decided"] or {}).get("kappa")})
    man = json.load(open(os.path.join(RV, "R1_RATER2_INGEST_MANIFEST.json"), encoding="utf-8"))
    out["internal_consistency"] = man["completeness"]
    return out, pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    os.makedirs(TAB, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = load_sample()
    a = arrays(d)
    ar, frame_diff = load_cohort(d)
    R = {"amendment": "A39 revision 3", "label": "POST HOC, R1 reviewer-driven",
         "created": dt.datetime.now().isoformat(timespec="seconds"),
         "reference": "Rater 2, single clinical rater, answers as returned (no adjudication)",
         "readings": {"confirmed": "Unclear = 0 (primary)",
                      "decided": "Unclear set aside, weights scaled within cell",
                      "upper": "Unclear = 1"},
         "inputs": {p: sha256(os.path.join(RV, p)) for p in
                    ("_SEALED_R1_SIMPLE_KEY_EVENTS.csv", "_SEALED_R1_SIMPLE_KEY_PAIRS.csv",
                     "R1_RATER2_LABELS_EVENTS.csv", "R1_RATER2_LABELS_PAIRS.csv")},
         "design": {"events_reviewed": len(d), "cells": d.groupby("cell").agg(
             n=("cell", "size"), frame=("frame", "first")).astype(int).to_dict("index"),
             "frame_differences_from_cohort": frame_diff,
             "bootstrap_replicates": NB, "imputations": M_IMP, "pba_iterations": N_PBA, "seed": SEED,
             "variance": "stratified linearisation, with-replacement approximation, no FPC"}}

    print("q19: classifier performance and bootstrap ...")
    reps = bootstrap(a)
    ppv, acc, crude, strat, point = classifier_performance(d, a, reps)
    R["ppv"] = ppv.to_dict("records")
    R["accuracy"] = acc.to_dict("records")
    R["crude_contrasts"] = crude
    R["answers_by_cell"] = strat.to_dict("records")
    ppv.to_csv(os.path.join(TAB, "H01_PPV_BY_CLASS.csv"), index=False)
    acc.to_csv(os.path.join(TAB, "H02_SENS_SPEC_NPV_PREVALENCE.csv"), index=False)
    strat.to_csv(os.path.join(TAB, "H03_ANSWERS_BY_STRATUM.csv"), index=False)

    print("q19: design-weighted models ...")
    sm_ = sample_models(d, a)
    R["models_sample"] = sm_
    print("q19: multiple imputation and bias analysis ...")
    R["models_mi"] = {r: mi_models(ar, d, r, rng) for r in READINGS}
    R["models_pba"] = {r: pba(ar, reps[r], r, rng) for r in ("confirmed", "decided")}
    cohort_model = json.load(open(os.path.join(P.ANALYSIS(), "FINAL_ANALYSIS_RESULTS.json"),
                                  encoding="utf-8"))["results"]["model_primary_serious_harm"]
    rows = [{"model": "published: classifier outcome, classifier class, full cohort", "reading": "",
             **{k: e[k] for k in ("term",)}, "or": rnd(e["odds_ratio"]), "lci": rnd(e["or_lci"]),
             "uci": rnd(e["or_uci"]), "p": rnd(e["p"], 6), "estimator": cohort_model["estimator"],
             "n": cohort_model["n"], "events": cohort_model["n_events"]}
            for e in cohort_model["estimates"] if e["term"] != "intercept"]
    for key, rec in sm_.items():
        expo, lab, r = key.split("|")
        for e in rec["estimates"]:
            if e["term"] != "intercept":
                rows.append({"model": f"reviewed sample, design-weighted, {expo.replace('_', ' ')}, {lab}",
                             "reading": r, "term": e["term"], "or": e["or"], "lci": e["lci"],
                             "uci": e["uci"], "p": e["p"], "estimator": rec["estimator"],
                             "n": rec["n_rows"], "events": rec["n_events_unweighted"]})
    for r, res in R["models_mi"].items():
        for v in ("classifier_class", "human_class"):
            for e in res[v]["estimates"]:
                if e["term"] != "intercept":
                    rows.append({"model": f"full cohort, human label multiply imputed, {v.replace('_', ' ')}",
                                 "reading": r, "term": e["term"], "or": e["or"], "lci": e["lci"],
                                 "uci": e["uci"], "p": e["p"], "estimator": "Rubin's rules", "n": None, "events": None})
    for r, res in R["models_pba"].items():
        for c in ("A_vs_B", "C_vs_B"):
            t = res[c]["total_error"]
            rows.append({"model": "probabilistic bias analysis, classifier class (total error)", "reading": r,
                         "term": f"cls[{'A_ROBOTIC' if c[0] == 'A' else 'C_INTEGRATED'} vs B_NAVIGATION]",
                         "or": t["median"], "lci": t["lci"], "uci": t["uci"], "p": None,
                         "estimator": f"{N_PBA} iterations", "n": None, "events": None})
    models_tab = pd.DataFrame(rows)

    print("q19: exposure, tier, components, course ...")
    t_unw, t_w, agree, mz, node, dist = exposure(d, a, ar)
    R["exposure"] = {"crosstab_unweighted": t_unw.to_dict(), "crosstab_weighted_abc_frame": t_w.to_dict(),
                     "class_agreement": agree, "decision_node": node, "class_D_human_system": dist}
    t_unw.to_csv(os.path.join(TAB, "H05_CLASS_BY_HUMAN_SYSTEM.csv"))
    mz.to_csv(os.path.join(TAB, "H06_MAZORX_CIRQ.csv"), index=False)
    tier = tier_table(d, a)
    R["tier"] = tier.to_dict("records")
    tier.to_csv(os.path.join(TAB, "H07_PEDICLE_TIER.csv"), index=False)
    comp, src, src_n = components(d, a)
    R["components"] = comp.to_dict("records")
    R["harm_source_weighted_share"] = src.to_dict("index")
    R["harm_source_counts"] = src_n.to_dict("index")
    comp.to_csv(os.path.join(TAB, "H08_COMPONENTS.csv"), index=False)
    ctab, cn, cagree = course(d, a)
    R["surgery_outcome_weighted_share"] = ctab.to_dict("index")
    R["surgery_outcome_counts"] = cn.to_dict("index")
    R["surgery_outcome_vs_classifier"] = cagree
    ctab.to_csv(os.path.join(TAB, "H09_SURGERY_OUTCOME.csv"))
    mc = mal_consequence(d, a)
    R["malfunction_consequence"] = mc.to_dict("records")
    mc.to_csv(os.path.join(TAB, "H10_MALFUNCTION_CONSEQUENCE.csv"), index=False)

    print("q19: linkage ...")
    pr = pair_frame()
    sub_tab, lsum, lmi, lobs, _ = linkage(pr, ar, rng)
    R["linkage"] = {"by_substratum": sub_tab.to_dict("records"), "summary": lsum,
                    "audit_informed_mi": lmi, "observed_links_only": lobs}
    sub_tab.to_csv(os.path.join(TAB, "H11_LINKAGE.csv"), index=False)
    for r, res in lmi.items():
        for e in res["estimates"]:
            if e["term"] != "intercept":
                rows.append({"model": "audit-informed linkage, classifier outcome and class, imputed",
                             "reading": r, "term": e["term"], "or": e["or"], "lci": e["lci"], "uci": e["uci"],
                             "p": e["p"], "estimator": "Rubin's rules", "n": res["events_total_mean"], "events": None})
    models_tab = pd.DataFrame(rows)
    models_tab.to_csv(os.path.join(TAB, "H04_MODELS.csv"), index=False)

    print("q19: agreement ...")
    ag, ag_tab = agreement(d)
    R["agreement"] = ag
    ag_tab.to_csv(os.path.join(TAB, "H12_AGREEMENT.csv"), index=False)

    json.dump(R, open(OUT, "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"q19: wrote {OUT}")
    for key in ("human_class|adjusted|confirmed", "classifier_class|adjusted|confirmed"):
        rec = sm_[key]
        for nm in ("cls[A_ROBOTIC", "cls[C_INTEGRATED"):
            e = term(rec, nm)
            print(f"   {key:40s} {nm:18s} OR {e['or']} ({e['lci']}-{e['uci']}) [{rec['estimator']}]")


if __name__ == "__main__":
    main()
