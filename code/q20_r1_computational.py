"""q20 - R1 Phase 1A (computational) and Phase 2, the Phase 1A rerun on the human labels, and
the forest table of every sensitivity and robustness estimate. POST HOC (amendment A39).

    python -P q20_r1_computational.py      (after q19)

Classifier outcome and class unless a block says otherwise. Model conventions are p03's:
technology class (navigation reference), era (2023 to 2026 reference) and report source;
Firth penalization when events per parameter fall below 10, on separation, non-convergence or
a coefficient above 5. Secondary outcomes keep p03's class plus era. The weighted logistic and
helpers are q19's, so every R1 model uses one estimator. The script first checks that it
reproduces the published primary estimate.

Writes 11_ANALYSIS/R1_COMPUTATIONAL_RESULTS.json, 11_ANALYSIS/R1_TABLES/C01..C14 *.csv,
11_ANALYSIS/R1_TABLES/R1_FOREST_TABLE.csv and 13_FIGURES/R1/*.png
"""
from __future__ import annotations
import os, sys, re, json, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats, optimize, special
import paths as P
import statlib as S
import ontology as ONT
import p03_analysis as P3
import q19_r1_human_review as H
from p02_apply_nlp import up

OUT = os.path.join(P.ANALYSIS(), "R1_COMPUTATIONAL_RESULTS.json")
TAB = os.path.join(P.ANALYSIS(), "R1_TABLES")
FIG = os.path.join(P.FIGURES(), "R1")
COMPARED = H.COMPARED
def rnd(x, k=6):
    # 6 decimals by default (A39 number check): the deliverables print 2, and a value stored at 4 can sit on a
    # tie (2.0050 for 2.0050002) that then prints as 2.00 instead of 2.01.
    return H.rnd(x, k)
SHC = list(ONT.SERIOUS_HARM_COMPONENTS)
GROUPS = {"Neurologic (cord, nerve, motor)": ["spinal_cord_injury", "neuro_injury_any", "motor_deficit"],
          "Dural tear or CSF leak": ["dural_injury", "csf_leak"],
          "Vascular injury or haemorrhage": ["vascular_injury", "hemorrhage"],
          "Visceral injury": ["visceral_injury"], "Reoperation": ["reoperation"],
          "Permanent impairment": ["permanent_impairment"], "Death": ["death"]}
FIRMS = [("MEDTRONIC|MAZOR", "Medtronic and Mazor"), ("GLOBUS", "Globus"), ("NUVASIVE", "NuVasive"),
         ("BRAINLAB", "Brainlab"), ("DEPUY|SYNTHES", "DePuy Synthes"), ("STRYKER", "Stryker"),
         ("ZIMMER|BIOMET|MEDTECH", "Zimmer Biomet"), ("AUGMEDICS", "Augmedics")]
INTRA = re.compile(r"INTRA[- ]?OP|DURING (?:THE )?(?:SURGERY|PROCEDURE|CASE|OPERATION|SET ?UP|REGISTRATION)"
                   r"|IN THE (?:OR|OPERATING ROOM)\b|PRIOR TO (?:THE )?(?:SCREW|INCISION|PLACEMENT|INSERTION)"
                   r"|WHILE (?:PLACING|INSERTING|DRILLING|NAVIGATING|REGISTERING)")
POSTOP = re.compile(r"POST[- ]?OP|AFTER (?:THE )?(?:SURGERY|PROCEDURE|OPERATION|CASE)|FOLLOW[- ]?UP"
                    r"|\b(?:DAYS?|WEEKS?|MONTHS?) (?:LATER|AFTER)|DISCHARG|RE-?ADMI|RETURNED TO (?:THE )?(?:OR|HOSPITAL)")


# ------------------------------------------------------------------ data
def firm_group(s):
    m = s.str.split(";").str[0].str.strip().str.upper()
    return np.select([m.str.contains(p, na=False) for p, _ in FIRMS], [g for _, g in FIRMS], "Other")


def d8(v):
    s = str(v).strip()[:8]
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce") if re.fullmatch(r"\d{8}", s) else pd.NaT


def primary_platform(js):
    p = json.loads(js) if js else []
    if not p:
        return "NONE"
    return sorted(p, key=lambda h: H.PRIORITY.index(h["class"]))[0]["platform"]


def load():
    d = P3.load()
    d["cls"] = d["technology_class_primary"]
    d["era"] = d["year"].map(H.era)
    d["source"] = d["report_source_code"].map(H.source)
    d["sh"] = d["serious_harm"].astype(int)
    d["firm"] = firm_group(d["manufacturer"])
    d["platform"] = d["platform_evidence_json"].map(primary_platform)
    d["doe"] = d["date_of_event"].map(d8)
    d["dr"] = d["date_received"].map(d8)
    d["lag"] = (d["dr"] - d["doe"]).dt.days
    d["lag_cat"] = np.where(d["lag"].isna(), "unknown", np.where(d["lag"] > 365, "over365", "within365"))
    d["textlen"] = d["event_text"].str.len()
    d["mfr_textlen"] = d["manufacturer_narrative"].str.len()
    d["decyear"] = d["dr"].dt.year + (d["dr"].dt.dayofyear - 1) / 365.25
    d["tier"] = d["pedicle_tier"].astype(int)
    d["serious_type"] = d["event_type"].str.upper().isin(["INJURY", "DEATH"]).astype(int)
    return d


def desc_flags(d):
    """Patient flags from the event description alone (the classifier's own rule, run on
    the event text only). Reconstructs pat_ = description OR (manufacturer AND Injury or
    Death) exactly, or refuses."""
    names = list(ONT.PATIENT_CATEGORIES)
    out = {n: np.zeros(len(d), int) for n in names}
    for i, t in enumerate(d["event_text"].map(up)):
        for k in ONT.patient_flags(t):
            out[k][i] = 1
    bad = {}
    d = pd.concat([d, pd.DataFrame({f"pd_{n}": out[n] for n in names}, index=d.index)], axis=1).copy()
    for n in names:
        rec = (d[f"pd_{n}"] == 1) | ((d[f"patm_{n}"] == 1) & (d["serious_type"] == 1))
        miss = int((rec.astype(int) != d[f"pat_{n}"]).sum())
        if miss:
            bad[n] = miss
    if bad:
        raise SystemExit(f"q20 REFUSED: description-only flags do not reconstruct pat_ {bad}")
    d["sh_desc"] = d[[f"pd_{k}" for k in SHC]].max(axis=1)
    d["sh_mfr_raw"] = d[[f"patm_{k}" for k in SHC]].max(axis=1)
    d["sh_mfr_gated"] = (d["sh_mfr_raw"] * d["serious_type"]).astype(int)
    if not (np.maximum(d["sh_desc"], d["sh_mfr_gated"]) == d["sh"]).all():
        raise SystemExit("q20 REFUSED: serious harm is not description OR gated manufacturer narrative")
    return d


# ------------------------------------------------------------------ models
def design(df, covs=("cls", "era", "source"), extra=None):
    dom = np.ones(len(df), bool)
    X, names, dropped = H.build_X({c: df[c].to_numpy() for c in covs}, list(covs), dom)
    for nm, col in (extra or {}).items():
        col = np.asarray(col, float)
        if col.sum() == 0 or col.sum() == len(col):
            dropped.append(f"{nm} constant")
            continue
        X = np.column_stack([X, col])
        names.append(nm)
    return X, names, dropped


def fit(df, y, covs=("cls", "era", "source"), extra=None, keep=False, cluster=None):
    X, names, dropped = design(df, covs, extra)
    y = np.asarray(y, float)
    rec = H.wlogit(X, y, np.ones(len(y)), np.zeros(len(y)), names, variance="model")
    rec["dropped_terms"] = dropped
    rec["names"] = names
    if cluster is not None:
        b = np.asarray(rec["beta"])
        p = 1 / (1 + np.exp(-X @ b))
        Ainv = np.asarray(rec["vcov"])
        U = X * (y - p)[:, None]
        cl = pd.Series(np.asarray(cluster)).astype("category").cat.codes.to_numpy()
        Uc = np.zeros((cl.max() + 1, X.shape[1]))
        np.add.at(Uc, cl, U)
        G = len(Uc)
        V = G / (G - 1) * Ainv @ (Uc.T @ Uc) @ Ainv
        se = np.sqrt(np.diag(V))
        rec["cluster_robust"] = {"clusters": int(G), "estimates": [
            {"term": nm, "or": rnd(np.exp(bb)), "lci": rnd(np.exp(bb - 1.96 * s)),
             "uci": rnd(np.exp(bb + 1.96 * s))} for nm, bb, s in zip(names, b, se)]}
    if not keep:
        rec.pop("vcov"); rec.pop("beta")
    return rec


def contrast(rec, prefix="cls["):
    out = {"estimator": rec["estimator"], "n": rec["n_rows"], "events": rec["n_events_unweighted"],
           "firth_triggers": rec["firth_triggers"]}
    for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
        e = H.term(rec, prefix + k)
        out[lab] = None if e is None else {x: e[x] for x in ("or", "lci", "uci", "p")}
    return out


def lincomb(rec, terms, label):
    """OR and Wald interval for a sum of coefficients."""
    b, V, names = np.asarray(rec["beta"]), np.asarray(rec["vcov"]), rec["names"]
    c = np.zeros(len(b))
    for t in terms:
        if t not in names:
            return {"label": label, "or": None, "note": f"{t} not estimable"}
        c[names.index(t)] = 1
    est, se = c @ b, np.sqrt(c @ V @ c)
    return {"label": label, "or": rnd(np.exp(est)), "lci": rnd(np.exp(est - 1.96 * se)),
            "uci": rnd(np.exp(est + 1.96 * se)), "p": rnd(2 * (1 - stats.norm.cdf(abs(est / se))), 6)}


def wald(rec, terms):
    b, V, names = np.asarray(rec["beta"]), np.asarray(rec["vcov"]), rec["names"]
    idx = [names.index(t) for t in terms if t in names]
    if not idx:
        return None
    bb, VV = b[idx], V[np.ix_(idx, idx)]
    chi = float(bb @ np.linalg.pinv(VV) @ bb)
    return {"terms": [names[i] for i in idx], "chi2": rnd(chi, 3), "df": len(idx),
            "p": rnd(1 - stats.chi2.cdf(chi, len(idx)), 6)}


def rcs(x, knots):
    """Restricted cubic spline basis (Harrell), k knots, k - 2 nonlinear terms plus linear."""
    k = np.asarray(knots, float)
    t1, tk, tk1 = k[0], k[-1], k[-2]
    sc = (tk - t1) ** 2
    cols = [x]
    for j in range(len(k) - 2):
        tj = k[j]
        cols.append((np.clip(x - tj, 0, None) ** 3 - np.clip(x - tk1, 0, None) ** 3 * (tk - tj) / (tk - tk1)
                     + np.clip(x - tk, 0, None) ** 3 * (tk1 - tj) / (tk - tk1)) / sc)
    return cols


def conditional_logit(X, y, groups, names):
    """Exact conditional logistic regression, strata = groups. The log of each stratum's
    denominator (an elementary symmetric polynomial of exp(x b)) is computed in log space, so
    strata of thousands of events are exact rather than approximated."""
    g = pd.Series(groups).astype("category").cat.codes.to_numpy()
    keep = np.zeros(len(y), bool)
    for s in np.unique(g):
        m = g == s
        if 0 < y[m].sum() < m.sum():
            keep |= m
    X, y, g = X[keep], y[keep], g[keep]
    var = X.std(0) > 0
    for j in range(X.shape[1]):
        # a column constant inside every informative stratum is not identified
        if var[j] and all(X[g == s, j].std() == 0 for s in np.unique(g)):
            var[j] = False
    X, names_k = X[:, var], [n for n, v in zip(names, var) if v]
    strata = [(np.flatnonzero(g == s), int(y[g == s].sum())) for s in np.unique(g)]

    def nll(b):
        eta = X @ b
        ll = float(eta[y == 1].sum())
        for idx, k in strata:
            E = np.full(k + 1, -np.inf)
            E[0] = 0.0
            for t in eta[idx]:
                E[1:] = np.logaddexp(E[1:], E[:-1] + t)
            ll -= E[k]
        return -ll
    r = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS", options={"gtol": 1e-6})
    # BFGS stops on lost precision with these sums of thousands of terms; finish with Newton
    # steps on numerical derivatives and judge convergence by the gradient itself
    b, gn = newton_polish(nll, r.x)
    Hm = num_hess(nll, b)
    se = np.sqrt(np.diag(np.linalg.pinv(Hm)))
    return {"estimator": "exact conditional logistic, strata = firm group", "converged": bool(gn < 1e-4),
            "max_abs_gradient": float(gn), "n_informative": int(keep.sum()), "events": int(y.sum()),
            "strata_informative": len(strata), "not_identified": [n for n, v in zip(names, var) if not v],
            "estimates": [{"term": n, "or": rnd(np.exp(bb)), "lci": rnd(np.exp(bb - 1.96 * s)),
                           "uci": rnd(np.exp(bb + 1.96 * s)), "p": rnd(2 * (1 - stats.norm.cdf(abs(bb / s))), 6)}
                          for n, bb, s in zip(names_k, b, se)]}


def num_grad(f, x, h=1e-5):
    E = np.eye(len(x)) * h
    return np.array([(f(x + e) - f(x - e)) / (2 * h) for e in E])


def num_hess(f, x, h=1e-4):
    k = len(x)
    E = np.eye(k) * h
    Hm = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            Hm[i, j] = Hm[j, i] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j])
                                   + f(x - E[i] - E[j])) / (4 * h * h)
    return Hm


def newton_polish(f, x, steps=8, lower=None, upper=None):
    """Newton steps with step halving from an optimizer's end point; returns the point and the
    largest absolute gradient component there."""
    x = np.asarray(x, float).copy()
    clip = (lambda v: np.clip(v, lower, upper)) if lower is not None else (lambda v: v)
    for _ in range(steps):
        g = num_grad(f, x)
        if np.max(np.abs(g)) < 1e-6:
            break
        st = np.linalg.solve(num_hess(f, x), g)
        f0, t = f(x), 1.0
        while t > 1e-4 and not f(clip(x - t * st)) <= f0:
            t /= 2
        if t <= 1e-4:
            break
        x = clip(x - t * st)
    return x, float(np.max(np.abs(num_grad(f, x))))


def glmm_ri(X, y, cl, names, nq=25):
    """Logistic regression with one normal random intercept per cluster; maximum likelihood by
    adaptive Gauss-Hermite quadrature (nodes centred and scaled at each cluster's conditional
    mode). X includes the intercept. Returns sigma, a boundary likelihood-ratio test of sigma = 0
    (half chi-square with 1 df) and Wald intervals from the numerical Hessian."""
    g = pd.Series(cl).astype("category").cat.codes.to_numpy()
    G = int(g.max() + 1)
    idx = [np.flatnonzero(g == k) for k in range(G)]
    xg, wg = np.polynomial.hermite.hermgauss(nq)

    def clus_ll(eta, yy, s):
        u = 0.0
        for _ in range(50):
            p = special.expit(eta + u)
            st = (np.sum(yy - p) - u / s ** 2) / (-np.sum(p * (1 - p)) - 1 / s ** 2)
            u -= st
            if abs(st) < 1e-10:
                break
        p = special.expit(eta + u)
        sd = 1 / np.sqrt(np.sum(p * (1 - p)) + 1 / s ** 2)
        nodes = u + np.sqrt(2) * sd * xg
        lf = np.array([np.sum(yy * (eta + v) - np.logaddexp(0, eta + v)) for v in nodes])
        lf += stats.norm.logpdf(nodes, 0, s) + xg ** 2
        return np.log(np.sqrt(2) * sd) + special.logsumexp(lf, b=wg)

    def nll(th):
        eta = X @ th[:-1]
        return -sum(clus_ll(eta[i], y[i], np.exp(th[-1])) for i in idx)

    nll0 = lambda b: -np.sum(y * (X @ b) - np.logaddexp(0, X @ b))
    b0 = optimize.minimize(nll0, np.zeros(X.shape[1]), method="BFGS").x
    lo, hi = np.log(1e-4), np.log(10)
    best = None
    for ls in (np.log(0.1), np.log(0.5), np.log(1.0)):
        r = optimize.minimize(nll, np.r_[b0, ls], method="L-BFGS-B",
                              bounds=[(None, None)] * X.shape[1] + [(lo, hi)])
        if best is None or r.fun < best.fun:
            best = r
    th, gn = newton_polish(nll, best.x, steps=4, lower=np.r_[np.full(X.shape[1], -np.inf), lo],
                           upper=np.r_[np.full(X.shape[1], np.inf), hi])
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(num_hess(nll, th))), 0, None))
    lr = max(2 * (nll0(b0) - nll(th)), 0.0)
    return {"estimator": "mixed logistic, normal random intercept per cluster, ML by adaptive Gauss-Hermite quadrature "
                         f"({nq} nodes)", "clusters": G, "sigma": rnd(np.exp(th[-1])),
            "max_abs_gradient": rnd(gn, 6), "converged": bool(gn < 1e-3),
            "sigma_at_bound": bool(th[-1] <= lo + 1e-6 or th[-1] >= hi - 1e-6),
            "lr_test_sigma_zero": {"chi2": rnd(lr, 3), "p_half_chi2_1": rnd(0.5 * (1 - stats.chi2.cdf(lr, 1)), 8)},
            "estimates": [{"term": n, "or": rnd(np.exp(b)), "lci": rnd(np.exp(b - 1.96 * s)),
                           "uci": rnd(np.exp(b + 1.96 * s)), "p": rnd(2 * (1 - stats.norm.cdf(abs(b / s))), 6)}
                          for n, b, s in zip(names, th[:-1], se[:-1])]}


def from_estimates(rec, estimator=None):
    """A_vs_B / C_vs_B dict from a list of estimates with cls[...] terms."""
    c = {"estimator": estimator or rec.get("estimator", "")}
    for e in rec["estimates"]:
        for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
            if e["term"].startswith("cls[" + k):
                c[lab] = e
    return c


# ------------------------------------------------------------------ Phase 1A
def manufacturer(a):
    R = {}
    ov = pd.crosstab(a["firm"], a["cls"]).reindex(columns=COMPARED, fill_value=0)
    ovh = pd.crosstab(a["firm"], a["cls"], values=a["sh"], aggfunc="sum").reindex(columns=COMPARED).fillna(0).astype(int)
    tab = ov.add_suffix("_N").join(ovh.add_suffix("_harm"))
    tab["classes_with_10_or_more"] = (ov >= 10).sum(axis=1)
    tab = tab.sort_values("B_NAVIGATION_N", ascending=False)
    R["overlap"] = tab.reset_index().rename(columns={"firm": "firm_group"}).to_dict("records")
    R["share_of_A_in_largest_firm"] = rnd(ov["A_ROBOTIC"].max() / ov["A_ROBOTIC"].sum())
    R["share_of_C_in_largest_firm"] = rnd(ov["C_INTEGRATED"].max() / ov["C_INTEGRATED"].sum())
    tab.reset_index().to_csv(os.path.join(TAB, "C01_FIRM_CLASS_OVERLAP.csv"), index=False)

    X, names, _ = design(a)
    R["firm_fixed_effects_conditional"] = conditional_logit(X[:, 1:], a["sh"].to_numpy(float),
                                                            a["firm"].to_numpy(), names[1:])
    firms = [f for f in tab.index if f != "Medtronic and Mazor"]
    rec = fit(a, a["sh"], extra={f"firm[{f} vs Medtronic and Mazor]": (a["firm"] == f).astype(int) for f in firms})
    R["firm_fixed_effects_indicators"] = contrast(rec) | {"dropped": rec["dropped_terms"]}
    fp = (a["firm"] + ":" + a["platform"]).to_numpy()
    R["platform_cluster_robust"] = fit(a, a["sh"], cluster=fp)["cluster_robust"] | {
        "estimator": "maximum likelihood, cluster-robust sandwich by firm and primary platform",
        "classes_per_cluster": {k: int(a.loc[a["cls"] == k, ["firm", "platform"]].drop_duplicates().shape[0]) for k in COMPARED}}
    # Mixed logistic with a random intercept for each firm-and-platform cluster, by maximum
    # likelihood. A variational-Bayes fit was tried first and discarded: its intervals were
    # narrower than the fixed-effects model's, which a model adding a variance component cannot
    # honestly give (A39).
    y = a["sh"].to_numpy(float)
    R["glmm_platform_ri"] = glmm_ri(X, y, fp, names) | {"fixed_effects": "class, era, source"}
    # with a fixed effect per firm, a firm whose reports are all without harm carries no
    # information and its indicator has no finite estimate; it is left out, as the
    # conditional model leaves out uninformative strata
    hs = a.groupby("firm")["sh"].agg(["sum", "size"])
    inf_f = [f for f in hs.index if 0 < hs.loc[f, "sum"] < hs.loc[f, "size"]]
    m = a["firm"].isin(inf_f).to_numpy()
    fi = [f for f in firms if f in inf_f]
    F = np.column_stack([(a.loc[m, "firm"] == f).astype(float) for f in fi])
    R["glmm_firm_fe_platform_ri"] = glmm_ri(np.column_stack([X[m], F]), y[m], fp[m],
                                            names + [f"firm[{f} vs Medtronic and Mazor]" for f in fi]) | {
        "fixed_effects": "class, era, source, firm indicators", "n": int(m.sum()), "events": int(y[m].sum()),
        "firms_left_out_no_harm": [f for f in hs.index if f not in inf_f]}

    med = a[a["firm"] == "Medtronic and Mazor"].copy()
    R["within_medtronic"] = contrast(fit(med, med["sh"]))
    gen_early = med["platform"].isin(["MAZOR_RENAISSANCE", "SPINEASSIST"]).astype(int)
    rec = fit(med, med["sh"], extra={"A earlier generation (Renaissance, SpineAssist)": gen_early * (med["cls"] == "A_ROBOTIC")})
    R["within_medtronic_generation"] = contrast(rec) | {
        "generation_term": H.term(rec, "A earlier"),
        "note": "A vs B is then Mazor X against navigation; platform tokens do not resolve navigation generations"}
    R["within_medtronic_counts"] = pd.crosstab(med["platform"], med["cls"]).loc[lambda t: t.sum(axis=1) >= 5].to_dict()

    kn = np.quantile(a["decyear"], [0.05, 0.35, 0.65, 0.95])
    sp = rcs(a["decyear"].to_numpy(), kn)
    rec = fit(a, a["sh"], covs=("cls", "source"), extra={f"year_rcs{i}": c for i, c in enumerate(sp)})
    R["calendar_spline"] = contrast(rec) | {"knots": [rnd(k, 2) for k in kn]}
    rec = fit(a, a["sh"], extra={"lag over 365 days": (a["lag_cat"] == "over365").astype(int),
                                 "lag unknown": (a["lag_cat"] == "unknown").astype(int)})
    R["batch_indicator"] = contrast(rec) | {"batch_term": H.term(rec, "lag over"),
                                            "n_lag_over_365": int((a["lag_cat"] == "over365").sum()),
                                            "n_lag_unknown": int((a["lag_cat"] == "unknown").sum())}
    return R


def linkage(a_all, a):
    import q16_build_r1_review_workbook as Q16
    R = {}
    n = a["n_reports_in_event"].astype(int)
    R["reports_per_event"] = {k: {"events": int((a["cls"] == k).sum()),
                                  "one_report": int(((a["cls"] == k) & (n == 1)).sum()),
                                  "two": int(((a["cls"] == k) & (n == 2)).sum()),
                                  "three_or_more": int(((a["cls"] == k) & (n >= 3)).sum()),
                                  "mean": rnd(n[a["cls"] == k].mean(), 3), "max": int(n[a["cls"] == k].max())}
                              for k in COMPARED}
    pr = pd.read_csv(H.PAIR_CACHE, dtype={"key_x": str, "key_y": str, "event_x": str, "event_y": str})
    cap = pr[pr["stratum"] == "CAP"]
    # third L3 situation inside the capped blocks: one date missing, receipts within 30 days
    _, rep, _ = Q16.load()
    link = rep[rep["exclusion_code"].isin(["", "EX4"])].copy()
    link["_mfr"] = link["manufacturer"].map(lambda s: Q16.P1.mfr_entity(str(s).split(";")[0]))
    link["_pp"] = link["platform_evidence_json"].map(lambda js: "" if not js or not json.loads(js) else
                                                     sorted(json.loads(js), key=lambda h: Q16.P1.CLASS_PRIORITY.index(h["class"]))[0]["platform"])
    size = link.groupby(["_pp", "_mfr"]).size()
    capped = set(size[size > 1500].index)
    el = link[(link["eligible"] == "1") & pd.Series(list(zip(link["_pp"], link["_mfr"])), index=link.index).isin(capped)].copy()
    el["_tok"] = el["event_text"].map(Q16.P1.norm_tokens)
    el["_doe"] = el["date_of_event"].map(d8)
    el["_dr"] = el["date_received"].map(d8)
    und_pairs = []
    for blk, g in el.groupby(["_pp", "_mfr"]):
        dated = g[g["_doe"].notna() & g["_dr"].notna()].sort_values("_dr")
        undated = g[g["_doe"].isna() & g["_dr"].notna()]
        if not len(dated) or not len(undated):
            continue
        dr = dated["_dr"].to_numpy()
        for k, r in undated.iterrows():
            lo = np.searchsorted(dr, np.datetime64(r["_dr"] - pd.Timedelta(days=30)), "left")
            hi = np.searchsorted(dr, np.datetime64(r["_dr"] + pd.Timedelta(days=30)), "right")
            for j in range(lo, hi):
                o = dated.iloc[j]
                if Q16.P1.jaccard(r["_tok"], o["_tok"]) >= 0.80 and r["event_id"] != o["event_id"]:
                    und_pairs.append((r["event_id"], o["event_id"]))
    ex = list(cap["event_x"].astype(str)) + [p[0] for p in und_pairs]
    ey = list(cap["event_y"].astype(str)) + [p[1] for p in und_pairs]
    inc = [(x, y) for x, y in zip(ex, ey) if x in set(a_all["event_id"]) and y in set(a_all["event_id"])]
    merged = H.collapse(a_all.assign(sev=a_all["severity_rank"]), [p[0] for p in inc], [p[1] for p in inc])
    m_abc = merged[merged["technology_class_primary"].isin(COMPARED)].rename(columns={"technology_class_primary": "cls"})
    R["uncapped"] = {"capped_blocks": [f"{b[0]}@{b[1]}" for b in sorted(capped)],
                     "pairs_dated_within_2_days": int(len(cap)), "pairs_one_date_missing": len(und_pairs),
                     "pairs_used": len(inc), "events_all_classes_before": int(len(a_all)),
                     "events_all_classes_after": int(len(merged)),
                     "events_by_class_after": m_abc["cls"].value_counts().to_dict(),
                     "harm_by_class_after": m_abc.groupby("cls")["sh"].sum().astype(int).to_dict(),
                     "model": contrast(fit(m_abc, m_abc["sh"]))}
    xb = pr[pr["stratum"] == "XB"].copy()
    xb["mfr_x"] = xb["block_x"].str.split("@").str[1]
    xb["mfr_y"] = xb["block_y"].str.split("@").str[1]
    xb["pair"] = [" / ".join(sorted([a_, b_])) for a_, b_ in zip(xb["class_x"], xb["class_y"])]
    R["cross_device_pairs"] = {"total": int(len(xb)), "different_manufacturer_entity": int((xb["mfr_x"] != xb["mfr_y"]).sum()),
                               "by_class_pair": xb["pair"].value_counts().to_dict()}
    return R


def tier(a):
    R, rows = {}, []
    for k in COMPARED:
        for t in (1, 2):
            g = a[(a["cls"] == k) & (a["tier"] == t)]
            row = {"class": k, "tier": t, "events": len(g), "serious_harm_pct": rnd(100 * g["sh"].mean(), 2),
                   "injury_or_death_type_pct": rnd(100 * g["serious_type"].mean(), 2),
                   "manufacturer_source_pct": rnd(100 * (g["source"] == "manufacturer").mean(), 2),
                   "top_firm": g["firm"].value_counts().index[0] if len(g) else None,
                   "top_firm_pct": rnd(100 * g["firm"].value_counts(normalize=True).iloc[0], 1) if len(g) else None,
                   "median_year": rnd(g["year"].median(), 1),
                   "median_event_text_chars": rnd(g["textlen"].median(), 0),
                   "median_mfr_narrative_chars": rnd(g["mfr_textlen"].median(), 0)}
            for gname, cols in GROUPS.items():
                row[f"{gname} pct"] = rnd(100 * g[[f"pat_{c}" for c in cols]].max(axis=1).mean(), 2)
            rows.append(row)
    tt = pd.DataFrame(rows)
    tt.to_csv(os.path.join(TAB, "C02_TIER_CHARACTERISTICS.csv"), index=False)
    R["characteristics"] = rows
    ll = np.log1p(a["textlen"].to_numpy(float))
    extra = {"serious harm": a["sh"], "harm x A": a["sh"] * (a["cls"] == "A_ROBOTIC"),
             "harm x C": a["sh"] * (a["cls"] == "C_INTEGRATED"), "log narrative length": ll}
    rec = fit(a, (a["tier"] == 1).astype(int), extra=extra, keep=True)
    R["tier1_membership"] = {"estimator": rec["estimator"], "n": rec["n_rows"], "events": rec["n_events_unweighted"],
                             "estimates": [e for e in rec["estimates"] if e["term"] != "intercept"],
                             "harm_or_within_B": lincomb(rec, ["serious harm"], "harm, navigation"),
                             "harm_or_within_A": lincomb(rec, ["serious harm", "harm x A"], "harm, robotic"),
                             "harm_or_within_C": lincomb(rec, ["serious harm", "harm x C"], "harm, integrated"),
                             "interaction_wald": wald(rec, ["harm x A", "harm x C"])}
    t2 = (a["tier"] == 2).astype(int)
    rec = fit(a, a["sh"], extra={"tier 2": t2, "A x tier 2": t2 * (a["cls"] == "A_ROBOTIC"),
                                 "C x tier 2": t2 * (a["cls"] == "C_INTEGRATED")}, keep=True)
    A_, C_ = "cls[A_ROBOTIC vs B_NAVIGATION]", "cls[C_INTEGRATED vs B_NAVIGATION]"
    R["class_by_tier"] = {"estimator": rec["estimator"],
                          "A_vs_B_tier1": lincomb(rec, [A_], "A vs B, Tier 1"),
                          "A_vs_B_tier2": lincomb(rec, [A_, "A x tier 2"], "A vs B, Tier 2"),
                          "C_vs_B_tier1": lincomb(rec, [C_], "C vs B, Tier 1"),
                          "C_vs_B_tier2": lincomb(rec, [C_, "C x tier 2"], "C vs B, Tier 2"),
                          "interaction_wald": wald(rec, ["A x tier 2", "C x tier 2"])}
    for t in (1, 2):
        g = a[a["tier"] == t]
        R[f"tier{t}_only_model"] = contrast(fit(g, g["sh"]))
    return R


def components(a):
    rows = []
    for k in COMPARED:
        g = a[a["cls"] == k]
        for name, cols in [(c, [c]) for c in SHC] + [(f"[group] {n}", c) for n, c in GROUPS.items()]:
            x = int(g[[f"pat_{c}" for c in cols]].max(axis=1).sum())
            p, lo, hi = S.clopper_pearson(x, len(g))
            rows.append({"class": k, "component": name, "events": x, "N": len(g), "pct": rnd(100 * p, 2),
                         "lci": rnd(100 * lo, 2), "uci": rnd(100 * hi, 2)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(TAB, "C03_COMPONENTS_BY_CLASS.csv"), index=False)
    models = {}
    for name in ("Reoperation", "Neurologic (cord, nerve, motor)", "Dural tear or CSF leak",
                 "Vascular injury or haemorrhage"):
        y = a[[f"pat_{c}" for c in GROUPS[name]]].max(axis=1)
        models[name] = contrast(fit(a, y, covs=("cls", "era")))
    only = a["sh"].eq(1) & a["sh_desc"].eq(0)
    by_cls = {k: {"harm": int(a.loc[a["cls"] == k, "sh"].sum()),
                  "only_through_narrative_plus_injury": int(only[a["cls"] == k].sum()),
                  "pct": rnd(100 * only[a["cls"] == k].sum() / max(1, a.loc[a["cls"] == k, "sh"].sum()), 1)}
              for k in COMPARED}
    fm = a[a["sh"] == 1].assign(only=only[a["sh"] == 1].astype(int)).groupby(["firm", "cls"])["only"].agg(["sum", "size"])
    fm["pct"] = (100 * fm["sum"] / fm["size"]).round(1)
    fm = fm.reset_index().rename(columns={"sum": "only_rule", "size": "harm"})
    fm.to_csv(os.path.join(TAB, "C04_NARRATIVE_RULE_BY_FIRM.csv"), index=False)
    return {"table": rows, "models_class_plus_era": models, "narrative_plus_injury_only": by_cls,
            "narrative_plus_injury_only_by_firm": fm.to_dict("records")}


def narrative_source(a):
    R = {}
    for col, lab in (("sh", "both (published rule)"), ("sh_desc", "event description alone"),
                     ("sh_mfr_gated", "manufacturer narrative alone, Injury or Death type"),
                     ("sh_mfr_raw", "manufacturer narrative alone, any event type")):
        R[col] = contrast(fit(a, a[col])) | {"label": lab, "harm_by_class": a.groupby("cls")[col].sum().astype(int).to_dict()}
    R["mfr_narrative_present_pct"] = {k: rnd(100 * (a.loc[a["cls"] == k, "mfr_textlen"] > 0).mean(), 1) for k in COMPARED}
    return R


# ------------------------------------------------------------------ Phase 2
def temporal(a):
    R = {}
    ey = a["doe"].dt.year
    era_e = np.where(ey.isna(), "unknown", ey.map(lambda y: H.era(y) if pd.notna(y) else "unknown"))
    extra = {f"event era[{lv} vs 2023_2026]": (era_e == lv).astype(int) for lv in ("2018_2022", "2012_2017", "pre2012", "unknown")}
    R["event_year_era"] = contrast(fit(a, a["sh"], covs=("cls", "source"), extra=extra)) | {
        "n_event_date_missing": int(ey.isna().sum())}
    first = {}
    for tok in ("MAZOR_X", "EXCELSIUS", "MAZOR_X_STEALTH"):
        m = a["platforms"].str.split("|").map(lambda t: tok in t)
        first[tok] = int(a.loc[m, "year"].min())
    cut1, cut2 = min(first["MAZOR_X"], first["EXCELSIUS"]), first["MAZOR_X_STEALTH"]
    per = np.where(a["year"] < cut1, f"before {cut1}", np.where(a["year"] < cut2, f"{cut1} to {cut2 - 1}", f"{cut2} onward"))
    R["platform_periods"] = {"first_receipt_year": first, "periods": {}}
    for p_ in pd.unique(per):
        g = a[per == p_]
        c = contrast(fit(g, g["sh"], covs=("cls", "source")))
        n_by = g["cls"].value_counts()
        # a contrast resting on fewer than 10 reports of the class is not reported
        for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
            if c.get(lab) is not None and n_by.get(k, 0) < 10:
                c[lab + "_not_reported"] = f"{int(n_by.get(k, 0))} reports of the class in the period (fewer than 10)"
                c[lab] = None
        R["platform_periods"]["periods"][p_] = c | {
            "events_by_class": n_by.to_dict(), "harm_by_class": g.groupby("cls")["sh"].sum().astype(int).to_dict()}
    # right truncation
    cutoff = a["dr"].max()
    hist = a[a["lag"].notna() & (a["lag"] >= 0) & (a["doe"] <= cutoff - pd.Timedelta(days=3 * 365))]["lag"].to_numpy()
    since = (cutoff - a["doe"]).dt.days
    comp = since.map(lambda s: np.mean(hist <= s) if pd.notna(s) else np.nan)
    drop = comp < 0.90
    t90 = int(np.quantile(hist, 0.90))
    g = a[~drop.fillna(False)]
    R["right_truncation"] = {"cutoff_received": str(cutoff.date()), "lag_days_p50_p90_p99": [int(np.quantile(hist, q)) for q in (0.5, 0.9, 0.99)],
                             "median_lag_by_class": {k: rnd(a.loc[(a["cls"] == k) & (a["lag"] >= 0), "lag"].median(), 0) for k in COMPARED},
                             "rule": f"events whose event date lies within {t90} days of the last receipt date removed (estimated reporting completeness below 90%)",
                             "removed_by_class": a[drop.fillna(False)]["cls"].value_counts().to_dict(),
                             "model": contrast(fit(g, g["sh"]))}
    g = a[a["lag_cat"] != "over365"]
    R["batch_filings_removed"] = contrast(fit(g, g["sh"])) | {"removed": int((a["lag_cat"] == "over365").sum()),
                                                              "removed_by_class": a[a["lag_cat"] == "over365"]["cls"].value_counts().to_dict()}
    return R


def conversion(a):
    rows, models = [], {}
    for col, lab in (("proc_conversion_manual", "switched to another method"),
                     ("proc_procedure_aborted", "procedure abandoned"), ("conversion_or_abort", "published composite")):
        for k in COMPARED:
            g = a[a["cls"] == k]
            x = int(g[col].sum())
            p, lo, hi = S.clopper_pearson(x, len(g))
            rows.append({"outcome": lab, "class": k, "events": x, "N": len(g), "pct": rnd(100 * p, 2),
                         "lci": rnd(100 * lo, 2), "uci": rnd(100 * hi, 2)})
        if a[col].sum() >= 10:
            models[lab] = contrast(fit(a, a[col], covs=("cls", "era")))
    both = int(((a["proc_conversion_manual"] == 1) & (a["proc_procedure_aborted"] == 1)).sum())
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "C05_CONVERSION_ABANDONMENT.csv"), index=False)
    return {"table": rows, "models_class_plus_era": models, "events_with_both_flags": both}


def malfunction_matrix(a):
    cons = np.select([a["sh"] == 1, a["screw_malposition_any"] == 1, a["conversion_or_abort"] == 1, a["proc_delay"] == 1],
                     ["4 serious harm", "3 malposition", "2 conversion or abandonment", "1 delay"], "0 none")
    a = a.assign(consequence=cons)
    t = a["event_text"].map(up)
    intra, post = t.str.contains(INTRA), t.str.contains(POSTOP)
    a["timing"] = np.select([intra & post, intra, post], ["both stated", "intraoperative", "postoperative"], "not stated")
    rows, trows = [], []
    for k in COMPARED:
        for mc in list(ONT.MALFUNCTION_CATEGORIES) + ["(no malfunction category)"]:
            m = (a["cls"] == k) & ((a[f"mal_{mc}"] == 1) if mc in ONT.MALFUNCTION_CATEGORIES else (a["n_malfunction_categories"] == 0))
            if not m.sum():
                continue
            vc = a.loc[m, "consequence"].value_counts()
            row = {"class": k, "malfunction": mc, "events": int(m.sum())}
            for c in ("0 none", "1 delay", "2 conversion or abandonment", "3 malposition", "4 serious harm"):
                row[c] = int(vc.get(c, 0))
                row[c + " pct"] = rnd(100 * vc.get(c, 0) / m.sum(), 1)
            rows.append(row)
            tv = a.loc[m, "timing"].value_counts()
            trows.append({"class": k, "malfunction": mc, "events": int(m.sum()),
                          **{f"{c} pct": rnd(100 * tv.get(c, 0) / m.sum(), 1) for c in ("intraoperative", "postoperative", "both stated", "not stated")}})
    mm, tm = pd.DataFrame(rows), pd.DataFrame(trows)
    mm.to_csv(os.path.join(TAB, "C06_MALFUNCTION_CONSEQUENCE.csv"), index=False)
    tm.to_csv(os.path.join(TAB, "C07_DETECTION_TIMING_TEXT_RULE.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["0 none pct", "1 delay pct", "2 conversion or abandonment pct", "3 malposition pct", "4 serious harm pct"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 7.5), sharey=True)
        cats = [c for c in list(ONT.MALFUNCTION_CATEGORIES) + ["(no malfunction category)"]]
        for ax, k in zip(axes, COMPARED):
            g = mm[mm["class"] == k].set_index("malfunction").reindex(cats)
            v = g[cols].to_numpy(float)
            ax.imshow(np.nan_to_num(v, nan=0), cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(v.shape[0]):
                for j in range(v.shape[1]):
                    if np.isfinite(v[i, j]):
                        ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=7,
                                color="white" if v[i, j] > 60 else "black")
            ax.set_xticks(range(5), ["None", "Delay", "Conversion/\nabandonment", "Malposition", "Serious\nharm"], fontsize=8)
            n = g["events"].fillna(0).astype(int).to_numpy()
            ax.set_title({"A_ROBOTIC": "Robotic-assisted", "B_NAVIGATION": "Navigation-guided",
                          "C_INTEGRATED": "Integrated"}[k], fontsize=10)
            if k == COMPARED[0]:
                ax.set_yticks(range(len(cats)), [f"{c.replace('_', ' ')} (n={x})" for c, x in zip(cats, n)], fontsize=7)
            else:
                ax.set_yticks(range(len(cats)), [f"n={x}" for x in n], fontsize=7)
        fig.suptitle("Most severe consequence stated, by malfunction category (row %), classifier labels", fontsize=11)
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "R1_FIG_MALFUNCTION_CONSEQUENCE.png"), dpi=200)
        plt.close(fig)
    except Exception as e:
        return {"matrix": rows, "timing": trows, "figure_error": repr(e)}
    return {"matrix": rows, "timing": trows, "timing_rule": {"intraoperative": INTRA.pattern, "postoperative": POSTOP.pattern}}


# ------------------------------------------------------------------ class D bounding (plan 5.2 item 4)
def class_d_bounding(a_all, m_draws=50, seed=20261115):
    """Every unclassifiable (class D) event reassigned to A, to B and to C in turn; then reassigned at
    random by the class distribution the rater gave the reviewed class D serious-harm events (Can't
    tell set aside), m_draws draws pooled by Rubin's rules. Classifier outcome throughout."""
    d = a_all[a_all["cls"].isin(COMPARED + ["D_UNCERTAIN"])].reset_index(drop=True)
    isd = d["cls"].eq("D_UNCERTAIN").to_numpy()
    R = {"class_D_events": int(isd.sum()), "class_D_serious_harm": int(d.loc[isd, "sh"].sum())}
    for k, lab in (("A_ROBOTIC", "all to robotic-assisted"), ("B_NAVIGATION", "all to navigation-guided"),
                   ("C_INTEGRATED", "all to integrated")):
        g = d.assign(cls=np.where(isd, k, d["cls"]))
        R[lab] = contrast(fit(g, g["sh"]))
    hs = json.load(open(H.OUT, encoding="utf-8"))["exposure"]["class_D_human_system"]
    w = {"A_ROBOTIC": hs["Robot"]["weighted"], "B_NAVIGATION": hs["Navigation"]["weighted"],
         "C_INTEGRATED": hs["Robot + navigation"]["weighted"]}
    p = np.array([w[k] for k in COMPARED], float)
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    draws = {"A_vs_B": [], "C_vs_B": []}
    for _ in range(m_draws):
        g = d.assign(cls=np.where(isd, rng.choice(COMPARED, size=len(d), p=p), d["cls"]))
        rec = fit(g, g["sh"])
        for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
            e = H.term(rec, "cls[" + k)
            draws[lab].append((e["beta"], e["se"] ** 2))
    out = {"estimator": f"maximum likelihood, {m_draws} random reassignments pooled by Rubin's rules (seed {seed})",
           "n": int(len(d)), "events": int(d["sh"].sum()),
           "reassignment_shares": {k: rnd(v, 4) for k, v in zip(COMPARED, p)},
           "basis": {k: hs[k] for k in ("Robot", "Navigation", "Robot + navigation", "Can't tell")}}
    for lab, v in draws.items():
        b = np.array([x[0] for x in v]); u = np.array([x[1] for x in v])
        q, T = b.mean(), u.mean() + (1 + 1 / m_draws) * b.var(ddof=1)
        se = np.sqrt(T)
        out[lab] = {"or": rnd(np.exp(q)), "lci": rnd(np.exp(q - 1.96 * se)), "uci": rnd(np.exp(q + 1.96 * se)),
                    "p": rnd(2 * (1 - stats.norm.cdf(abs(q / se))), 6)}
    R["by the rater's class distribution"] = out
    return R


# ------------------------------------------------------------------ Phase 1A on the human labels
def human_rerun(a_all):
    d = H.load_sample()
    arr = H.arrays(d)
    ex = a_all.set_index("event_id")
    d["firm"] = d["event_id"].map(ex["firm"])
    d["lag_cat"] = d["event_id"].map(ex["lag_cat"])
    d["tier"] = d["event_id"].map(ex["tier"])
    cols = {"era": d["era"].to_numpy(), "source": d["source"].to_numpy()}
    R = {}
    for r in ("confirmed", "decided", "upper"):
        y, w = H.read_y(arr, arr["sh"], r)
        base = arr["abc"] & np.isin(arr["hcls"], COMPARED) & (w > 0)
        for lab, m in (("within Medtronic and Mazor", d["firm"].eq("Medtronic and Mazor").to_numpy()),
                       ("Tier 1 only", d["tier"].eq(1).to_numpy()), ("Tier 2 only", d["tier"].eq(2).to_numpy()),
                       ("lag of 365 days or less", d["lag_cat"].eq("within365").to_numpy())):
            dom = base & m
            X, names, dropped = H.build_X(cols | {"cls": arr["hcls"]}, ["cls", "era", "source"], dom)
            rec = H.wlogit(X, y, np.where(dom, w, 0.0), arr["cell"], names)
            R[f"{lab}|{r}"] = contrast(rec) | {"dropped": dropped}
    return R


# ------------------------------------------------------------------ forest table
def woolf(a, n1, b, n2):
    if min(a, n1 - a, b, n2 - b) == 0:
        a, n1, b, n2 = a + 0.5, n1 + 1, b + 0.5, n2 + 1
    lor = np.log(a / (n1 - a)) - np.log(b / (n2 - b))
    se = np.sqrt(1 / a + 1 / (n1 - a) + 1 / b + 1 / (n2 - b))
    return np.exp(lor), np.exp(lor - 1.96 * se), np.exp(lor + 1.96 * se)


def forest(R):
    rows = []

    # 6 decimals, as the result file stores them: at 3 decimals a value such as 1.8152 is kept as 1.815 and then
    # printed at 2 decimals as 1.81 (double rounding).
    def add(group, label, c, kind, src):
        for lab in ("A_vs_B", "C_vs_B"):
            e = (c or {}).get(lab)
            if e and e.get("or") is not None:
                rows.append({"group": group, "analysis": label, "contrast": lab.replace("_", " "), "or": rnd(e["or"], 6),
                             "lci": rnd(e["lci"], 6), "uci": rnd(e["uci"], 6), "kind": kind, "source": src,
                             "estimator": (c or {}).get("estimator", "")})
    fr = json.load(open(os.path.join(P.ANALYSIS(), "FINAL_ANALYSIS_RESULTS.json"), encoding="utf-8"))["results"]["model_primary_serious_harm"]
    pub = {"estimator": fr["estimator"]}
    for e in fr["estimates"]:
        if "A_ROBOTIC" in e["term"]:
            pub["A_vs_B"] = {"or": e["odds_ratio"], "lci": e["or_lci"], "uci": e["or_uci"]}
        if "C_INTEGRATED" in e["term"]:
            pub["C_vs_B"] = {"or": e["odds_ratio"], "lci": e["or_lci"], "uci": e["or_uci"]}
    add("Published", "Primary model, classifier outcome and class", pub, "adjusted", "FINAL_ANALYSIS_RESULTS.json")
    sa = pd.read_csv(os.path.join(P.ANALYSIS(), "SENSITIVITY_ANALYSES.csv"))
    for _, r in sa.iterrows():
        if r["analysis"] == "S0_primary" or pd.isna(r.get("A_ROBOTIC_N")) and pd.isna(r.get("C_INTEGRATED_N")):
            continue
        if pd.isna(r.get("B_NAVIGATION_N")) or r["B_NAVIGATION_N"] == 0:
            continue
        c = {"estimator": "crude, Woolf interval from published counts"}
        for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
            if pd.notna(r.get(f"{k}_N")) and r[f"{k}_N"] > 0:
                o, lo, hi = woolf(r[f"{k}_n_harm"], r[f"{k}_N"], r["B_NAVIGATION_n_harm"], r["B_NAVIGATION_N"])
                c[lab] = {"or": o, "lci": lo, "uci": hi}
        add("Prespecified sensitivity (crude)", f"{r['analysis']}: {str(r['note'])[:70]}", c, "crude", "SENSITIVITY_ANALYSES.csv")
    rb = json.load(open(os.path.join(P.AUDIT(), "FALSE_HIGH_ROBUSTNESS.json"), encoding="utf-8"))
    for s in rb["scenarios"]:
        if s["scenario"] == "a_as_published":
            continue
        add("A38 robustness (adjusted)", f"{s['scenario']}: {s['note'][:70]}", s["models"]["serious_harm"], "adjusted", "FALSE_HIGH_ROBUSTNESS.json")
    m = R["manufacturer"]
    fe = {"estimator": m["firm_fixed_effects_conditional"]["estimator"]}
    for e in m["firm_fixed_effects_conditional"]["estimates"]:
        for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
            if k in e["term"]:
                fe[lab] = e
    add("R1 Phase 1A, classifier", "Firm fixed effects (exact conditional)", fe, "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Firm indicators", m["firm_fixed_effects_indicators"], "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Cluster-robust intervals, firm and platform clusters",
        from_estimates(m["platform_cluster_robust"]), "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Mixed model, random intercept per firm and platform",
        from_estimates(m["glmm_platform_ri"]), "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Mixed model, firm indicators and random intercept per platform",
        from_estimates(m["glmm_firm_fe_platform_ri"]), "adjusted", "q20")
    for key, lab in (("within_medtronic", "Within Medtronic and Mazor"), ("within_medtronic_generation", "Within Medtronic, earlier robot generation separated"),
                     ("calendar_spline", "Calendar year spline in place of era"), ("batch_indicator", "Batch-filing indicator added")):
        add("R1 Phase 1A, classifier", lab, m[key], "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Linkage without the 1,500-report cap", R["linkage"]["uncapped"]["model"], "adjusted", "q20")
    for lab in ("all to robotic-assisted", "all to navigation-guided", "all to integrated"):
        add("R1 Phase 1A, classifier", f"Unclassifiable events reassigned, {lab}", R["class_d"][lab], "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Tier 1 only", R["tier"]["tier1_only_model"], "adjusted", "q20")
    add("R1 Phase 1A, classifier", "Tier 2 only", R["tier"]["tier2_only_model"], "adjusted", "q20")
    for col in ("sh_desc", "sh_mfr_gated"):
        add("R1 Phase 1A, classifier", f"Harm from {R['narrative_source'][col]['label']}", R["narrative_source"][col], "adjusted", "q20")
    t = R["temporal"]
    add("R1 Phase 2, classifier", "Era from event date", t["event_year_era"], "adjusted", "q20")
    add("R1 Phase 2, classifier", "Recent events removed (right truncation)", t["right_truncation"]["model"], "adjusted", "q20")
    add("R1 Phase 2, classifier", "Lag over 365 days removed", t["batch_filings_removed"], "adjusted", "q20")
    for p_, c in t["platform_periods"]["periods"].items():
        add("R1 Phase 2, classifier", f"Receipt period {p_}", c, "adjusted", "q20")
    hr = json.load(open(H.OUT, encoding="utf-8"))

    def frm(rec):
        c = {"estimator": rec.get("estimator", "")}
        for e in rec["estimates"]:
            for k, lab in (("A_ROBOTIC", "A_vs_B"), ("C_INTEGRATED", "C_vs_B")):
                if e["term"].startswith("cls[" + k):
                    c[lab] = e
        return c
    for r in ("confirmed", "decided", "upper"):
        add("R1 Phase 1B, human reference", f"Human outcome and human class, design-weighted ({r})", frm(hr["models_sample"][f"human_class|adjusted|{r}"]), "adjusted", "q19")
    for r in ("confirmed", "decided", "upper"):
        add("R1 Phase 1B, human reference", f"Human outcome, classifier class, design-weighted ({r})", frm(hr["models_sample"][f"classifier_class|adjusted|{r}"]), "adjusted", "q19")
    for r in ("confirmed", "decided"):
        for v in ("human_class", "classifier_class"):
            add("R1 Phase 1B, human reference", f"Full cohort, human outcome imputed, {v.replace('_', ' ')} ({r})",
                frm({"estimator": "multiple imputation, Rubin", **hr["models_mi"][r][v]}), "adjusted", "q19")
        pb = hr["models_pba"][r]
        add("R1 Phase 1B, human reference", f"Probabilistic bias analysis ({r})",
            {"estimator": "probabilistic bias analysis, total error", "A_vs_B": {"or": pb["A_vs_B"]["total_error"]["median"], "lci": pb["A_vs_B"]["total_error"]["lci"], "uci": pb["A_vs_B"]["total_error"]["uci"]},
             "C_vs_B": {"or": pb["C_vs_B"]["total_error"]["median"], "lci": pb["C_vs_B"]["total_error"]["lci"], "uci": pb["C_vs_B"]["total_error"]["uci"]}}, "adjusted", "q19")
    add("R1 Phase 1B, human reference", "Audit-informed linkage, imputed (confirmed)",
        frm({"estimator": "multiple imputation, Rubin", **hr["linkage"]["audit_informed_mi"]["confirmed"]}), "adjusted", "q19")
    add("R1 Phase 1B, human reference", "Unclassifiable events reassigned by the rater's class distribution",
        R["class_d"]["by the rater's class distribution"], "adjusted", "q20")
    for k, c in R["human_rerun"].items():
        lab, r = k.split("|")
        if r == "confirmed":
            add("R1 Phase 1B, human reference", f"Human outcome and class, {lab} (confirmed)", c, "adjusted", "q20")
    ft = pd.DataFrame(rows)
    ft.to_csv(os.path.join(TAB, "R1_FOREST_TABLE.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labs = list(dict.fromkeys(ft["analysis"]))
        fig, axes = plt.subplots(1, 2, figsize=(14, 0.24 * len(labs) + 1.6), sharey=True)
        grp_col = {g: c for g, c in zip(dict.fromkeys(ft["group"]), ["#000000", "#7f7f7f", "#9467bd", "#1f77b4", "#2ca02c", "#d62728"])}
        for ax, con in zip(axes, ("A vs B", "C vs B")):
            g = ft[ft["contrast"] == con].set_index("analysis").reindex(labs)
            yy = np.arange(len(labs))[::-1]
            for yv, (_, r) in zip(yy, g.iterrows()):
                if pd.isna(r["or"]):
                    continue
                c = grp_col[r["group"]]
                ax.plot([r["lci"], r["uci"]], [yv, yv], color=c, lw=1)
                ax.plot(r["or"], yv, "s" if r["kind"] == "adjusted" else "o", color=c, ms=4,
                        mfc=c if r["kind"] == "adjusted" else "white")
            ax.axvline(1, color="k", lw=0.8)
            pubv = ft[(ft["group"] == "Published") & (ft["contrast"] == con)]["or"].iloc[0]
            ax.axvline(pubv, color="k", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
            ax.set_xlim(0.2, 25)
            ax.set_title({"A vs B": "Robotic-assisted vs navigation-guided", "C vs B": "Integrated vs navigation-guided"}[con], fontsize=10)
            ax.set_xlabel("Odds ratio for serious harm (log scale)", fontsize=9)
        axes[0].set_yticks(np.arange(len(labs))[::-1], [l[:95] for l in labs], fontsize=6.5)
        for t_, l in zip(axes[0].get_yticklabels(), labs):
            t_.set_color(grp_col[ft[ft["analysis"] == l]["group"].iloc[0]])
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "R1_FIG_FOREST.png"), dpi=200)
        plt.close(fig)
    except Exception as e:
        return ft, repr(e)
    return ft, None


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    a_all = load()
    a_all = desc_flags(a_all)
    a = a_all[a_all["cls"].isin(COMPARED)].reset_index(drop=True)
    chk = contrast(fit(a, a["sh"]))
    pub = (1.9368162683534595, 2.1927905474227862)
    if abs(chk["A_vs_B"]["or"] - pub[0]) > 1e-3 or abs(chk["C_vs_B"]["or"] - pub[1]) > 1e-3:
        raise SystemExit(f"q20 REFUSED: the R1 estimator does not reproduce the published primary model {chk}")
    R = {"amendment": "A39", "label": "POST HOC, R1 reviewer-driven", "created": dt.datetime.now().isoformat(timespec="seconds"),
         "self_test_primary_reproduced": chk, "n_events_compared": len(a)}
    print("q20: manufacturer ..."); R["manufacturer"] = manufacturer(a)
    print("q20: linkage ..."); R["linkage"] = linkage(a_all, a)
    print("q20: class D bounding ..."); R["class_d"] = class_d_bounding(a_all)
    print("q20: tier ..."); R["tier"] = tier(a)
    print("q20: components and narrative source ..."); R["components"] = components(a); R["narrative_source"] = narrative_source(a)
    print("q20: Phase 2 ..."); R["temporal"] = temporal(a); R["conversion"] = conversion(a); R["malfunction"] = malfunction_matrix(a)
    print("q20: Phase 1A rerun on human labels ..."); R["human_rerun"] = human_rerun(a_all)
    print("q20: forest ...")
    ft, err = forest(R)
    R["forest_rows"] = len(ft)
    R["forest_figure_error"] = err
    json.dump(R, open(OUT, "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"q20: wrote {OUT}; forest rows {len(ft)}")


if __name__ == "__main__":
    main()
