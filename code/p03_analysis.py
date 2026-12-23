"""p03 - every prespecified analysis, executed by rule.

Nothing here chooses a method after seeing an estimate. Distribution tests,
model-family choices and penalization all follow rules written in
00_PROTOCOL/STATISTICAL_ANALYSIS_PLAN.md before this script was run.

Writes FINAL_ANALYSIS_RESULTS.json, which is the single source every manuscript
number is traced back to.
"""
from __future__ import annotations
import os, sys, json, math, itertools, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import paths as P
import statlib as S
import ontology as ONT

PREFIX = "rnps"
COH, AN = P.COHORT(), P.ANALYSIS()
FDR_Q = 0.05
MIN_CELL_N = 5          # class must have >= 5 events to enter an inferential grid
MIN_MODEL_EVENTS = 50   # SAP 7.0: a key secondary outcome is modeled at >= 50 events
EPP_FLOOR = 10          # events per parameter floor for multivariable models
WINDOW_END_YEAR, WINDOW_END_MONTH = 2026, 8   # SAP 2.0: the window closes 31 August 2026
# Fields whose missingness is reported by technology class (SAP 9.0): the ones a
# reader of a report relies on, and every field the analysis uses.
MISSINGNESS_FIELDS = ["event_type", "date_of_event", "date_report", "report_source_code",
                      "event_text", "manufacturer_narrative", "brand_name", "generic_name",
                      "model_number", "product_code", "manufacturer", "patient_problems",
                      "outcome"]

CLASS_LABEL = {
    "A_ROBOTIC": "Robotic-assisted",
    "B_NAVIGATION": "Navigation-guided",
    "C_INTEGRATED": "Integrated robotic-navigation",
    "E_IMAGING": "Imaging-integrated",
    "D_UNCERTAIN": "Unclassifiable",
}
PRIMARY_CLASSES = ["A_ROBOTIC", "B_NAVIGATION", "C_INTEGRATED"]

R = {"generated": pd.Timestamp.utcnow().isoformat(), "results": {}}


def put(key, value):
    R["results"][key] = value
    return value


def load():
    p = os.path.join(COH, f"{PREFIX}_ANALYSIS_READY_V1.csv")
    if not os.path.exists(p):
        raise SystemExit("p03 FAILED: analysis-ready dataset absent; run p01 and p02")
    d = pd.read_csv(p, dtype=str, keep_default_na=False, na_filter=False, low_memory=False)
    num = ([c for c in d.columns if c.startswith(("mal_", "proc_", "pat_", "patm_"))
            and not c.endswith("_span")] +
           ["serious_harm", "serious_harm_strict", "neurologic_injury",
            "screw_malposition_any", "conversion_or_abort", "death", "death_structured",
            "procedural_disruption", "revision_reoperation", "severity_rank",
            "n_malfunction_categories", "n_procedural_categories", "n_patient_categories",
            "pedicle_tier", "implant_failure_context"])
    for c in num:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(d["year_received"], errors="coerce")
    return d


def era(y):
    if not np.isfinite(y):
        return "unknown"
    if y < 2012:
        return "pre2012"
    if y < 2018:
        return "2012_2017"
    if y < 2023:
        return "2018_2022"
    return "2023_2026"


# ---------------------------------------------------------------- descriptive
def descriptives(d):
    out = {"n_events": int(len(d))}
    for col in ["technology_class_primary", "event_type", "report_source_code",
                "source_type", "severity_label", "malfunction_present",
                "injury_present", "device_related_stated", "pedicle_tier",
                "device_evidence_source", "pedicle_tier_source"]:
        if col in d.columns:
            out[col] = {str(k): int(v) for k, v in d[col].value_counts().items()}
    out["year"] = {str(int(k)): int(v) for k, v in
                   d["year"].dropna().astype(int).value_counts().sort_index().items()}
    out["top_platforms"] = {str(k): int(v) for k, v in d["platforms"].value_counts().head(30).items()}
    out["top_manufacturers"] = {str(k): int(v) for k, v in
                                d["manufacturer"].str.split(";").str[0].str.strip()
                                .value_counts().head(25).items()}
    for fam, pref in (("malfunction", "mal_"), ("procedural", "proc_"), ("patient", "pat_")):
        cats = {ONT.MALFUNCTION_CATEGORIES: "mal_", ONT.PROCEDURAL_CATEGORIES: "proc_",
                ONT.PATIENT_CATEGORIES: "pat_"}
        keys = (ONT.MALFUNCTION_CATEGORIES if pref == "mal_" else
                ONT.PROCEDURAL_CATEGORIES if pref == "proc_" else ONT.PATIENT_CATEGORIES)
        out[f"{fam}_counts"] = {k: {"n": int(d[f"{pref}{k}"].sum()),
                                    "pct": round(100.0 * d[f"{pref}{k}"].sum() / len(d), 2)}
                                for k in keys if f"{pref}{k}" in d.columns}
    out["composites"] = {c: {"n": int(d[c].sum()), "pct": round(100.0 * d[c].sum() / len(d), 2)}
                         for c in ["serious_harm", "serious_harm_strict", "neurologic_injury",
                                   "screw_malposition_any", "conversion_or_abort", "death",
                                   "procedural_disruption", "revision_reoperation"]}
    return put("descriptive", out)


# ---------------------------------------------------------------- group comparison
def compare_by_class(d, outcomes, family_name):
    """Outcome by technology class. Fisher when any expected cell is below five."""
    sub = d[d["technology_class_primary"].isin(PRIMARY_CLASSES)]
    rows = []
    for oc in outcomes:
        if oc not in sub.columns:
            continue
        tab = pd.crosstab(sub["technology_class_primary"], sub[oc])
        for c in (0, 1):
            if c not in tab.columns:
                tab[c] = 0
        tab = tab[[0, 1]]
        if tab.shape[0] < 2 or tab.values.sum() == 0 or tab[1].sum() == 0:
            rows.append({"outcome": oc, "test": "not performed",
                         "reason": "no events or fewer than two classes present",
                         **{f"n_{k}": int(tab.loc[k].sum()) if k in tab.index else 0
                            for k in PRIMARY_CLASSES}})
            continue
        chi2, p_chi, dof, expected = stats.chi2_contingency(tab.values, correction=False)
        use_fisher = (expected < 5).any()
        if use_fisher and tab.shape == (2, 2):
            _, p = stats.fisher_exact(tab.values)
            test = "Fisher exact"
        elif use_fisher:
            p = fisher_freeman_halton(tab.values)
            test = "Fisher-Freeman-Halton (Monte Carlo)"
        else:
            p, test = p_chi, "Pearson chi-square"
        rec = {"outcome": oc, "test": test, "p": float(p),
               "chi2": float(chi2), "dof": int(dof),
               "min_expected": float(expected.min())}
        for k in PRIMARY_CLASSES:
            if k in tab.index:
                n1, n0 = int(tab.loc[k, 1]), int(tab.loc[k, 0])
                pt, lo, hi = S.clopper_pearson(n1, n1 + n0)
                rec[f"{k}_n"] = n1
                rec[f"{k}_N"] = n1 + n0
                rec[f"{k}_pct"] = round(100 * pt, 2)
                rec[f"{k}_lci"] = round(100 * lo, 2)
                rec[f"{k}_uci"] = round(100 * hi, 2)
        rows.append(rec)
    ps = [r.get("p") for r in rows]
    adj = S.benjamini_hochberg([p if p is not None else np.nan for p in ps], q=FDR_Q)
    padj = adj[0] if isinstance(adj, tuple) else adj
    for r, a in zip(rows, padj):
        r["p_adjusted_BH"] = None if not np.isfinite(a) else float(a)
    return put(f"comparison_{family_name}", rows)


def fisher_freeman_halton(table, n_sim=20000, seed=20260920):
    """Monte Carlo exact test for an r x c table. Deterministic under the seed."""
    rng = np.random.default_rng(seed)
    obs = table.astype(int)
    row, col = obs.sum(1), obs.sum(0)
    n = obs.sum()

    def stat(t):
        exp = np.outer(t.sum(1), t.sum(0)) / t.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(exp > 0, (t - exp) ** 2 / exp, 0.0)
        return v.sum()

    s0 = stat(obs)
    pool = np.repeat(np.arange(len(col)), col)
    n_col = len(col)
    # Row boundaries are fixed by the observed margins, so each permutation is
    # cut at the same offsets and every row is tabulated with one bincount
    # rather than an interpreted loop over its observations. The permutations
    # are drawn in the same order from the same seed, so this is the same
    # statistic on the same draws, not a different approximation.
    bounds = np.concatenate(([0], np.cumsum(row)))
    ge = 0
    for _ in range(n_sim):
        perm = rng.permutation(pool)
        t = np.empty_like(obs)
        for r_i in range(len(row)):
            t[r_i] = np.bincount(perm[bounds[r_i]:bounds[r_i + 1]], minlength=n_col)
        if stat(t) >= s0 - 1e-12:
            ge += 1
    return (ge + 1) / (n_sim + 1)


# ---------------------------------------------------------------- disproportionality
def disproportionality(d, outcomes):
    """Within-cohort class-versus-other-classes reporting comparison.

    Reported as reporting odds ratios between technology classes inside one
    retrieval. This is not an incidence comparison and carries no denominator.
    """
    sub = d[d["technology_class_primary"].isin(PRIMARY_CLASSES)]
    rows = []
    for cls in PRIMARY_CLASSES:
        exp = sub[sub["technology_class_primary"] == cls]
        oth = sub[sub["technology_class_primary"] != cls]
        if len(exp) < MIN_CELL_N:
            rows.append({"class": cls, "outcome": "ALL", "skipped":
                         f"fewer than {MIN_CELL_N} events in class"})
            continue
        for oc in outcomes:
            if oc not in sub.columns:
                continue
            a = int(exp[oc].sum()); b = int(len(exp) - a)
            c = int(oth[oc].sum()); dd = int(len(oth) - c)
            if a + c == 0:
                continue
            r = S.reporting_comparison(a, b, c, dd)
            r.update({"class": cls, "class_label": CLASS_LABEL[cls], "outcome": oc,
                      "descriptive_only": bool(a < 3)})
            rows.append(r)
    ps = [r.get("fisher_p") for r in rows]
    adj = S.benjamini_hochberg([p if isinstance(p, (int, float)) else np.nan for p in ps], q=FDR_Q)
    padj = adj[0] if isinstance(adj, tuple) else adj
    for r, a in zip(rows, padj):
        r["p_adjusted_BH"] = None if not np.isfinite(a) else float(a)
    return put("disproportionality_class", rows)


# ---------------------------------------------------------------- regression
def design(d, outcome, covars):
    frames, names = [], []
    for c in covars:
        v = d[c].astype(str)
        levels = sorted(v.value_counts().index.tolist(), key=lambda x: -v.value_counts()[x])
        ref = levels[0]
        for lv in levels[1:]:
            frames.append((v == lv).astype(float).to_numpy())
            names.append(f"{c}[{lv} vs {ref}]")
    if not frames:
        return None, None, None
    X = np.column_stack([np.ones(len(d))] + frames)
    return X, ["intercept"] + names, d[outcome].astype(int).to_numpy()


def logistic(d, outcome, covars, label):
    dd = d.copy()
    n_events = int(dd[outcome].sum())
    X, names, y = design(dd, outcome, covars)
    if X is None:
        return put(f"model_{label}", {"skipped": "no covariates"})
    n_par = X.shape[1] - 1
    epp = n_events / max(n_par, 1)
    rec = {"outcome": outcome, "covariates": covars, "n": int(len(dd)),
           "n_events": n_events, "n_parameters": n_par,
           "events_per_parameter": round(epp, 2), "terms": names}
    low_epp = bool(n_events < EPP_FLOOR * n_par)
    rec["events_per_parameter_below_floor"] = low_epp
    sep, sep_reason = S.has_separation(X, y, detail=True)
    rec["separation_detected"] = bool(sep)
    rec["separation_reason"] = sep_reason
    try:
        mle = sm.Logit(y, X).fit(disp=0, maxiter=200)
        beta, se = mle.params, mle.bse
        converged = bool(mle.mle_retvals.get("converged", False))
    except Exception as e:
        beta, se, converged = None, None, False
        rec["mle_error"] = str(e)[:160]

    # Section 8.0 of the plan gives four triggers for Firth penalization and the
    # events-per-parameter floor is the first of them. The floor was recorded in
    # a note but left out of this decision, so a model below the floor with no
    # separation, a converging fit and modest coefficients was estimated by
    # maximum likelihood while its own note said Firth had been applied. That is
    # precisely the case Firth exists to correct: at low events per parameter the
    # maximum likelihood estimate is biased away from the null, so an
    # uncorrected estimate there overstates the very contrast being reported.
    big_beta = bool(beta is not None and np.max(np.abs(beta[1:])) > 5)
    triggers = [name for name, fired in (
        ("events per parameter below the floor of " + str(EPP_FLOOR), low_epp),
        ("separation detected", sep),
        ("maximum likelihood did not converge", not converged),
        ("a coefficient exceeded five in absolute value", big_beta)) if fired]
    use_firth = bool(triggers)
    rec["firth_triggers"] = triggers
    rec["estimator"] = "Firth penalized" if use_firth else "maximum likelihood"
    if use_firth:
        f = S.firth_logistic(X, y)
        beta, se = np.asarray(f["beta"]), np.asarray(f["se"])
    if beta is None:
        rec["failed"] = True
        return put(f"model_{label}", rec)

    z = np.where(se > 0, beta / se, np.nan)
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    rec["estimates"] = [
        {"term": nm, "beta": float(b), "se": float(s),
         "odds_ratio": float(np.exp(b)),
         "or_lci": float(np.exp(b - 1.96 * s)), "or_uci": float(np.exp(b + 1.96 * s)),
         "p": float(pp)}
        for nm, b, s, pp in zip(names, beta, se, p)]
    # collinearity on the design matrix
    try:
        corr = np.corrcoef(X[:, 1:], rowvar=False)
        rec["max_abs_offdiag_correlation"] = float(
            np.nanmax(np.abs(corr - np.eye(corr.shape[0])))) if corr.ndim == 2 else None
        rec["condition_number"] = float(np.linalg.cond(X))
    except Exception:
        pass
    return put(f"model_{label}", rec)


# ---------------------------------------------------------------- temporal
def temporal(d):
    out = {}
    yr = d.dropna(subset=["year"]).copy()
    yr["year"] = yr["year"].astype(int)
    out["annual_total"] = {str(k): int(v) for k, v in yr["year"].value_counts().sort_index().items()}
    for cls in PRIMARY_CLASSES + ["E_IMAGING", "D_UNCERTAIN"]:
        s = yr[yr["technology_class_primary"] == cls]["year"].value_counts().sort_index()
        out[f"annual_{cls}"] = {str(k): int(v) for k, v in s.items()}
    for oc in ["serious_harm", "screw_malposition_any", "conversion_or_abort"]:
        g = yr.groupby("year")[oc].agg(["sum", "count"])
        out[f"annual_prop_{oc}"] = {str(int(k)): {"n": int(r["sum"]), "N": int(r["count"]),
                                                  "pct": round(100 * r["sum"] / r["count"], 2)}
                                    for k, r in g.iterrows()}
    # Poisson versus negative binomial by likelihood ratio, decided by rule.
    # Time is the calendar year, every year from the first event to the window's
    # end, a year without events entering as a zero, and the final year carrying
    # only the months the window covers as its exposure. The first version
    # indexed the years that had events, so a gap of empty years counted as one
    # year, and it counted the January-to-August final year as a full one (A38).
    counts = yr["year"].value_counts().sort_index()
    if len(counts) >= 6:
        years = np.arange(int(counts.index.min()), int(counts.index.max()) + 1)
        y = counts.reindex(years, fill_value=0).to_numpy()
        expo = np.ones(len(years))
        if years[-1] == WINDOW_END_YEAR:
            expo[-1] = WINDOW_END_MONTH / 12.0
        t = years - years[0]
        Xt = sm.add_constant(t)
        pois = sm.GLM(y, Xt, family=sm.families.Poisson(), exposure=expo).fit()
        try:
            nb = sm.NegativeBinomial(y, Xt, exposure=expo).fit(disp=0, maxiter=200)
            lr = 2 * (nb.llf - pois.llf)
            p_lr = 0.5 * (1 - stats.chi2.cdf(lr, 1))
        except Exception:
            nb, lr, p_lr = None, float("nan"), float("nan")
        chosen = "negative binomial" if (np.isfinite(p_lr) and p_lr < 0.05) else "Poisson"
        mod = nb if chosen.startswith("negative") and nb is not None else pois
        out["trend_model"] = {
            "model": chosen, "lr_stat": float(lr) if np.isfinite(lr) else None,
            "lr_p": float(p_lr) if np.isfinite(p_lr) else None,
            "years": [str(int(v)) for v in years],
            "n_years_without_events": int((y == 0).sum()),
            "final_year_exposure": float(expo[-1]),
            "unit": "events, the unit of analysis of Section 2.0; report-level counts are S8",
            "beta_time": float(mod.params[1]),
            "rate_ratio_per_year": float(np.exp(mod.params[1])),
            "rr_lci": float(np.exp(mod.params[1] - 1.96 * mod.bse[1])),
            "rr_uci": float(np.exp(mod.params[1] + 1.96 * mod.bse[1])),
            "p": float(mod.pvalues[1]),
            "pearson_dispersion": float(pois.pearson_chi2 / pois.df_resid),
            "interpretation": "change in REPORTING VOLUME, never in incidence"}
    return put("temporal", out)


# ---------------------------------------------------------------- missingness
def missingness(d):
    out = {}

    def is_missing(series):
        v = series.astype(str).str.strip()
        return (v == "") | v.str.upper().isin(
            ["NA", "UNKNOWN", "UNK", "NOT REPORTED", "NOT_REPORTED", "NONE"])

    for c in d.columns:
        if c.endswith("_span") or c.startswith(("mal_", "proc_", "pat_", "patm_")):
            continue
        miss = int(is_missing(d[c]).sum())
        out[c] = {"missing": miss, "pct": round(100 * miss / len(d), 2)}
    # by class under the SAME rule as overall; the first version counted blanks
    # only here, so the two parts of the audit disagreed (A38)
    by_class = {}
    for cls in PRIMARY_CLASSES + ["E_IMAGING", "D_UNCERTAIN"]:
        s = d[d["technology_class_primary"] == cls]
        if len(s) == 0:
            continue
        by_class[cls] = {c: round(100 * is_missing(s[c]).mean(), 2)
                         for c in MISSINGNESS_FIELDS if c in s.columns}
        by_class[cls]["_n"] = int(len(s))
    return put("missingness", {"overall": out, "by_class": by_class})


# ---------------------------------------------------------------- main
def main():
    d = load()
    print(f"== p03 analysis: {len(d)} events ==")
    descriptives(d)
    d["era"] = d["year"].map(era)
    d["source"] = np.where(d["report_source_code"].str.contains("Manufacturer", case=False, na=False),
                           "manufacturer", "other")

    PRIMARY = ["serious_harm"]
    SECONDARY_PATIENT = ["neurologic_injury", "revision_reoperation", "death",
                         "pat_dural_injury", "pat_csf_leak", "pat_vascular_injury",
                         "pat_infection", "pat_spinal_cord_injury", "pat_motor_deficit"]
    SECONDARY_PROC = ["screw_malposition_any", "proc_breach", "proc_breach_medial",
                      "proc_breach_lateral", "proc_wrong_level", "proc_screw_repositioned",
                      "conversion_or_abort", "proc_delay", "proc_repeat_imaging"]
    SECONDARY_MAL = [f"mal_{k}" for k in ONT.MALFUNCTION_CATEGORIES]

    compare_by_class(d, PRIMARY, "primary")
    compare_by_class(d, SECONDARY_PATIENT, "secondary_patient")
    compare_by_class(d, SECONDARY_PROC, "secondary_procedural")
    compare_by_class(d, SECONDARY_MAL, "secondary_malfunction")

    disproportionality(d, PRIMARY + SECONDARY_PATIENT + SECONDARY_PROC + SECONDARY_MAL)

    prim = d[d["technology_class_primary"].isin(PRIMARY_CLASSES)].copy()
    logistic(prim, "serious_harm", ["technology_class_primary", "era", "source"],
             "primary_serious_harm")

    # Section 7.0 of the plan names a rule, not a list: a model is fitted for
    # every key secondary binary outcome carrying at least MIN_MODEL_EVENTS
    # events. Naming four outcomes here instead would let the results decide
    # which models exist, which is the selection the prespecification exists to
    # prevent. The inventory records both sides of the rule so a reader can see
    # what was not modeled and why.
    fitted, not_fitted = [{"outcome": "serious_harm", "role": "primary",
                           "n_events": int(prim["serious_harm"].sum())}], []
    for oc in SECONDARY_PATIENT + SECONDARY_PROC:
        if oc not in prim.columns:
            not_fitted.append({"outcome": oc, "n_events": 0, "reason": "column absent"})
            continue
        n_ev = int(prim[oc].sum())
        if n_ev >= MIN_MODEL_EVENTS:
            logistic(prim, oc, ["technology_class_primary", "era"], oc)
            fitted.append({"outcome": oc, "role": "key secondary", "n_events": n_ev})
        else:
            not_fitted.append({"outcome": oc, "n_events": n_ev,
                               "reason": f"fewer than {MIN_MODEL_EVENTS} events"})
    # Not named "model_*": p08 builds the multivariable table by scanning every
    # result key with that prefix, and an inventory is not a fitted model.
    put("regression_inventory",
        {"rule": (f"logistic model fitted for the primary endpoint and for every key secondary "
                  f"binary outcome with at least {MIN_MODEL_EVENTS} events, prespecified in "
                  f"Section 7.0 of the analysis plan"),
         "min_events": MIN_MODEL_EVENTS,
         "fitted": fitted, "not_fitted": not_fitted})

    temporal(d)
    missingness(d)

    # malfunction-to-harm concordance: the central descriptive claim
    conc = pd.crosstab(d["malfunction_present"], d["injury_present"])
    put("malfunction_harm_concordance",
        {"table": {str(i): {str(c): int(conc.loc[i, c]) for c in conc.columns} for i in conc.index},
         "n": int(len(d))})

    path = os.path.join(AN, "FINAL_ANALYSIS_RESULTS.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
