"""p06 - the prespecified sensitivity analyses.

Each repeats the primary comparison under one altered assumption. Section 12.0
of the analysis plan declares twelve, S1 through S12, and this stage also
reports the unaltered primary contrast as S0 for comparison. S12 can yield more
than one contrast when more than one manufacturer group qualifies; every one is
reported and the designation follows the rule fixed in the plan.

All were declared before results were seen, and all are reported whether or not
they agree with the primary analysis.
"""
from __future__ import annotations
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
from scipy import stats
import paths as P
import statlib as S
import ontology as ONT
import p03_analysis as A

PREFIX = "rnps"
COH, AN = P.COHORT(), P.ANALYSIS()
PRIMARY_CLASSES = A.PRIMARY_CLASSES


def primary_contrast(d, label, note=""):
    """The primary endpoint by technology class, under whatever subset is passed."""
    sub = d[d["technology_class_primary"].isin(PRIMARY_CLASSES)]
    rec = {"analysis": label, "note": note, "n_events": int(len(sub))}
    if len(sub) == 0:
        rec["skipped"] = "empty subset"
        return rec
    tab = pd.crosstab(sub["technology_class_primary"], sub["serious_harm"])
    for c in (0, 1):
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[[0, 1]]
    for k in PRIMARY_CLASSES:
        if k in tab.index:
            a, b = int(tab.loc[k, 1]), int(tab.loc[k, 0])
            p, lo, hi = S.clopper_pearson(a, a + b)
            rec[k] = {"n_harm": a, "N": a + b, "pct": round(100 * p, 2),
                      "lci": round(100 * lo, 2), "uci": round(100 * hi, 2)}
        else:
            rec[k] = {"n_harm": 0, "N": 0, "pct": None}
    if tab.shape[0] >= 2 and tab[1].sum() > 0:
        chi2, p_chi, dof, expected = stats.chi2_contingency(tab.values, correction=False)
        if (expected < 5).any():
            p = (stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2)
                 else A.fisher_freeman_halton(tab.values))
            test = "Fisher exact" if tab.shape == (2, 2) else "Fisher-Freeman-Halton"
        else:
            p, test = p_chi, "Pearson chi-square"
        rec.update({"test": test, "p": float(p), "min_expected": float(expected.min())})
    else:
        rec["test"] = "not performed"
    # pairwise reporting comparison against the rest of the cohort
    rec["pairwise"] = {}
    for k in PRIMARY_CLASSES:
        if k not in tab.index:
            continue
        a, b = int(tab.loc[k, 1]), int(tab.loc[k, 0])
        c = int(tab[1].sum() - a)
        dd = int(tab[0].sum() - b)
        rec["pairwise"][k] = S.reporting_comparison(a, b, c, dd)
    return rec


def main():
    d = A.load()
    d["era"] = d["year"].map(A.era)
    rep = pd.read_csv(os.path.join(COH, f"{PREFIX}_REPORT_LEVEL_V1.csv"), dtype=str,
                      keep_default_na=False, na_filter=False, low_memory=False)
    t3 = pd.read_csv(os.path.join(COH, f"{PREFIX}_TIER3_CLASSIFIED_V1.csv"), dtype=str,
                     keep_default_na=False, na_filter=False, low_memory=False)
    for c in ["serious_harm", "pedicle_tier"]:
        if c in t3.columns:
            t3[c] = pd.to_numeric(t3[c], errors="coerce").fillna(0).astype(int)

    out = [primary_contrast(d, "S0_primary", "Tier 1 plus Tier 2, all classes as assigned")]

    # S1 strict pedicle definition
    out.append(primary_contrast(d[d["pedicle_tier"] == 1], "S1_tier1_only",
                                "Explicit pedicle screw evidence only"))
    # S2 broad pedicle definition
    common = [c for c in d.columns if c in t3.columns]
    broad = pd.concat([d[common], t3[common]], ignore_index=True)
    for c in ["serious_harm"]:
        broad[c] = pd.to_numeric(broad[c], errors="coerce").fillna(0).astype(int)
    out.append(primary_contrast(broad, "S2_tier123",
                                "Tier 1 plus Tier 2 plus the Tier 3 comparison stratum"))
    # S3, S4, S5 single-class descriptions
    for cls, lab in (("A_ROBOTIC", "S3_robotic_only"), ("B_NAVIGATION", "S4_navigation_only"),
                     ("C_INTEGRATED", "S5_integrated_only")):
        s = d[d["technology_class_primary"] == cls]
        n = len(s)
        h = int(s["serious_harm"].sum()) if n else 0
        p, lo, hi = S.clopper_pearson(h, n) if n else (None, None, None)
        out.append({"analysis": lab, "n_events": n, "n_serious_harm": h,
                    "pct": None if p is None else round(100 * p, 2),
                    "lci": None if lo is None else round(100 * lo, 2),
                    "uci": None if hi is None else round(100 * hi, 2),
                    "note": f"single-class description, {A.CLASS_LABEL[cls]}"})
    # S6 exclude imaging-integrated and uncertain device classification.
    # Section 3.0 already confines the primary comparison to A, B and C, so
    # removing events whose PRIMARY class is D or E removes nothing from it: as
    # first written, S6 was the primary contrast again (amendment A38). The
    # reading that alters the comparison removes every event naming a D or E
    # device at all, including A, B and C events that also name one.
    out.append(primary_contrast(
        d[~d["technology_classes"].str.contains("D_UNCERTAIN|E_IMAGING", na=False)],
        "S6_exclude_uncertain_and_imaging",
        "Events naming any unclassifiable or imaging-integrated device removed, whatever "
        "their primary class"))
    # S7 single-class reports only
    single = d[~d["technology_classes"].str.contains(r"\|", na=False)]
    out.append(primary_contrast(single, "S7_single_class_reports",
                                "Reports naming devices from one technology class only"))
    # S8 stricter deduplication: manufacturer report number linkage only. A8
    # found that rule inert in this source, so S8 is the report-level analysis
    # Section 2.0 asks for whenever report and event counts differ by over 1%.
    strict, check = strict_linkage(rep, d)
    s8 = primary_contrast(strict, "S8_strict_linkage",
                          "Report-level analysis: linkage by manufacturer report number alone, "
                          "inert in this source (A8), so every eligible report is its own event")
    s8.update(check)
    out.append(s8)
    # S9 alternative serious-harm definition
    alt = d.copy()
    alt["serious_harm"] = alt["serious_harm_strict"]
    out.append(primary_contrast(alt, "S9_strict_harm_definition",
                                "Death, spinal cord injury, motor deficit, vascular or visceral "
                                "injury, permanent impairment or reoperation"))
    # S10 exclude the final partial reporting period
    last = int(np.nanmax(d["year"].to_numpy()))
    out.append(primary_contrast(d[d["year"] < last], f"S10_exclude_{last}",
                                f"Final reporting year {last} removed as potentially incomplete"))
    # S11 exclude recall-coincident reports
    recall = recall_coincident_keys()
    if recall:
        keep = d[~d["mdr_report_key"].isin(recall)]
        n_abc = int(d["technology_class_primary"].isin(PRIMARY_CLASSES).sum()
                    - keep["technology_class_primary"].isin(PRIMARY_CLASSES).sum())
        out.append(primary_contrast(keep, "S11_exclude_recall_coincident",
                                    f"{n_abc} events in the compared classes ({len(recall)} in all "
                                    "classes) received within ninety days after a recall "
                                    "initiation by the same firm removed"))

    # The Tier 3 comparison stratum on its own. Section 2.0 has it analyzed
    # separately and merged into the primary cohort only in S2; this is the
    # separate analysis. It is not a sensitivity analysis and is not numbered.
    out.append(primary_contrast(t3, "T3_tier3_stratum_alone",
                                "Tier 3 comparison stratum alone: spinal events without pedicle "
                                "screw evidence, never merged into the primary cohort"))

    # S12 within-manufacturer comparison, the key secondary analysis.
    # Technology class is confounded with manufacturer by construction; holding
    # the firm fixed holds its reporting practice fixed with it.
    d = d.copy()
    d["_mfr"] = d["manufacturer"].str.split(";").str[0].str.strip().str.upper()
    d["_mfr_group"] = np.select(
        [d["_mfr"].str.contains("MEDTRONIC|MAZOR", na=False),
         d["_mfr"].str.contains("GLOBUS|NUVASIVE", na=False),
         d["_mfr"].str.contains("BRAINLAB", na=False),
         d["_mfr"].str.contains("STRYKER", na=False),
         d["_mfr"].str.contains("MEDTECH|ZIMMER", na=False)],
        ["Medtronic group", "Globus group", "Brainlab", "Stryker", "Zimmer Biomet group"],
        default="Other")
    for grp, sub in d.groupby("_mfr_group"):
        # "Other" pools every residual firm. Section 12.0 asks for one firm's own
        # portfolio, so a pool of firms is not a qualifying group (A38).
        if grp == "Other":
            continue
        present = [c for c in PRIMARY_CLASSES
                   if (sub["technology_class_primary"] == c).sum() >= 10]
        if len(present) < 2:
            continue
        out.append(primary_contrast(
            sub, f"S12_within_{grp.replace(' ', '_')}",
            f"Within {grp}, whose portfolio spans {len(present)} technology classes; "
            f"holds firm-level reporting practice fixed"))

    # Section 12.0 designates S12 in the singular, but more than one firm can
    # satisfy it. Every qualifying firm is run and reported; the designation
    # goes to the largest by event count, by a rule fixed here before any of
    # these numbers exist, so that no post-hoc choice decides which contrast the
    # manuscript calls the key secondary analysis.
    s12 = [r for r in out if r["analysis"].startswith("S12_")]
    chosen = max(s12, key=lambda r: r.get("n_events", 0)) if s12 else None
    for r in s12:
        r["designated_key_secondary"] = r is chosen
        r["designation_rule"] = ("largest qualifying manufacturer group by event count, "
                                 "fixed before results")

    path = os.path.join(AN, "SENSITIVITY_ANALYSES.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"analyses": out}, f, indent=1,
                  default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o))
    flat = []
    for r in out:
        row = {k: v for k, v in r.items() if not isinstance(v, dict)}
        for k in PRIMARY_CLASSES:
            if isinstance(r.get(k), dict):
                for kk, vv in r[k].items():
                    row[f"{k}_{kk}"] = vv
        flat.append(row)
    pd.DataFrame(flat).to_csv(os.path.join(AN, "SENSITIVITY_ANALYSES.csv"),
                              index=False, encoding="utf-8")
    print(f"{len(out)} sensitivity analyses -> {path}")
    for r in out:
        print(f'   {r["analysis"]:36s} n={r.get("n_events", r.get("n_events", 0)):5} '
              f'p={r.get("p", "-")}')


def strict_linkage(rep, d):
    """S8: the events rebuilt under linkage rule L1 alone, then re-classified.

    The primary linkage joins two reports under L1 (shared manufacturer report
    number and manufacturer) or under L2+L3+L4 (same device family and firm,
    compatible dates, similar narrative). Linking by L1 alone can only join
    fewer reports, so it can only split events, never merge them. The first
    version of this function filtered the primary event set, which can drop an
    event but never split one, so it returned the primary analysis unchanged
    (amendment A38). This re-links the same reports p01 links, by L1 only,
    rebuilds each event's narrative union exactly as p01 does, and re-runs the
    frozen classifier on it.
    """
    import p01_build_cohort as B
    import p02_apply_nlp as N
    lk = rep[rep["exclusion_code"].isin(["", "EX4"])].copy()     # p01's linkable set
    rn = lk["report_number"].astype(str).str.strip()
    mf = lk["manufacturer"].map(lambda s: B.mfr_entity(str(s).split(";")[0]))
    has = (rn != "") & ~rn.str.upper().isin(B.MISSING)
    lk["_grp"] = np.where(has, "L1|" + rn + "|" + mf, "SOLO|" + lk["mdr_report_key"])
    lk["_order"] = np.arange(len(lk))
    lk["_sev"] = lk["event_type"].str.upper().map(B.SEVERITY_RANK).fillna(0).astype(int)
    srt = lk.sort_values(["_grp", "_sev", "date_received", "mdr_report_key"],
                         ascending=[True, False, True, True])
    rep_key = srt.drop_duplicates("_grp").set_index("_grp")["mdr_report_key"]
    lk["_rep"] = lk["_grp"].map(rep_key)
    ev = lk[(lk["mdr_report_key"] == lk["_rep"]) & (lk["eligible"].astype(str) == "1")].copy()
    multi = lk[lk["_grp"].duplicated(keep=False)].sort_values("_order")
    keys = multi.groupby("_rep")["mdr_report_key"].apply(lambda x: ";".join(x))
    ev["n_reports_in_event"] = ev["mdr_report_key"].map(
        multi.groupby("_rep").size()).fillna(1).astype(int)
    ev["linked_report_keys"] = ev["mdr_report_key"].map(keys).fillna("")
    for col in ("event_text", "manufacturer_narrative"):
        def union(x):
            seen, parts = set(), []
            for v in x:
                v = str(v).strip()
                if v and v not in seen:
                    seen.add(v)
                    parts.append(v)
            return " \n [LINKED REPORT] \n ".join(parts)
        merged = ev["mdr_report_key"].map(multi.groupby("_rep")[col].apply(union))
        ev[col] = merged.where(merged.notna() & (merged != ""), ev[col])
    c = N.classify(ev.drop(columns=[x for x in ev.columns if x.startswith("_")]))
    c["serious_harm"] = pd.to_numeric(c["serious_harm"], errors="coerce").fillna(0).astype(int)

    # The rebuild must reproduce the primary classification wherever the two
    # linkages form the same event; otherwise it measures the rebuild, not linkage.
    prim = d.set_index("mdr_report_key")
    same = c[c["mdr_report_key"].isin(prim.index)].copy()
    same["_pk"] = same["mdr_report_key"].map(prim["linked_report_keys"])
    same = same[same["linked_report_keys"] == same["_pk"]]
    agree = int((same["serious_harm"].to_numpy()
                 == prim.loc[same["mdr_report_key"], "serious_harm"].astype(int).to_numpy()).sum())
    if agree != len(same):
        raise SystemExit(f"p06 S8 FAILED: the rebuild reproduces the primary serious-harm "
                         f"label on {agree} of {len(same)} identically linked events")
    check = {"n_events_all_classes": int(len(c)), "n_events_primary_all_classes": int(len(d)),
             "n_identically_linked_events_reproduced": agree}
    return c, check


def recall_coincident_keys():
    """Report keys falling within ninety days after a recall initiation for the same firm."""
    path = os.path.join(P.REGULATORY(), "recall_sweep.csv")
    if not os.path.exists(path):
        return set()
    rc = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    d = pd.read_csv(os.path.join(COH, f"{PREFIX}_ANALYSIS_READY_V1.csv"), dtype=str,
                    keep_default_na=False, na_filter=False, low_memory=False)
    windows = []
    for _, r in rc.iterrows():
        s = str(r.get("event_date_initiated", ""))[:10].replace("-", "")
        if len(s) == 8 and s.isdigit():
            windows.append((s, str(pd.Timestamp(s) + pd.Timedelta(days=90)).replace("-", "")[:8],
                            str(r.get("recalling_firm", "")).upper()[:12]))
    keys = set()
    for _, row in d.iterrows():
        dr = str(row["date_received"])[:8]
        mf = str(row["manufacturer"]).upper()[:12]
        for a, b, firm in windows:
            if firm and firm in mf and a <= dr <= b:
                keys.add(row["mdr_report_key"])
                break
    return keys


if __name__ == "__main__":
    main()
