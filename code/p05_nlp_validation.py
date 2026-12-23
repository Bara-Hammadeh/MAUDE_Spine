"""p05 - inter-model agreement, and the frozen classifier scored against it.

Amendment A35. Two independent language-model readers (stage p05a) each
annotated the blinded validation sample under the frozen codebook. This stage:

1. measures agreement between the two readers, field by field: Cohen kappa
   with an analytic and a bootstrap interval, observed agreement with an exact
   interval, the prevalence- and bias-adjusted kappa, and for the ordinal tier a
   linearly weighted kappa;
2. forms the reference standard from the fields on which the two readers agree,
   leaving a field unannotated where they disagree and uncertain where both
   wrote U;
3. scores the rule-based classifier, frozen at its ontology version, against
   that reference: sensitivity, specificity, predictive values, F1 and accuracy
   with exact binomial intervals, plus Cohen kappa, and applies the
   prespecified acceptance threshold mechanically;
4. repeats the scoring against each reader alone, as the sensitivity analysis
   that bounds what discarding the discordant fields did to the estimates;
5. compares each reader, and the consensus, with the labels the author had
   already written by hand before A35, as a calibration of the readers.

The classifier is never tuned against these numbers after they are seen. Any
change after this point is versioned, dated, and re-scored on a fresh sample.
"""
from __future__ import annotations
import os, re, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import paths as P
import statlib as S
import ontology as ONT

PREFIX = "rnps"

# Section 10.0 of the analysis plan: the pedicle-tier classification and the
# serious-harm composite must each reach a positive predictive value of at least
# PPV_FLOOR with a lower confidence bound above PPV_LCB_FLOOR. Falling short is
# reported as a limitation and triggers a documented error analysis. It does not
# license a retrospective rule change.
PPV_FLOOR = 0.80
PPV_LCB_FLOOR = 0.70

# gold field -> (classifier column, how gold is coded)
VALIDATED = {
    "DEV": ("device_in_universe", "binary"),
    "CLS": ("technology_class_primary", "categorical"),
    "TIER": ("pedicle_tier", "ordinal"),
    "MAL": ("malfunction_present_bin", "binary"),
    "INJ": ("injury_present_bin", "binary"),
    "SH": ("serious_harm", "binary"),
    "NEU": ("neurologic_injury", "binary"),
    "REOP": ("revision_reoperation", "binary"),
    "CONV": ("conversion_or_abort", "binary"),
    "MALP": ("screw_malposition_any", "binary"),
}
OUTCOMES = ["MAL", "INJ", "SH", "NEU", "REOP", "CONV", "MALP"]
UNCERTAIN = {"U", "UNCERTAIN", "?"}
CATEGORIES = {"DEV": ["0", "1"], "CLS": ["A", "B", "C", "D", "E"],
              "TIER": ["1", "2", "3", "4"], **{f: ["0", "1"] for f in OUTCOMES},
              "ELIG": ["0", "1"], "COHORT": ["0", "1"],
              "EXC": ["NONE"] + [f"EX{i}" for i in range(1, 9)]}
FIELD_LABEL = {
    "DEV": "Device in the frozen universe", "CLS": "Primary technology class",
    "TIER": "Pedicle screw evidence tier", "COHORT": "Pedicle cohort membership, Tier 1 or 2",
    "MAL": "Device malfunction", "CONV": "Conversion or abandonment",
    "MALP": "Screw malposition, breach or wrong level", "INJ": "Any patient consequence",
    "SH": "Serious harm composite", "NEU": "Neurologic injury",
    "REOP": "Reoperation or revision", "ELIG": "Stays in cohort, no exclusion",
    "EXC": "Exclusion code"}
N_BOOT = 2000
BOOT_SEED = 20260920


# ------------------------------------------------------------------ labels
def parse_labels(path):
    """One line per record:  A0001 | DEV=1 | CLS=B | TIER=1 | MAL=1 | INJ=0 | ... | note"""
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        aid = parts[0].upper()
        if not re.fullmatch(r"A\d{4}", aid):
            continue
        rec = {"annotation_id": aid, "gold_notes": ""}
        notes = []
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                k, v = k.strip().upper(), v.strip()
                if k in VALIDATED or k == "EXC":
                    rec[f"gold_{k}"] = v
                else:
                    notes.append(p)
            elif p:
                notes.append(p)
        rec["gold_notes"] = "; ".join(notes)
        rows.append(rec)
    return pd.DataFrame(rows)


def load_reader(tag: str) -> pd.DataFrame:
    path = os.path.join(P.ANNOT(), "LLM", f"LLM_LABELS_{tag}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"p05 FAILED: {path} absent. Run p05a first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    for f in list(VALIDATED) + ["EXC"]:
        df[f] = df[f].str.strip().str.upper()
    # derived fields: cohort membership from the tier, eligibility from the exclusion
    df["COHORT"] = np.where(df["TIER"].isin(["1", "2"]), "1",
                            np.where(df["TIER"].isin(["3", "4"]), "0", "U"))
    df["ELIG"] = np.where(df["EXC"] == "NONE", "1", np.where(df["EXC"] == "U", "U", "0"))
    if "reader_failure" not in df.columns:
        df["reader_failure"] = "0"
    return df


def author_labels() -> pd.DataFrame:
    """Labels the author wrote by hand before A35, keyed by report key."""
    path = os.path.join(P.ANNOT(), "GOLD_LABELS_BY_REPORT_KEY.txt")
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        rec = {"mdr_report_key": parts[0]}
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                if k.strip().upper() in VALIDATED or k.strip().upper() == "EXC":
                    rec[k.strip().upper()] = v.strip().upper()
        rows.append(rec)
    df = pd.DataFrame(rows).fillna("")
    if "EXC" not in df.columns:
        df["EXC"] = ""
    df["EXC"] = df["EXC"].replace("", "NONE")
    if "TIER" in df.columns:
        df["COHORT"] = np.where(df["TIER"].isin(["1", "2"]), "1",
                                np.where(df["TIER"].isin(["3", "4"]), "0", "U"))
    df["ELIG"] = np.where(df["EXC"] == "NONE", "1", "0")
    return df


# --------------------------------------------------------------- agreement
def agreement(x: pd.Series, y: pd.Series, field: str) -> dict:
    """Agreement between two readers on one field, uncertain labels set aside."""
    x = x.astype(str).str.strip().str.upper()
    y = y.astype(str).str.strip().str.upper()
    n_total = int(len(x))
    any_u = x.isin(UNCERTAIN) | y.isin(UNCERTAIN)
    both_u = x.isin(UNCERTAIN) & y.isin(UNCERTAIN)
    cats = CATEGORIES[field]
    ok = ~any_u & x.isin(cats) & y.isin(cats)
    a, b = x[ok].tolist(), y[ok].tolist()
    n = len(a)
    out = {"field": field, "label": FIELD_LABEL.get(field, field), "n_records": n_total,
           "n_scored": n, "n_either_uncertain": int(any_u.sum()),
           "n_both_uncertain": int(both_u.sum())}
    if n < 10:
        out["skipped"] = f"only {n} records with a definite label from both readers"
        return out
    agree = int(sum(p == q for p, q in zip(a, b)))
    po, lo, hi = S.clopper_pearson(agree, n)
    k = S.cohen_kappa(a, b)
    kb = S.kappa_bootstrap(a, b, n_boot=N_BOOT, seed=BOOT_SEED)
    out.update({"n_agree": agree, "observed_agreement": po, "agree_lci": lo, "agree_uci": hi,
                "kappa": k["kappa"], "kappa_lci": k["low"], "kappa_uci": k["high"],
                "kappa_boot_lci": kb["low"], "kappa_boot_uci": kb["high"],
                "pabak": S.pabak(a, b, n_categories=len(cats)),
                "prevalence_reader_A": {c: a.count(c) / n for c in cats},
                "prevalence_reader_B": {c: b.count(c) / n for c in cats}})
    if field == "TIER":
        wk = S.kappa_bootstrap(a, b, n_boot=N_BOOT, seed=BOOT_SEED,
                               categories=cats, weights="linear")
        out.update({"weighted_kappa_linear": wk["kappa"], "weighted_kappa_lci": wk["low"],
                    "weighted_kappa_uci": wk["high"]})
    # sensitivity: U kept as a category of its own rather than set aside
    xu = x.where(x.isin(cats + ["U"]), "U").tolist()
    yu = y.where(y.isin(cats + ["U"]), "U").tolist()
    out["kappa_with_uncertain_as_category"] = S.cohen_kappa(xu, yu)["kappa"]
    return out


def landis_koch(k: float) -> str:
    if not np.isfinite(k):
        return "not estimable"
    for cut, name in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                      (0.80, "substantial")):
        if k <= cut:
            return name
    return "almost perfect"


def intermodel(A: pd.DataFrame, B: pd.DataFrame):
    m = A.merge(B, on=["annotation_id", "mdr_report_key"], suffixes=("_A", "_B"),
                validate="one_to_one")
    fields = ["DEV", "CLS", "TIER", "COHORT", "MAL", "CONV", "MALP", "INJ", "SH", "NEU",
              "REOP", "ELIG", "EXC"]
    res, disagree = {}, []
    for f in fields:
        r = agreement(m[f + "_A"], m[f + "_B"], f)
        r["landis_koch"] = landis_koch(r.get("kappa", float("nan")))
        res[f] = r
        diff = m[m[f + "_A"] != m[f + "_B"]]
        for _, row in diff.iterrows():
            disagree.append({"annotation_id": row["annotation_id"],
                             "mdr_report_key": row["mdr_report_key"], "field": f,
                             "reader_A": row[f + "_A"], "reader_B": row[f + "_B"]})
    return res, pd.DataFrame(disagree), m


def consensus(m: pd.DataFrame) -> pd.DataFrame:
    """Reference standard: the value both readers gave; U where both wrote U;
    unannotated where they disagree, so a discordant field never enters scoring."""
    out = pd.DataFrame({"annotation_id": m["annotation_id"],
                        "mdr_report_key": m["mdr_report_key"]})
    for f in list(VALIDATED) + ["EXC"]:
        a, b = m[f + "_A"], m[f + "_B"]
        out[f"gold_{f}"] = np.where(a == b, a, "")
    out["gold_EXC"] = out["gold_EXC"].replace("NONE", "")
    out["gold_notes"] = "dual-reader consensus"
    return out


def write_consensus_lines(g: pd.DataFrame, path: str):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Reference standard of amendment A35: fields on which both language-model\n"
                 "# readers agreed. A field the readers disagreed on is omitted, which the\n"
                 "# codebook treats as unannotated, never as zero.\n")
        for _, r in g.iterrows():
            parts = [r["annotation_id"]]
            for f in VALIDATED:
                if r[f"gold_{f}"] != "":
                    parts.append(f"{f}={r[f'gold_{f}']}")
            if r["gold_EXC"]:
                parts.append(f"EXC={r['gold_EXC']}")
            fh.write(" | ".join(parts) + "\n")


# --------------------------------------------------------------- classifier
def build_classifier_view():
    """The classifier's own answer for every record in the annotation sample.

    Device, class and tier exist for every retrieved report. Outcome variables
    exist where the classifier derived them: the primary cohort and the Tier 3
    comparison stratum. Elsewhere they are absent, never zero.
    """
    coh, ann = P.COHORT(), P.ANNOT()
    key = pd.read_csv(os.path.join(ann, "ANNOTATION_KEY.csv"), dtype=str,
                      keep_default_na=False, na_filter=False)
    keys = set(key["mdr_report_key"])
    outc = ["mdr_report_key", "malfunction_present", "injury_present", "serious_harm",
            "neurologic_injury", "revision_reoperation", "conversion_or_abort",
            "screw_malposition_any"]

    def read(name, cols):
        it = pd.read_csv(os.path.join(coh, name), dtype=str, keep_default_na=False,
                         na_filter=False, usecols=cols, chunksize=50000)
        return pd.concat([c[c["mdr_report_key"].isin(keys)] for c in it])

    rep = read(f"{PREFIX}_REPORT_LEVEL_V1.csv",
               ["mdr_report_key", "device_in_universe", "technology_class_primary",
                "pedicle_tier", "exclusion_code"]).drop_duplicates("mdr_report_key")
    prim = read(f"{PREFIX}_ANALYSIS_READY_V1.csv", outc).drop_duplicates("mdr_report_key")
    t3p = os.path.join(coh, f"{PREFIX}_TIER3_CLASSIFIED_V1.csv")
    t3 = (read(f"{PREFIX}_TIER3_CLASSIFIED_V1.csv", outc).drop_duplicates("mdr_report_key")
          if os.path.exists(t3p) else pd.DataFrame(columns=outc))
    t3 = t3[~t3["mdr_report_key"].isin(prim["mdr_report_key"])]
    prim["outcome_source"] = "primary"
    t3["outcome_source"] = "tier3_stratum"
    outcomes = pd.concat([prim, t3], ignore_index=True).set_index("mdr_report_key")
    rep = rep.set_index("mdr_report_key")

    out = []
    for _, k in key.iterrows():
        mk = k["mdr_report_key"]
        row = {"annotation_id": k["annotation_id"], "mdr_report_key": mk,
               "status": k["_status"], "stratum": k["_stratum"]}
        if mk in rep.index:
            b = rep.loc[mk]
            row["device_in_universe"] = int(b["device_in_universe"] or 0)
            row["technology_class_primary"] = b["technology_class_primary"]
            row["pedicle_tier"] = b["pedicle_tier"]
            row["exclusion_code"] = b["exclusion_code"]
        if mk in outcomes.index:
            p = outcomes.loc[mk]
            row["outcome_source"] = p["outcome_source"]
            # the classifier's UNCERTAIN is scored as not stated, as frozen before A35
            row["malfunction_present_bin"] = 1 if p["malfunction_present"] == "YES" else 0
            row["injury_present_bin"] = 1 if p["injury_present"] == "YES" else 0
            row["classifier_mal_uncertain"] = int(p["malfunction_present"] == "UNCERTAIN")
            row["classifier_inj_uncertain"] = int(p["injury_present"] == "UNCERTAIN")
            for c in ("serious_harm", "neurologic_injury", "revision_reoperation",
                      "conversion_or_abort", "screw_malposition_any"):
                row[c] = int(p[c] or 0)
        out.append(row)
    return pd.DataFrame(out)


def score_binary(gold, pred):
    """Sensitivity, specificity, predictive values and F1, with exact intervals."""
    g = np.asarray(gold, dtype=int)
    p = np.asarray(pred, dtype=int)
    m = S.binary_metrics(g, p)
    acc_p, acc_lo, acc_hi = S.clopper_pearson(m["tp"] + m["tn"], m["n"])
    out = {"n": m["n"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
           "f1": m["f1"], "accuracy": acc_p, "acc_lci": acc_lo, "acc_uci": acc_hi}
    for name, short in (("sensitivity", "sens"), ("specificity", "spec"),
                        ("ppv", "ppv"), ("npv", "npv")):
        out[name] = m[name]["value"]
        out[f"{short}_lci"] = m[name]["low"]
        out[f"{short}_uci"] = m[name]["high"]
    return out


def score(gold: pd.DataFrame, pred: pd.DataFrame, verbose=True):
    """Score the classifier against one reference. Returns results, errors, joined frame."""
    d = gold.merge(pred, on="annotation_id", how="inner", suffixes=("", "_pred"))
    if "mdr_report_key_pred" in d.columns:
        d = d.drop(columns=["mdr_report_key_pred"])
    results, errors = {}, []
    for gk, (col, kind) in VALIDATED.items():
        gcol = f"gold_{gk}"
        if gcol not in d.columns or col not in d.columns:
            results[gk] = {"skipped": f"missing {gcol} or {col}"}
            continue
        gv = d[gcol].fillna("").astype(str).str.strip().str.upper()
        pv = d[col]
        have = (gv != "") & pv.notna() & (pv.astype(str) != "") & (pv.astype(str) != "nan")
        raw = d[have].copy()
        raw[gcol] = gv[have]
        n_unannotated = int(((gv == "") & pv.notna()).sum())
        # Section 3.0 of the codebook: an uncertain label is not a label. It is
        # dropped from this variable's statistics and counted.
        uncertain = raw[gcol].isin(UNCERTAIN)
        n_uncertain = int(uncertain.sum())
        sub = raw[~uncertain]
        if kind == "binary":
            keep = sub[gcol].isin(["0", "1"])
            n_malformed = int((~keep).sum())
            sub = sub[keep]
        else:
            n_malformed = 0
        if len(sub) < 10:
            results[gk] = {"skipped": f"only {len(sub)} annotated",
                           "n_uncertain": n_uncertain, "n_malformed": n_malformed,
                           "n_unannotated": n_unannotated}
            continue
        if kind == "binary":
            gi, pi = sub[gcol].astype(int), sub[col].astype(float).astype(int)
            r = score_binary(gi, pi)
            k = S.cohen_kappa(gi.to_numpy(), pi.to_numpy())
            r["kappa"], r["kappa_lci"], r["kappa_uci"] = k["kappa"], k["low"], k["high"]
            wrong = sub[gi.to_numpy() != pi.to_numpy()]
        else:
            if kind == "categorical":
                pred_v = sub[col].astype(str).str.slice(0, 1).str.upper()
            else:
                pred_v = sub[col].astype(str).str.strip().str.upper()
            exact = sub[gcol] == pred_v
            k = S.cohen_kappa(sub[gcol].to_numpy(), pred_v.to_numpy())
            n = len(sub)
            acc = S.clopper_pearson(int(exact.sum()), n)
            r = {"n": int(n), "agreement": acc[0], "agree_lci": acc[1], "agree_uci": acc[2],
                 "kappa": k["kappa"], "kappa_lci": k.get("low"), "kappa_uci": k.get("high")}
            if kind == "ordinal":
                r["weighted_kappa_linear"] = S.weighted_kappa(
                    sub[gcol].tolist(), pred_v.tolist(), CATEGORIES["TIER"], "linear")["kappa"] \
                    if set(sub[gcol]) | set(pred_v) <= set(CATEGORIES["TIER"]) else float("nan")
            wrong = sub[~exact]
        for _, row in wrong.iterrows():
            errors.append({"annotation_id": row["annotation_id"],
                           "mdr_report_key": row["mdr_report_key"], "variable": gk,
                           "reference": row[gcol], "classifier": row[col],
                           "stratum": row["stratum"]})
        r["n_uncertain"] = n_uncertain
        r["n_malformed"] = n_malformed
        r["n_unannotated"] = n_unannotated
        results[gk] = r
        if verbose:
            lab = (f'sens={r["sensitivity"]:.3f} spec={r["specificity"]:.3f} '
                   f'ppv={r["ppv"]:.3f} npv={r["npv"]:.3f} kappa={r["kappa"]:.3f}'
                   if kind == "binary" else
                   f'agreement={r["agreement"]:.3f} kappa={r["kappa"]:.3f}')
            print(f'   {gk:5s} n={r["n"]:4d}  {lab}')
    return results, errors, d


def acceptance(d, results):
    """The prespecified acceptance threshold, evaluated mechanically.

    A threshold that is read off a table after the fact is not a threshold. This
    applies the plan's rule and records the verdict beside the estimate, so the
    decision is made by the criterion rather than by whoever reads the number.

    Serious harm is binary and its positive predictive value is already scored.
    Pedicle tier is ordinal and has no single predictive value, so the plan's
    criterion is read as the precision of cohort membership: among the records
    the classifier placed in Tier 1 or Tier 2, the share the reader also placed
    there. That is the quantity the criterion is protecting, because it bounds
    how much of the analysed cohort does not belong in it. A reference label of
    U is set aside here as everywhere else (codebook Section 3.0).
    """
    out = {"ppv_floor": PPV_FLOOR, "lower_bound_floor": PPV_LCB_FLOOR, "criteria": []}

    sh = results.get("SH", {})
    if "ppv" in sh:
        out["criteria"].append({
            "variable": "serious_harm",
            "metric": "positive predictive value",
            "n": (sh["tp"] + sh["fp"]) if "tp" in sh else sh.get("n"), "estimate": sh["ppv"],
            "lci": sh.get("ppv_lci"), "uci": sh.get("ppv_uci")})
    else:
        out["criteria"].append({"variable": "serious_harm", "not_evaluated":
                                sh.get("skipped", "serious harm was not scored")})

    gcol, pcol = "gold_TIER", "pedicle_tier"
    if gcol in d.columns and pcol in d.columns:
        in_cohort = {"1", "2"}
        pred = d[pcol].fillna("").astype(str).str.strip()
        goldt = d[gcol].fillna("").astype(str).str.strip().str.upper()
        sel = pred.isin(in_cohort) & (goldt != "") & ~goldt.isin(UNCERTAIN)
        n_pred = int(sel.sum())
        if n_pred >= 10:
            tp = int((sel & goldt.isin(in_cohort)).sum())
            p, lo, hi = S.clopper_pearson(tp, n_pred)
            out["criteria"].append({
                "variable": "pedicle_tier",
                "metric": "precision of cohort membership, Tier 1 or Tier 2",
                "n": n_pred, "n_confirmed": tp,
                "estimate": p, "lci": lo, "uci": hi})
        else:
            out["criteria"].append({"variable": "pedicle_tier", "not_evaluated":
                                    f"only {n_pred} records placed in the cohort"})
    else:
        out["criteria"].append({"variable": "pedicle_tier", "not_evaluated":
                                "tier was not annotated or not classified"})

    for c in out["criteria"]:
        if "estimate" not in c:
            c["meets_criterion"] = None
            continue
        c["meets_point_floor"] = bool(c["estimate"] >= PPV_FLOOR)
        c["meets_lower_bound_floor"] = bool(
            c.get("lci") is not None and c["lci"] > PPV_LCB_FLOOR)
        c["meets_criterion"] = bool(c["meets_point_floor"] and c["meets_lower_bound_floor"])

    verdicts = [c["meets_criterion"] for c in out["criteria"]]
    out["all_criteria_met"] = bool(verdicts) and all(v is True for v in verdicts)
    out["any_not_evaluated"] = any(v is None for v in verdicts)
    out["consequence_if_not_met"] = (
        "Reported as a limitation and triggers a documented error analysis. It does not "
        "license a retrospective change to the classification rules, and the ontology "
        "version stays frozen.")
    return out


def print_acceptance(acc):
    for c in acc["criteria"]:
        if "estimate" in c:
            print(f'   {c["variable"]:<14} {c["metric"][:44]:<46} '
                  f'{c["estimate"]:.3f} ({c["lci"]:.3f} to {c["uci"]:.3f})  '
                  f'{"MET" if c["meets_criterion"] else "NOT MET"}')
        else:
            print(f'   {c["variable"]:<14} not evaluated: {c["not_evaluated"]}')
    print(f'   overall: {"met" if acc["all_criteria_met"] else "NOT MET"}')


def reader_as_gold(df: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame({"annotation_id": df["annotation_id"],
                      "mdr_report_key": df["mdr_report_key"]})
    for f in VALIDATED:
        g[f"gold_{f}"] = df[f]
    g["gold_EXC"] = df["EXC"].replace("NONE", "")
    return g


# --------------------------------------------------------------------- main
def main():
    ann, nlp = P.ANNOT(), P.NLP()
    man = json.load(open(os.path.join(ann, "LLM", "LLM_RUN_MANIFEST.json"), encoding="utf-8"))
    A, B = load_reader("A"), load_reader("B")
    if len(A) != len(B):
        raise SystemExit(f"p05 FAILED: reader A labelled {len(A)} records, reader B {len(B)}")

    # 1. inter-model agreement
    print("== agreement between the two language-model readers ==")
    agr, dis, m = intermodel(A, B)
    for f, r in agr.items():
        if "skipped" in r:
            print(f"   {f:6s} {r['skipped']}")
            continue
        extra = (f"  weighted={r['weighted_kappa_linear']:.3f}" if "weighted_kappa_linear" in r
                 else "")
        print(f"   {f:6s} n={r['n_scored']:4d}  agree={r['observed_agreement']:.3f}  "
              f"kappa={r['kappa']:.3f} ({r['kappa_boot_lci']:.3f} to {r['kappa_boot_uci']:.3f}) "
              f"{r['landis_koch']:<15} PABAK={r['pabak']:.3f}{extra}")
    models = {t: {k: man["models"][t][k] for k in ("name", "label", "developer", "digest")}
              for t in ("A", "B")}
    with open(os.path.join(nlp, "INTERMODEL_AGREEMENT.json"), "w", encoding="utf-8") as fh:
        json.dump({"amendment": "A35", "n_records": int(len(m)), "readers": models,
                   "n_reader_failures": {"A": int((A["reader_failure"] == "1").sum()),
                                         "B": int((B["reader_failure"] == "1").sum())},
                   "reader_failure_keys": {
                       "A": A.loc[A["reader_failure"] == "1", "mdr_report_key"].tolist(),
                       "B": B.loc[B["reader_failure"] == "1", "mdr_report_key"].tolist()},
                   "ollama_version": man.get("ollama_version"),
                   "prompt_sha256": man.get("prompt_sha256"),
                   "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED},
                   "fields": agr}, fh, indent=1, default=float)
    flat = []
    for f, r in agr.items():
        flat.append({k: v for k, v in r.items() if not isinstance(v, dict)})
    pd.DataFrame(flat).to_csv(os.path.join(nlp, "INTERMODEL_AGREEMENT.csv"), index=False,
                              encoding="utf-8")
    dis.to_csv(os.path.join(nlp, "INTERMODEL_DISAGREEMENTS.csv"), index=False, encoding="utf-8")

    # 2. the reference standard
    gold = consensus(m)
    write_consensus_lines(gold, os.path.join(ann, "LLM", "GOLD_LABELS_LLM_CONSENSUS.txt"))

    # 3. the classifier against the consensus
    pred = build_classifier_view()
    print(f"\n== frozen classifier (ontology {ONT.ONTOLOGY_VERSION}) against the consensus ==")
    results, errors, d = score(gold, pred)
    acc = acceptance(d, results)
    print("\n   --- prespecified acceptance threshold (Section 10.0) ---")
    print_acceptance(acc)
    if not acc["all_criteria_met"]:
        print("   " + acc["consequence_if_not_met"])

    # 4. against each reader alone
    sens = {}
    for tag, df in (("A", A), ("B", B)):
        r_, e_, d_ = score(reader_as_gold(df), pred, verbose=False)
        sens[tag] = {"reader": models[tag]["label"], "results": r_,
                     "acceptance": acceptance(d_, r_)}
    with open(os.path.join(nlp, "NLP_VALIDATION_BY_READER.json"), "w", encoding="utf-8") as fh:
        json.dump(sens, fh, indent=1, default=float)

    # 4b. POST HOC, added after the serious-harm criterion was seen to fail (A36).
    # Codebook Section 4.6 lists neurologic injury and reoperation inside the
    # serious-harm composite, yet each reader sometimes wrote REOP=1 or NEU=1
    # beside SH=0. Applying that written rule mechanically to each reader's own
    # labels, then rebuilding the consensus, shows how much of the shortfall is
    # reader inconsistency rather than classifier error. It is reported beside
    # the prespecified verdict and never replaces it.
    def codebook_consistent(df):
        out = df.copy()
        imply = (out["REOP"] == "1") | (out["NEU"] == "1")
        out["n_sh_implied"] = int((imply & (out["SH"] != "1")).sum())
        out.loc[imply, "SH"] = "1"
        out.loc[imply, "INJ"] = "1"
        return out
    Ac, Bc = codebook_consistent(A), codebook_consistent(B)
    _, _, mc = intermodel(Ac, Bc)
    rc, ec, dc = score(consensus(mc), pred, verbose=False)
    acc_c = acceptance(dc, rc)
    posthoc = {"label": "POST HOC sensitivity analysis, amendment A36; does not replace the "
                        "prespecified verdict",
               "rule": "each reader's SH (and INJ) set to 1 wherever that reader wrote REOP=1 or "
                       "NEU=1, as codebook Section 4.6 defines the composite",
               "n_labels_changed": {"A": int(Ac["n_sh_implied"].iloc[0]),
                                    "B": int(Bc["n_sh_implied"].iloc[0])},
               "SH": rc.get("SH"), "INJ": rc.get("INJ"),
               "acceptance_serious_harm": [c for c in acc_c["criteria"]
                                           if c["variable"] == "serious_harm"][0]}
    shp = posthoc["acceptance_serious_harm"]
    print(f"\n   POST HOC (A36), codebook-consistent serious harm: PPV {shp['estimate']:.3f} "
          f"({shp['lci']:.3f} to {shp['uci']:.3f}); labels changed A={posthoc['n_labels_changed']['A']}"
          f" B={posthoc['n_labels_changed']['B']}")

    # 5. calibration against the author's hand labels
    hum = author_labels()
    calib = {}
    if not hum.empty:
        # every hand label is used: those in the draw, and those outside it that
        # p05a read for calibration only
        cA, cB = A, B
        pa = os.path.join(ann, "LLM", "LLM_LABELS_CALIB_A.csv")
        if os.path.exists(pa):
            xa = load_reader("CALIB_A")
            xb = load_reader("CALIB_B")
            cA, cB = pd.concat([A, xa]), pd.concat([B, xb])
            xm = xa.merge(xb, on=["annotation_id", "mdr_report_key"], suffixes=("_A", "_B"))
            cons_all = pd.concat([consensus(m), consensus(xm)])
        else:
            cons_all = consensus(m)
        hum = hum[hum["mdr_report_key"].isin(cA["mdr_report_key"])]
        for who, df in (("reader_A", cA), ("reader_B", cB),
                        ("consensus", cons_all.rename(columns={f"gold_{f}": f for f in VALIDATED})
                         .assign(EXC=lambda x: x["gold_EXC"].replace("", "NONE")))):
            j = hum.merge(df, on="mdr_report_key", suffixes=("_h", "_m"))
            calib[who] = {"n_overlap": int(len(j))}
            for f in list(VALIDATED):
                if f + "_h" not in j.columns or f + "_m" not in j.columns:
                    continue
                ok = (~j[f + "_h"].isin(UNCERTAIN | {""})) & (~j[f + "_m"].isin(UNCERTAIN | {""}))
                x, y = j.loc[ok, f + "_h"].tolist(), j.loc[ok, f + "_m"].tolist()
                if len(x) >= 5:
                    calib[who][f] = {"n": len(x),
                                     "agreement": sum(p == q for p, q in zip(x, y)) / len(x),
                                     "kappa": S.cohen_kappa(x, y)["kappa"]}
        print(f"\nauthor's hand labels in this sample: {len(hum)}; agreement written to "
              "LLM_VS_AUTHOR_LABELS.json")
    with open(os.path.join(nlp, "LLM_VS_AUTHOR_LABELS.json"), "w", encoding="utf-8") as fh:
        json.dump({"note": "Labels written by the author before amendment A35, used to "
                           "calibrate the readers. Small; descriptive only.", **calib},
                  fh, indent=1, default=float)

    n_cons = {f: int((gold[f"gold_{f}"] != "").sum()) for f in VALIDATED}
    with open(os.path.join(nlp, "NLP_VALIDATION_RESULTS.json"), "w", encoding="utf-8") as f:
        json.dump({"n_annotated": int(len(d)), "ontology_version": ONT.ONTOLOGY_VERSION,
                   "reference": "consensus of two independent language-model readers (A35)",
                   "readers": models, "n_consensus_by_field": n_cons,
                   "results": results, "acceptance": acc, "posthoc_sensitivity_A36": posthoc,
                   "intermodel_kappa": {f: r.get("kappa") for f, r in agr.items()}},
                  f, indent=1, default=float)
    pd.DataFrame(errors).to_csv(os.path.join(nlp, "NLP_ERRORS.csv"), index=False,
                                encoding="utf-8")
    print(f"\n{len(errors)} classifier disagreements with the consensus -> NLP_ERRORS.csv")


if __name__ == "__main__":
    main()
