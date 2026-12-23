"""p02 - apply the frozen ontology to the event-level cohort.

Produces the analysis-ready dataset: multi-label malfunction, procedural and
patient-consequence variables, the prespecified severity ladder, and the
composite endpoints. Every flag carries the text span that set it.

Malfunction and patient harm are computed independently and are never derived
from one another. A malfunction is not a harm; a harm is not a malfunction.
"""
from __future__ import annotations
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import paths as P
import ontology as ONT

COH = P.COHORT()
PREFIX = "rnps"


def up(s):
    return re.sub(r"\s+", " ", str(s or "")).upper().strip()


def load(name):
    p = os.path.join(COH, name)
    if not os.path.exists(p):
        raise SystemExit(f"p02 FAILED: missing {p}; run p01 first")
    return pd.read_csv(p, dtype=str, keep_default_na=False, na_filter=False, low_memory=False)


def classify(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    narr = d["event_text"].map(up)
    mfg = d["manufacturer_narrative"].map(up)
    both = (narr + " \n " + mfg)

    spans = {}

    def apply_table(table_fn, names, prefix, text_series, guard=True):
        cols = {n: np.zeros(len(d), dtype=int) for n in names}
        ev = {n: [""] * len(d) for n in names}
        for i, t in enumerate(text_series):
            for k, (span, s, e) in table_fn(t, guard=guard).items():
                cols[k][i] = 1
                ev[k][i] = span
        for n in names:
            d[f"{prefix}{n}"] = cols[n]
            spans[f"{prefix}{n}_span"] = ev[n]

    # Malfunction: the device's own behavior. Read both narratives, because a
    # manufacturer investigation often states the failure mode the reporter did not.
    apply_table(ONT.malfunction_flags, ONT.MALFUNCTION_CATEGORIES, "mal_", both)
    # Procedural consequence: what happened to the operation.
    apply_table(ONT.procedural_flags, ONT.PROCEDURAL_CATEGORIES, "proc_", both)
    # Patient consequence: read the EVENT description first. The manufacturer
    # narrative corroborates but is flagged separately so it can be excluded.
    apply_table(ONT.patient_flags, ONT.PATIENT_CATEGORIES, "pat_", narr)
    apply_table(ONT.patient_flags, ONT.PATIENT_CATEGORIES, "patm_", mfg)

    for k, v in spans.items():
        d[k] = v

    # A patient consequence counts when the event description states it, or when
    # the manufacturer narrative states it AND the structured event_type agrees.
    et = d["event_type"].str.upper()
    serious_type = et.isin(["INJURY", "DEATH"])
    for n in ONT.PATIENT_CATEGORIES:
        d[f"pat_{n}"] = ((d[f"pat_{n}"] == 1) |
                         ((d[f"patm_{n}"] == 1) & serious_type)).astype(int)

    # Implant failure is not guidance-system hardware failure.
    implant_ctx = both.map(lambda t: 1 if ONT.IMPLANT_FAILURE_CONTEXT.search(t) else 0)
    d["implant_failure_context"] = implant_ctx
    d["mal_hardware_failure"] = np.where(
        (d["mal_hardware_failure"] == 1) & (implant_ctx == 1) &
        (d[[f"mal_{k}" for k in ONT.MALFUNCTION_CATEGORIES
            if k != "hardware_failure"]].sum(axis=1) == 0), 0, d["mal_hardware_failure"])

    # ---------------- derived analytic variables ----------------
    mal_cols = [f"mal_{k}" for k in ONT.MALFUNCTION_CATEGORIES]
    proc_cols = [f"proc_{k}" for k in ONT.PROCEDURAL_CATEGORIES]
    pat_cols = [f"pat_{k}" for k in ONT.PATIENT_CATEGORIES if k != "no_patient_harm"]

    d["n_malfunction_categories"] = d[mal_cols].sum(axis=1)
    d["n_procedural_categories"] = d[proc_cols].sum(axis=1)
    d["n_patient_categories"] = d[pat_cols].sum(axis=1)

    d["malfunction_present"] = np.where(
        d["n_malfunction_categories"] > 0, "YES",
        np.where(et == "MALFUNCTION", "UNCERTAIN", "NO"))
    d["injury_present"] = np.where(
        d["n_patient_categories"] > 0, "YES",
        np.where(d["pat_no_patient_harm"] == 1, "NO",
                 np.where(et.isin(["INJURY", "DEATH"]), "UNCERTAIN", "NO")))
    d["death"] = d["pat_death"].astype(int)
    d["death_structured"] = (et == "DEATH").astype(int)
    d["procedural_disruption"] = (d["n_procedural_categories"] > 0).astype(int)
    d["revision_reoperation"] = d["pat_reoperation"].astype(int)

    # Device-relatedness explicitly stated in the text.
    devrel = re.compile(
        r"DUE\s+TO\s+THE\s+(?:DEVICE|SYSTEM|ROBOT|NAVIGATION)|"
        r"(?:DEVICE|SYSTEM|ROBOT|NAVIGATION)\s+(?:CAUSED|RESULTED\s+IN|CONTRIBUTED)|"
        r"ATTRIBUT\w*\s+TO\s+THE\s+(?:DEVICE|SYSTEM|ROBOT|NAVIGATION)|"
        r"CAUSED\s+BY\s+THE\s+(?:DEVICE|SYSTEM|ROBOT|NAVIGATION)")
    devrel_neg = re.compile(
        r"NOT\s+(?:DEVICE|PRODUCT)\s+RELATED|NO\s+DEVICE\s+(?:MALFUNCTION|DEFECT|FAILURE)|"
        r"DEVICE\s+(?:FUNCTIONED|PERFORMED)\s+(?:AS\s+INTENDED|PROPERLY|NORMALLY)|"
        r"USER\s+ERROR|OPERATOR\s+ERROR|TECHNIQUE\s+RELATED|NO\s+(?:PRODUCT|DEVICE)\s+ISSUE")
    d["device_related_stated"] = [
        "NO" if devrel_neg.search(t) else ("YES" if devrel.search(t) else "UNCERTAIN")
        for t in both]

    # ---------------- severity ladder (prespecified) ----------------
    def severity(row):
        if row["pat_death"] == 1 or str(row["event_type"]).upper() == "DEATH":
            return 7, "death"
        if row["pat_permanent_impairment"] == 1 or row["pat_spinal_cord_injury"] == 1:
            return 6, "permanent_disability"
        if row["pat_reoperation"] == 1:
            return 5, "reoperation_revision"
        for k in ("neuro_injury_any", "motor_deficit", "vascular_injury", "dural_injury",
                  "csf_leak", "hemorrhage", "hematoma", "visceral_injury", "infection"):
            if row[f"pat_{k}"] == 1:
                return 4, "serious_injury"
        for k in ("sensory_deficit", "pain"):
            if row[f"pat_{k}"] == 1:
                return 3, "temporary_injury"
        if row["n_procedural_categories"] > 0:
            return 2, "procedure_disruption"
        if row["n_malfunction_categories"] > 0:
            return 1, "malfunction_only"
        return 0, "no_event_classified"

    # An empty frame is a legitimate input: the Tier 3 stratum can be empty, and
    # `apply` on no rows returns no columns, so sev[0] would raise rather than
    # produce an empty column. The stage must write an empty, correctly shaped
    # file in that case, not fail.
    if len(d):
        sev = d.apply(severity, axis=1, result_type="expand")
        d["severity_rank"] = sev[0]
        d["severity_label"] = sev[1]
    else:
        d["severity_rank"] = pd.Series(dtype="int64")
        d["severity_label"] = pd.Series(dtype="object")

    # ---------------- composite endpoints ----------------
    d["serious_harm"] = d[[f"pat_{k}" for k in ONT.SERIOUS_HARM_COMPONENTS]].max(axis=1).astype(int)
    d["serious_harm_strict"] = d[[f"pat_{k}" for k in ONT.SERIOUS_HARM_STRICT]].max(axis=1).astype(int)
    d["neurologic_injury"] = d[["pat_neuro_injury_any", "pat_motor_deficit",
                                "pat_sensory_deficit", "pat_spinal_cord_injury"]].max(axis=1).astype(int)
    d["screw_malposition_any"] = d[["proc_screw_malposition", "proc_breach",
                                    "proc_wrong_level"]].max(axis=1).astype(int)
    d["conversion_or_abort"] = d[["proc_conversion_manual", "proc_procedure_aborted"]].max(axis=1).astype(int)

    # ---------------- temporal variables ----------------
    d["year_received"] = d["date_received"].str.slice(0, 4)
    d["month_received"] = d["date_received"].str.slice(0, 6)
    return d


def main():
    print("== p02 apply ontology ==")
    for name, out in ((f"{PREFIX}_EVENT_LEVEL_V1.csv", f"{PREFIX}_ANALYSIS_READY_V1.csv"),
                      (f"{PREFIX}_TIER3_STRATUM_V1.csv", f"{PREFIX}_TIER3_CLASSIFIED_V1.csv")):
        d = load(name)
        print(f"   {name}: {len(d)} rows")
        c = classify(d)
        p = os.path.join(COH, out)
        c.to_csv(p, index=False, encoding="utf-8")
        print(f"   -> {p}  ({len(c)} rows, {len(c.columns)} columns)")
        if "ANALYSIS_READY" in out:
            summarize(c)


def summarize(c):
    print("\n   --- classification summary (primary cohort) ---")
    print(f"   malfunction_present : {dict(c['malfunction_present'].value_counts())}")
    print(f"   injury_present      : {dict(c['injury_present'].value_counts())}")
    print(f"   severity_label      : {dict(c['severity_label'].value_counts())}")
    print(f"   serious_harm        : {int(c['serious_harm'].sum())} / {len(c)}")
    print(f"   technology class    : {dict(c['technology_class_primary'].value_counts())}")
    top = {k: int(c[f'mal_{k}'].sum()) for k in ONT.MALFUNCTION_CATEGORIES}
    print("   top malfunction     :", dict(sorted(top.items(), key=lambda x: -x[1])[:8]))
    topp = {k: int(c[f'proc_{k}'].sum()) for k in ONT.PROCEDURAL_CATEGORIES}
    print("   top procedural      :", dict(sorted(topp.items(), key=lambda x: -x[1])[:8]))
    topa = {k: int(c[f'pat_{k}'].sum()) for k in ONT.PATIENT_CATEGORIES}
    print("   top patient         :", dict(sorted(topa.items(), key=lambda x: -x[1])[:8]))


if __name__ == "__main__":
    main()
