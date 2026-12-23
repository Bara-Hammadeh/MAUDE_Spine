"""q15 - robustness of the headline contrasts to what the false-high-result audit found.

Amendment A38. Section 13.0 of the analysis plan has every reporting spike,
near-identical narrative cluster and surprisingly large effect reviewed by hand
before a result is accepted. The review (16_AUDIT/MANUAL_REVIEW_FALSE_HIGH_RESULTS.md)
found the flagged events genuine but identified three things that could move an
estimate: retrospective batch filings, reports filed once per device for one
occurrence, and procedural flags set by manufacturer boilerplate. This stage
re-estimates the headline contrasts with each removed, using the primary
analysis's own model code, so the estimates differ from Table 7 only by the
events or flags removed.

Every scenario here is POST HOC and is reported as a robustness check, never in
place of a prespecified estimate.

    python q15_false_high_robustness.py
"""
from __future__ import annotations
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats

import paths as P
import ontology as ONT
import p01_build_cohort as B
import p02_apply_nlp as N
import p03_analysis as A

COMPARED = ["A_ROBOTIC", "B_NAVIGATION", "C_INTEGRATED"]
SPIKE_MIN_N = 10            # the spikes the review read in full
BATCH_MIN_N = 5             # a firm-month this size ...
BATCH_MIN_LAG_DAYS = 365    # ... whose median event-to-receipt lag exceeds a year
CAPA_PHRASE = "RETROSPECTIVE REVIEW THROUGH CAPA"
MODELS = [("serious_harm", ["technology_class_primary", "era", "source"]),
          ("conversion_or_abort", ["technology_class_primary", "era"]),
          ("screw_malposition_any", ["technology_class_primary", "era"]),
          ("proc_breach_medial", ["technology_class_primary", "era"])]


def lag_days(d):
    def d8(s):
        s = str(s)[:8]
        return pd.Timestamp(s) if len(s) == 8 and s.isdigit() else pd.NaT
    return (pd.to_datetime(d["date_received"].map(d8))
            - pd.to_datetime(d["date_of_event"].map(d8))).dt.days


def retrospective_batches(d):
    """Firm-months of retrospective filing: at least BATCH_MIN_N events whose median
    lag from event to receipt exceeds a year, plus any report that says it was
    filed through a retrospective corrective-action review. The spike rule cannot
    see these when the months before them were empty, because a trailing median
    of zero has no multiple."""
    g = d.groupby(["mfr", "month"])["lag"].agg(["size", "median"])
    mm = set(g[(g["size"] >= BATCH_MIN_N) & (g["median"] > BATCH_MIN_LAG_DAYS)].index)
    txt = (d["event_text"] + " " + d["manufacturer_narrative"]).str.upper()
    flag = [(m, mo) in mm for m, mo in zip(d["mfr"], d["month"])]
    return pd.Series(flag, index=d.index) | txt.str.contains(CAPA_PHRASE, regex=False), sorted(mm)


def cluster_duplicates(d, clusters):
    """Every member of each audited near-identical cluster except its lowest key.
    The audit file lists up to ten keys per cluster, so the members are found
    again with the audit's own rule."""
    def toks(t):
        return set(w for w in re.sub(r"[^A-Z0-9 ]+", " ", str(t).upper()).split() if len(w) > 2)
    drop = set()
    for c in clusters:
        blk = d[(d["mfr"] == c["manufacturer"]) & (d["platforms"] == c["platform"])]
        tk = {k: toks(t) for k, t in zip(blk["mdr_report_key"], blk["event_text"])}
        seed = tk.get(c["keys"][0], set())
        members = [k for k, t in tk.items() if t and seed
                   and len(seed & t) / len(seed | t) >= 0.95]
        members = sorted(set(members) | set(c["keys"]), key=int)
        drop.update(members[1:])
    return drop


def contrast(s, label, note):
    tab = pd.crosstab(s["technology_class_primary"], s["serious_harm"]).reindex(
        index=COMPARED, columns=[0, 1], fill_value=0)
    chi2, p, _, exp = stats.chi2_contingency(tab.values, correction=False)
    out = {"scenario": label, "note": note, "n_events": int(len(s)),
           "serious_harm": {c: {"n": int(tab.loc[c, 1]), "N": int(tab.loc[c].sum())}
                            for c in COMPARED},
           "chi2": float(chi2), "p": float(p), "min_expected": float(exp.min()), "models": {}}
    for oc, cov in MODELS:
        rec = A.logistic(s, oc, cov, f"_q15_{label}_{oc}")
        terms = {e["term"]: e for e in rec.get("estimates", [])}
        out["models"][oc] = {
            "n_events": rec["n_events"], "estimator": rec.get("estimator"),
            **{k: {"or": terms[t]["odds_ratio"], "lci": terms[t]["or_lci"],
                   "uci": terms[t]["or_uci"]}
               for k, t in (("A_vs_B", "technology_class_primary[A_ROBOTIC vs B_NAVIGATION]"),
                            ("C_vs_B", "technology_class_primary[C_INTEGRATED vs B_NAVIGATION]"))
               if t in terms}}
    return out


def main():
    d = A.load()
    d["era"] = d["year"].map(A.era)
    d["source"] = np.where(d["report_source_code"].str.contains("Manufacturer", case=False,
                                                                 na=False), "manufacturer", "other")
    d["mfr"] = d["manufacturer"].map(lambda s: B.mfr_entity(str(s).split(";")[0]))
    d["month"] = d["date_received"].str.slice(0, 6)
    d["lag"] = lag_days(d)
    aud = json.load(open(os.path.join(P.AUDIT(), "FALSE_HIGH_RESULT_AUDIT.json"), encoding="utf-8"))

    spike_mm = {(s["manufacturer"], s["month"]) for s in aud["reporting_spikes"]
                if s["n"] >= SPIKE_MIN_N}
    in_spike = pd.Series([(m, mo) in spike_mm for m, mo in zip(d["mfr"], d["month"])],
                         index=d.index)
    dup = d["mdr_report_key"].isin(cluster_duplicates(d, aud["near_identical_clusters"]))
    retro, retro_mm = retrospective_batches(d)

    # procedural flags read from the event description alone: the manufacturer
    # narrative carries risk-disclosure wording ("can lead to the misplacement of
    # screws") that the frozen guard does not always catch
    ev = d["event_text"].map(N.up)
    fl = [ONT.procedural_flags(t) for t in ev]
    has = lambda f, ks: int(any(k in f for k in ks))
    d_ev = d.copy()
    d_ev["screw_malposition_any"] = [has(f, ("screw_malposition", "breach", "wrong_level"))
                                     for f in fl]
    d_ev["conversion_or_abort"] = [has(f, ("conversion_manual", "procedure_aborted")) for f in fl]
    d_ev["proc_breach_medial"] = [has(f, ("breach_medial",)) for f in fl]

    cmp_ = d["technology_class_primary"].isin(COMPARED)
    scen = [
        ("a_as_published", d[cmp_], "The primary analysis, unchanged"),
        ("b_spikes_removed", d[cmp_ & ~in_spike],
         f"Events in flagged spike months with at least {SPIKE_MIN_N} events removed"),
        ("c_clusters_collapsed", d[cmp_ & ~dup],
         "Each near-identical narrative cluster collapsed to one event"),
        ("d_spikes_and_clusters", d[cmp_ & ~in_spike & ~dup], "b and c together"),
        ("e_all_retrospective_batches", d[cmp_ & ~retro & ~dup],
         "Every retrospective batch filing removed and clusters collapsed"),
        ("f_event_description_flags", d_ev[cmp_],
         "Procedural outcomes read from the event description alone"),
        ("g_event_description_flags_no_batches", d_ev[cmp_ & ~retro & ~dup],
         "f with every retrospective batch removed and clusters collapsed"),
    ]
    out = {"amendment": "A38",
           "label": "POST HOC robustness checks prompted by the Section 13.0 manual review; "
                    "never in place of a prespecified estimate",
           "retrospective_batch_rule": f"firm-month with at least {BATCH_MIN_N} events and median "
                                       f"event-to-receipt lag above {BATCH_MIN_LAG_DAYS} days, or "
                                       f"text stating '{CAPA_PHRASE.lower()}'",
           "retrospective_batch_months": [f"{m} {mo}" for m, mo in retro_mm],
           "n_removed_in_compared_classes": {
               "spikes": int((cmp_ & in_spike).sum()), "cluster_duplicates": int((cmp_ & dup).sum()),
               "retrospective_batches": int((cmp_ & retro).sum()),
               "retrospective_by_class": d[cmp_ & retro]["technology_class_primary"]
               .value_counts().to_dict()},
           "scenarios": [contrast(s, k, note) for k, s, note in scen]}
    path = os.path.join(P.AUDIT(), "FALSE_HIGH_ROBUSTNESS.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    for r in out["scenarios"]:
        sh = r["serious_harm"]
        pct = " / ".join(f'{100 * sh[c]["n"] / sh[c]["N"]:.1f}' for c in COMPARED)
        m = r["models"]
        print(f'{r["scenario"]:<40} n={r["n_events"]:5}  SH% A/B/C {pct}  '
              f'SH A {m["serious_harm"]["A_vs_B"]["or"]:.2f} C {m["serious_harm"]["C_vs_B"]["or"]:.2f}  '
              f'conv A {m["conversion_or_abort"]["A_vs_B"]["or"]:.2f} '
              f'malp C {m["screw_malposition_any"]["C_vs_B"]["or"]:.2f}')
    print(f"removed: {out['n_removed_in_compared_classes']}")
    print(f"retrospective batch months: {out['retrospective_batch_months']}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
