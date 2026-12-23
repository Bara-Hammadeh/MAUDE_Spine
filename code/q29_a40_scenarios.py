"""q29 - protocol Amendment A40, scenario analyses (A40.7). POST HOC and exploratory.

    python -I -B -X utf8 q29_a40_scenarios.py selftest    invented data only; reads no study outcome
    python -I -B -X utf8 q29_a40_scenarios.py record      records this script's SHA-256 before any outcome is read
    python -I -B -X utf8 q29_a40_scenarios.py reproduce   A40-0 only, compared with the published estimates
    python -I -B -X utf8 q29_a40_scenarios.py run         A40-0 gate, then every scenario in one pass

Implements A40.7: (i) counts by class, era and manufacturer group with the changed events; (ii) the
primary table test and logistic model; (iii) the patient and procedural outcome families with
Benjamini-Hochberg within family and the key secondary models under the 50-event rule; (iv) the
malfunction and within-cohort disproportionality families, exploratory; (v) the within-manufacturer
comparison with the qualifying rule reapplied. Contrasts are A versus B and C versus B, with C versus
A from the same model. The platform-clustered intervals that A40.11 (decision F13) requires with each
scenario are computed in the same pass. Nothing else is analysed here; the A40.11 criterion and the
A40.10 counts are read from the outputs by q32.

Every estimator is the frozen one, imported and not edited: p03 (tests, models, disproportionality),
p06 (within-manufacturer contrast), q20 with q19 (platform-clustered intervals). A scenario changes
one thing, the class column of an in-memory copy of the cohort, and drops events its mapping marks
REMOVE. Nothing existing is overwritten; all outputs are new files in 11_ANALYSIS/A40.
"""
from __future__ import annotations
import os, sys, json, math, hashlib, copy, re, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy import stats
from scipy.special import expit
import paths as P
import statlib as S
import ontology as ONT
import p03_analysis as A
import p06_sensitivity as S6
import q19_r1_human_review as H
import q20_r1_computational as Q

OUTDIR = os.path.join(P.ROOT, "11_ANALYSIS", "A40")
MAPPING = os.path.join(P.ROOT, "06_COHORT", "A40", "A40_SCENARIO_MAPPING.csv")
LOCK = os.path.join(OUTDIR, "A40_LOCK.json")
DRAFT = os.path.join(P.ROOT, "19_FINAL_DELIVERABLES", "R1", "A40", "A40_AMENDMENT_DRAFT.md")
RECORD = os.path.join(OUTDIR, "A40_Q29_RECORD.json")
PUB = {"final": os.path.join(P.ROOT, "11_ANALYSIS", "FINAL_ANALYSIS_RESULTS.json"),
       "sens": os.path.join(P.ROOT, "11_ANALYSIS", "SENSITIVITY_ANALYSES.json"),
       "r1": os.path.join(P.ROOT, "11_ANALYSIS", "R1_COMPUTATIONAL_RESULTS.json")}
DATA = os.path.join(P.ROOT, "06_COHORT", "rnps_ANALYSIS_READY_V1.csv")
OUT = {"repro": "A40_REPRODUCTION_CHECK.json", "results": "A40_SCENARIO_RESULTS.json",
       "estimates": "A40_SCENARIO_ESTIMATES.csv", "counts": "A40_SCENARIO_COUNTS_BY_ERA_AND_GROUP.csv",
       "changed": "A40_SCENARIO_CHANGED_EVENTS.csv"}

# The order of the amendment's matrix; each single-reader variant follows its consensus scenario.
SCENARIOS = [("A40_0", "A40-0"), ("A40_1", "A40-1"), ("A40_1b", "A40-1b"),
             ("A40_2", "A40-2"), ("A40_2_reader_A", "A40-2, reader A"), ("A40_2_reader_B", "A40-2, reader B"),
             ("A40_3", "A40-3"),
             ("A40_5", "A40-5"), ("A40_5_reader_A", "A40-5, reader A"), ("A40_5_reader_B", "A40-5, reader B"),
             ("A40_5b", "A40-5b"), ("A40_5b_reader_A", "A40-5b, reader A"), ("A40_5b_reader_B", "A40-5b, reader B"),
             ("A40_6", "A40-6"), ("A40_7", "A40-7"), ("A40_8", "A40-8")]
LABEL = dict(SCENARIOS)
NOT_RUN = {"A40-4": "Not defined and not run. No exact rule with a documentary basis was recorded before the first "
                    "run (A40.7)."}
LETTER = {"A": "A_ROBOTIC", "B": "B_NAVIGATION", "C": "C_INTEGRATED", "D": "D_UNCERTAIN", "E": "E_IMAGING"}
CLS = A.PRIMARY_CLASSES
CONTRASTS = [("A_vs_B", "A_ROBOTIC", "B_NAVIGATION"), ("C_vs_B", "C_INTEGRATED", "B_NAVIGATION"),
             ("C_vs_A", "C_INTEGRATED", "A_ROBOTIC")]
# The outcome families exactly as p03 main() lists them.
PRIMARY = ["serious_harm"]
SECONDARY_PATIENT = ["neurologic_injury", "revision_reoperation", "death", "pat_dural_injury", "pat_csf_leak",
                     "pat_vascular_injury", "pat_infection", "pat_spinal_cord_injury", "pat_motor_deficit"]
SECONDARY_PROC = ["screw_malposition_any", "proc_breach", "proc_breach_medial", "proc_breach_lateral",
                  "proc_wrong_level", "proc_screw_repositioned", "conversion_or_abort", "proc_delay",
                  "proc_repeat_imaging"]
SECONDARY_MAL = [f"mal_{k}" for k in ONT.MALFUNCTION_CATEGORIES]
ALL_OUTCOMES = PRIMARY + SECONDARY_PATIENT + SECONDARY_PROC + SECONDARY_MAL


# ------------------------------------------------------------------ files
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dumps(obj, **kw):
    """p03's JSON convention, so new and published values are normalized the same way."""
    return json.dumps(obj, default=lambda o: None if isinstance(o, float) and not math.isfinite(o)
                      else (int(o) if isinstance(o, np.integer) else bool(o) if isinstance(o, np.bool_) else str(o)),
                      **kw)


def new_file(name):
    path = os.path.join(OUTDIR, name)
    if os.path.exists(path):
        raise SystemExit(f"q29 REFUSED: {path} exists; results are never overwritten (A40.14)")
    return path


def inputs_checked():
    """Hashes of everything read, compared with the A40.14 table and the code lock."""
    text = open(DRAFT, encoding="utf-8").read()
    table = text.split("**Reference checksums (SHA-256) at drafting.**", 1)[1].split("### A40.15", 1)[0]
    listed = {m[0]: m[1] for m in re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", table, re.M)}
    rel = ["06_COHORT/rnps_ANALYSIS_READY_V1.csv", "17_REPRODUCIBILITY/scripts/ontology.py",
           "17_REPRODUCIBILITY/scripts/p03_analysis.py", "17_REPRODUCIBILITY/scripts/p06_sensitivity.py",
           "17_REPRODUCIBILITY/scripts/q19_r1_human_review.py",
           "17_REPRODUCIBILITY/scripts/q20_r1_computational.py", "11_ANALYSIS/FINAL_ANALYSIS_RESULTS.json",
           "11_ANALYSIS/R1_COMPUTATIONAL_RESULTS.json"]
    got = {}
    for r in rel:
        got[r] = sha(os.path.join(P.ROOT, *r.split("/")))
        if listed.get(r) != got[r]:
            raise SystemExit(f"q29 REFUSED: {r} differs from the checksum recorded in A40.14")
    lock = json.load(open(LOCK, encoding="utf-8"))
    for group in ("inputs", "outputs"):
        for path, want in lock[group].items():
            if sha(path) != want:
                raise SystemExit(f"q29 REFUSED: locked file changed: {path}")
    got["06_COHORT/A40/A40_SCENARIO_MAPPING.csv"] = sha(MAPPING)
    for r in ("17_REPRODUCIBILITY/scripts/statlib.py", "17_REPRODUCIBILITY/scripts/p02_apply_nlp.py",
              "11_ANALYSIS/SENSITIVITY_ANALYSES.json"):
        got[r] = sha(os.path.join(P.ROOT, *r.split("/")))
    got["11_ANALYSIS/A40/A40_LOCK.json"] = sha(LOCK)
    return got


def versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "statsmodels": statsmodels.__version__}


def check_record():
    if not os.path.exists(RECORD):
        raise SystemExit("q29 REFUSED: run 'record' first; the script hash precedes any outcome (A40.15)")
    rec = json.load(open(RECORD, encoding="utf-8"))
    if rec["script_sha256"] != sha(os.path.abspath(__file__)):
        raise SystemExit("q29 REFUSED: this script differs from the recorded version")
    now = inputs_checked()
    if now != rec["inputs_sha256"]:
        raise SystemExit("q29 REFUSED: an input differs from the recorded hashes")
    return rec


# ------------------------------------------------------------------ data
def prepare(d):
    """p03 main()'s derived columns, and q20's firm and platform keys for the clustered intervals."""
    d = d.copy()
    d["era"] = d["year"].map(A.era)
    d["source"] = np.where(d["report_source_code"].str.contains("Manufacturer", case=False, na=False),
                           "manufacturer", "other")
    d["_firm"] = Q.firm_group(d["manufacturer"])
    d["_platform"] = d["platform_evidence_json"].map(Q.primary_platform)
    m = d["manufacturer"].str.split(";").str[0].str.strip().str.upper()
    # p06's manufacturer groups for the within-manufacturer comparison (analysis plan 12.0, A38)
    d["_mfr_group"] = np.select(
        [m.str.contains("MEDTRONIC|MAZOR", na=False), m.str.contains("GLOBUS|NUVASIVE", na=False),
         m.str.contains("BRAINLAB", na=False), m.str.contains("STRYKER", na=False),
         m.str.contains("MEDTECH|ZIMMER", na=False)],
        ["Medtronic group", "Globus group", "Brainlab", "Stryker", "Zimmer Biomet group"], default="Other")
    return d


def load_mapping(d):
    m = pd.read_csv(MAPPING, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")
    if d["event_id"].duplicated().any() or m["event_id"].duplicated().any():
        raise SystemExit("q29 REFUSED: event_id is not unique")
    if set(d["event_id"]) != set(m["event_id"]) or len(d) != len(m):
        raise SystemExit("q29 REFUSED: the mapping and the cohort hold different events")
    m = m.set_index("event_id").loc[d["event_id"]]
    for col, other in (("mdr_report_key", "mdr_report_key"), ("reference_class", "technology_class_primary")):
        if not (m[col].to_numpy() == d[other].to_numpy()).all():
            raise SystemExit(f"q29 REFUSED: mapping column {col} disagrees with the cohort")
    if not (m["A40_0"].map(LETTER).to_numpy() == d["technology_class_primary"].to_numpy()).all():
        raise SystemExit("q29 REFUSED: A40_0 is not the reference class")
    m.index = d.index
    return m


def apply_scenario(d, values):
    values = pd.Series(np.asarray(values), index=d.index)
    unknown = sorted(set(values) - set(LETTER) - {"REMOVE"})
    if unknown:
        raise SystemExit(f"q29 REFUSED: unknown scenario values {unknown}")
    keep = values != "REMOVE"
    s = d.loc[keep].copy()
    s["technology_class_primary"] = values[keep].map(LETTER)
    return s


# ------------------------------------------------------------------ contrasts
def lincomb(beta, cov, vec):
    est = float(vec @ beta)
    se = float(np.sqrt(max(vec @ cov @ vec, 0.0)))
    return {"or": float(np.exp(est)), "lci": float(np.exp(est - 1.96 * se)),
            "uci": float(np.exp(est + 1.96 * se)),
            "p": float(2 * (1 - stats.norm.cdf(abs(est / se)))) if se > 0 else None}


def class_contrasts(names, beta, cov, prefix, frame, column, outcome):
    """A vs B, C vs B and C vs A from one fitted model, whatever its reference class."""
    pat = re.compile(re.escape(prefix) + r"\[(\S+) vs (\S+)\]")
    idx, ref = {}, None
    for i, nm in enumerate(names):
        mt = pat.fullmatch(nm)
        if mt:
            idx[mt.group(1)], ref = i, mt.group(2)
    out = {}
    for label, k1, k2 in CONTRASTS:
        n = {k: int((frame[column] == k).sum()) for k in (k1, k2)}
        ev = {k: int(frame.loc[frame[column] == k, outcome].sum()) for k in (k1, k2)}
        rec = {"n_first": n[k1], "n_second": n[k2], "events_first": ev[k1], "events_second": ev[k2]}
        if any(n[k] == 0 or (k != ref and k not in idx) for k in (k1, k2)):
            rec.update({"or": None, "note": "not estimable: a class has no events"})
        else:
            vec = np.zeros(len(beta))
            if k1 != ref:
                vec[idx[k1]] += 1
            if k2 != ref:
                vec[idx[k2]] -= 1
            rec.update(lincomb(beta, cov, vec))
        out[label] = rec
    return out


def model_contrasts(frame, rec):
    """Covariance of a p03 model rebuilt at its own estimate and checked against its standard errors."""
    X, names, y = A.design(frame, rec["outcome"], rec["covariates"])
    if names != rec["terms"] or "estimates" not in rec:
        raise SystemExit(f"q29 FAILED: cannot rebuild the design of {rec['outcome']}")
    beta = np.array([e["beta"] for e in rec["estimates"]])
    se = np.array([e["se"] for e in rec["estimates"]])
    p = expit(np.clip(X @ beta, -35, 35))
    cov = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
    rebuilt = np.sqrt(np.clip(np.diag(cov), 0, None))
    gap = float(np.max(np.abs(rebuilt - se) / np.maximum(se, 1e-12)))
    if gap > 1e-3:
        raise SystemExit(f"q29 FAILED: rebuilt standard errors differ for {rec['outcome']} (relative {gap:.2e})")
    out = class_contrasts(names, beta, cov, "technology_class_primary", frame,
                          "technology_class_primary", rec["outcome"])
    return {"contrasts": out, "max_relative_se_gap": gap}


def clustered(d):
    """q20's platform-clustered primary model, with C versus A from the same sandwich matrix."""
    a = d[d["technology_class_primary"].isin(CLS)].copy()
    a["cls"] = a["technology_class_primary"]
    a["era"] = a["year"].map(H.era)
    a["source"] = a["report_source_code"].map(H.source)
    a["sh"] = a["serious_harm"].astype(int)
    fp = (a["_firm"] + ":" + a["_platform"]).to_numpy()
    rec = Q.fit(a, a["sh"], cluster=fp, keep=True)
    X, names, _ = Q.design(a)
    y = a["sh"].to_numpy(float)
    beta, Ainv = np.asarray(rec["beta"]), np.asarray(rec["vcov"])
    U = X * (y - 1 / (1 + np.exp(-X @ beta)))[:, None]
    cl = pd.Series(fp).astype("category").cat.codes.to_numpy()
    Uc = np.zeros((cl.max() + 1, X.shape[1]))
    np.add.at(Uc, cl, U)
    G = len(Uc)
    V = G / (G - 1) * Ainv @ (Uc.T @ Uc) @ Ainv
    se = np.sqrt(np.diag(V))
    for e, nm, b, s in zip(rec["cluster_robust"]["estimates"], names, beta, se):
        again = (Q.rnd(np.exp(b)), Q.rnd(np.exp(b - 1.96 * s)), Q.rnd(np.exp(b + 1.96 * s)))
        if e["term"] != nm or again != (e["or"], e["lci"], e["uci"]):
            raise SystemExit(f"q29 FAILED: the clustered matrix does not reproduce q20 for {nm}")
    return {"estimator": f"{rec['estimator']}, cluster-robust sandwich by firm and primary platform",
            "firth_triggers": rec["firth_triggers"], "clusters": int(G), "n": int(len(a)),
            "events": int(y.sum()),
            "classes_per_cluster": {k: int(a.loc[a["cls"] == k, ["_firm", "_platform"]].drop_duplicates().shape[0])
                                    for k in CLS},
            "contrasts": class_contrasts(names, beta, V, "cls", a, "cls", "sh"),
            "estimates": rec["cluster_robust"]["estimates"]}


def within_manufacturer(d):
    """p06 S12 with its qualifying rule reapplied to the scenario's classes."""
    out = []
    for grp, sub in d.groupby("_mfr_group"):
        if grp == "Other":
            continue
        present = [c for c in CLS if (sub["technology_class_primary"] == c).sum() >= 10]
        if len(present) < 2:
            continue
        rec = S6.primary_contrast(sub, f"S12_within_{grp.replace(' ', '_')}",
                                  f"Within {grp}, whose portfolio spans {len(present)} technology classes; "
                                  f"holds firm-level reporting practice fixed")
        rec["group"], rec["qualifying_classes"] = grp, present
        out.append(rec)
    chosen = max(out, key=lambda r: r.get("n_events", 0)) if out else None
    for r in out:
        r["designated_key_secondary"] = r is chosen
    return out


def counts(d):
    out = {"events": int(len(d)),
           "class": {k: int(v) for k, v in d["technology_class_primary"].value_counts().items()}}
    for name, col in (("class_by_era", "era"), ("class_by_manufacturer_group", "_mfr_group")):
        t = d.groupby(["technology_class_primary", col]).size()
        out[name] = [{"class": c, col.strip("_"): g, "n": int(n)} for (c, g), n in t.items()]
    return out


def analyse(d):
    """The A40.7 core analyses for one scenario's cohort."""
    A.R["results"].clear()
    A.compare_by_class(d, PRIMARY, "primary")
    A.compare_by_class(d, SECONDARY_PATIENT, "secondary_patient")
    A.compare_by_class(d, SECONDARY_PROC, "secondary_procedural")
    A.compare_by_class(d, SECONDARY_MAL, "secondary_malfunction")
    A.disproportionality(d, ALL_OUTCOMES)
    prim = d[d["technology_class_primary"].isin(CLS)].copy()
    A.logistic(prim, "serious_harm", ["technology_class_primary", "era", "source"], "primary_serious_harm")
    fitted = [{"outcome": "serious_harm", "role": "primary", "n_events": int(prim["serious_harm"].sum())}]
    not_fitted = []
    for oc in SECONDARY_PATIENT + SECONDARY_PROC:
        n_ev = int(prim[oc].sum())
        if n_ev >= A.MIN_MODEL_EVENTS:
            A.logistic(prim, oc, ["technology_class_primary", "era"], oc)
            fitted.append({"outcome": oc, "role": "key secondary", "n_events": n_ev})
        else:
            not_fitted.append({"outcome": oc, "n_events": n_ev,
                               "reason": f"fewer than {A.MIN_MODEL_EVENTS} events"})
    core = copy.deepcopy(A.R["results"])
    core["regression_inventory"] = {
        "rule": (f"logistic model fitted for the primary endpoint and for every key secondary "
                 f"binary outcome with at least {A.MIN_MODEL_EVENTS} events, prespecified in "
                 f"Section 7.0 of the analysis plan"),
        "min_events": A.MIN_MODEL_EVENTS, "fitted": fitted, "not_fitted": not_fitted}
    models = {}
    for key, rec in core.items():
        if key.startswith("model_"):
            models[key[len("model_"):]] = model_contrasts(prim, rec)
    return {"counts": counts(d), "core": core, "model_contrasts": models, "clustered": clustered(d),
            "within_manufacturer": within_manufacturer(d)}


# ------------------------------------------------------------------ reproduction gate (A40.15)
def compare(new, old, path, bad, seen, tol=0.0005):
    if isinstance(old, dict):
        if not isinstance(new, dict) or set(new) != set(old):
            bad.append((path, "keys differ", sorted(set(old) ^ set(new if isinstance(new, dict) else {}))))
            return
        for k in old:
            compare(new[k], old[k], f"{path}/{k}", bad, seen, tol)
    elif isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            bad.append((path, "length differs", None))
            return
        for i, (x, y) in enumerate(zip(new, old)):
            compare(x, y, f"{path}[{i}]", bad, seen, tol)
    elif isinstance(old, (int, float)) and not isinstance(old, bool):
        if not isinstance(new, (int, float)) or isinstance(new, bool):
            bad.append((path, new, old))
            return
        if math.isnan(old) or math.isinf(old):
            if not (new == old or (math.isnan(old) and math.isnan(new))):
                bad.append((path, new, old))
            return
        seen["numbers"] += 1
        gap = abs(new - old)
        seen["max_abs_difference"] = max(seen["max_abs_difference"], gap)
        if not gap <= tol:
            bad.append((path, new, old))
    elif new != old:
        bad.append((path, new, old))


def reproduction(a0):
    """A40-0 against the published estimates: FINAL_ANALYSIS_RESULTS.json to three decimals, and
    also the published within-manufacturer contrasts and clustered intervals."""
    final = json.load(open(PUB["final"], encoding="utf-8"))["results"]
    core = json.loads(dumps(a0["core"]))
    keys = [k for k in final if k.startswith(("comparison_", "model_"))] + ["disproportionality_class",
                                                                           "regression_inventory"]
    bad, seen = [], {"numbers": 0, "max_abs_difference": 0.0}
    extra = sorted(k for k in core if k not in keys)
    if extra:
        bad.append(("core", "keys not published", extra))
    for k in keys:
        if k not in core:
            bad.append((k, "missing", None))
            continue
        compare(core[k], final[k], k, bad, seen)
    sections = {"FINAL_ANALYSIS_RESULTS": {"keys_compared": len(keys), **seen, "mismatches": len(bad)}}
    n_final = len(bad)

    sens = {r["analysis"]: r for r in json.load(open(PUB["sens"], encoding="utf-8"))["analyses"]
            if r["analysis"].startswith("S12_")}
    mine = {r["analysis"]: r for r in json.loads(dumps(a0["within_manufacturer"]))}
    seen2 = {"numbers": 0, "max_abs_difference": 0.0}
    if set(sens) != set(mine):
        bad.append(("S12", sorted(mine), sorted(sens)))
    for k in set(sens) & set(mine):
        compare({x: mine[k][x] for x in sens[k] if x != "designation_rule" and x in mine[k]},
                {x: v for x, v in sens[k].items() if x != "designation_rule"}, k, bad, seen2)
    sections["within_manufacturer"] = {"groups": sorted(sens), **seen2, "mismatches": len(bad) - n_final}
    n_sens = len(bad)

    r1 = json.load(open(PUB["r1"], encoding="utf-8"))["manufacturer"]["platform_cluster_robust"]
    seen3 = {"numbers": 0, "max_abs_difference": 0.0}
    got = json.loads(dumps(a0["clustered"]))
    compare({k: got[k] for k in ("clusters", "estimates", "classes_per_cluster")},
            {k: r1[k] for k in ("clusters", "estimates", "classes_per_cluster")}, "clustered", bad, seen3)
    sections["platform_clustered"] = {**seen3, "mismatches": len(bad) - n_sens}
    return {"tolerance": 0.0005, "passed": not bad, "sections": sections,
            "mismatches": [list(map(str, b)) for b in bad[:100]]}


# ------------------------------------------------------------------ flat tables
def estimate_rows(key, res):
    """Every estimate of one scenario as flat rows."""
    base = {"scenario": LABEL.get(key, key)}
    rows = []

    def add(analysis, outcome, contrast, **kw):
        rows.append({**base, "analysis": analysis, "outcome": outcome, "contrast": contrast, **kw})

    fitted = {f["outcome"]: f for f in res["core"]["regression_inventory"]["fitted"]}
    for name, mc in res["model_contrasts"].items():
        rec = res["core"]["model_" + name]
        for label, c in mc["contrasts"].items():
            add("adjusted model", rec["outcome"], label, estimator=rec["estimator"], n=rec["n"],
                events=rec["n_events"], role=fitted[rec["outcome"]]["role"],
                firth_triggers="; ".join(rec["firth_triggers"]), **c)
    cr = res["clustered"]
    for label, c in cr["contrasts"].items():
        add("platform-clustered model", "serious_harm", label, estimator=cr["estimator"], n=cr["n"],
            events=cr["events"], clusters=cr["clusters"], **c)
    for fam in ("primary", "secondary_patient", "secondary_procedural", "secondary_malfunction"):
        for r in res["core"]["comparison_" + fam]:
            add("class comparison, " + fam, r["outcome"], "A, B, C", **{k: v for k, v in r.items() if k != "outcome"})
    for r in res["core"]["disproportionality_class"]:
        if "ror" not in r:
            add("disproportionality", r["outcome"], r["class"] + " vs rest", note=r.get("skipped"))
            continue
        add("disproportionality", r["outcome"], r["class"] + " vs rest", n_first=r["n_class"],
            n_second=r["n_other"], events_first=r["a"], events_second=r["c"], p=r["fisher_p"],
            p_adjusted_BH=r["p_adjusted_BH"], lci=r["ror_lci"], uci=r["ror_uci"],
            descriptive_only=r["descriptive_only"], **{"or": r["ror"]})
    for g in res["within_manufacturer"]:
        for k in CLS:
            if k not in g["pairwise"]:
                continue
            c = g["pairwise"][k]
            add("within manufacturer, " + g["group"], "serious_harm", k + " vs rest", n_first=c["n_class"],
                n_second=c["n_other"], events_first=c["a"], events_second=c["c"], p=c["fisher_p"],
                lci=c["ror_lci"], uci=c["ror_uci"], designated=g["designated_key_secondary"],
                test=g.get("test"), test_p=g.get("p"), pct_class=c["pct_class"], pct_other=c["pct_other"],
                **{"or": c["ror"]})
    return rows


def finite(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


# ------------------------------------------------------------------ commands
def cmd_record():
    inp = inputs_checked()
    path = new_file(os.path.basename(RECORD))
    rec = {"script": os.path.basename(__file__), "script_sha256": sha(os.path.abspath(__file__)),
           "recorded": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "versions": versions(), "inputs_sha256": inp}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
    print("recorded", rec["script_sha256"], rec["recorded"])


def study():
    d = prepare(A.load())
    return d, load_mapping(d)


def cmd_reproduce():
    check_record()
    path = new_file(OUT["repro"])
    d, m = study()
    check = reproduction(analyse(apply_scenario(d, m["A40_0"])))
    check["script_sha256"] = sha(os.path.abspath(__file__))
    check["run"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps(check, indent=1))
    print(json.dumps(check["sections"], indent=1))
    for b in check["mismatches"][:20]:
        print("  mismatch:", b)
    print("A40-0 reproduction", "PASSED" if check["passed"] else "FAILED")
    if not check["passed"]:
        raise SystemExit(2)


def cmd_run():
    rec = check_record()
    first = os.path.join(OUTDIR, OUT["repro"])
    if not os.path.exists(first):
        raise SystemExit("q29 REFUSED: A40-0 is run first; run 'reproduce' (A40.15)")
    prior = json.load(open(first, encoding="utf-8"))
    if not prior["passed"] or prior["script_sha256"] != rec["script_sha256"]:
        raise SystemExit("q29 REFUSED: the A40-0 reproduction did not pass with this script version")
    paths = {k: new_file(v) for k, v in OUT.items() if k != "repro"}
    d, m = study()
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    results = {"A40_0": analyse(apply_scenario(d, m["A40_0"]))}
    gate = reproduction(results["A40_0"])
    if not gate["passed"]:
        for b in gate["mismatches"][:20]:
            print("  mismatch:", b)
        raise SystemExit("q29 STOPPED: A40-0 does not reproduce the published estimates (A40.15)")
    print("A40-0 reproduces the published estimates; running the scenarios", flush=True)
    changed, counted = [], []
    for key, label in SCENARIOS:
        s = apply_scenario(d, m[key])
        if key != "A40_0":
            results[key] = analyse(s)
        diff = m[key] != m["A40_0"]
        results[key]["counts"]["changed_from_reference"] = int(diff.sum())
        results[key]["counts"]["removed"] = int((m[key] == "REMOVE").sum())
        for i in np.flatnonzero(diff.to_numpy()):
            changed.append({"scenario": label, "event_id": d["event_id"].iat[i],
                            "mdr_report_key": d["mdr_report_key"].iat[i],
                            "reference_class": d["technology_class_primary"].iat[i],
                            "scenario_class": LETTER.get(m[key].iat[i], m[key].iat[i])})
        t = s.groupby(["technology_class_primary", "era", "_mfr_group"]).size()
        counted += [{"scenario": label, "class": c, "era": e, "manufacturer_group": g, "n": int(n)}
                    for (c, e, g), n in t.items()]
        c = results[key]["counts"]["class"]
        print(f"   {label:18s} events {len(s):5d}  A {c.get('A_ROBOTIC', 0):4d}  B {c.get('B_NAVIGATION', 0):5d}"
              f"  C {c.get('C_INTEGRATED', 0):4d}", flush=True)
    rows = [r for key, _ in SCENARIOS for r in estimate_rows(key, results[key])]
    out = {"amendment": "A40", "label": "post hoc, exploratory scenarios; estimates under a stated classification",
           "script_sha256": rec["script_sha256"], "script_recorded": rec["recorded"], "started": started,
           "finished": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "versions": versions(),
           "reproduction_of_A40_0": gate, "scenarios_not_run": NOT_RUN,
           "scenarios": {LABEL[k]: results[k] for k, _ in SCENARIOS}}
    with open(paths["results"], "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps(out, indent=1))
    pd.DataFrame(rows).to_csv(paths["estimates"], index=False, encoding="utf-8")
    pd.DataFrame(counted).to_csv(paths["counts"], index=False, encoding="utf-8")
    pd.DataFrame(changed).to_csv(paths["changed"], index=False, encoding="utf-8")
    for p in paths.values():
        print(sha(p), os.path.basename(p))


# ------------------------------------------------------------------ self test on invented data
def invented(n=1600, seed=7):
    rng = np.random.default_rng(seed)
    cls = rng.choice(list(LETTER.values()), n, p=[0.2, 0.5, 0.12, 0.13, 0.05])
    firm = {"A_ROBOTIC": ["MEDTRONIC NAVIGATION", "MEDTECH SAS", "GLOBUS MEDICAL"],
            "B_NAVIGATION": ["MEDTRONIC NAVIGATION", "GLOBUS MEDICAL", "BRAINLAB AG", "STRYKER", "ACME"],
            "C_INTEGRATED": ["GLOBUS MEDICAL", "MEDTRONIC NAVIGATION"],
            "D_UNCERTAIN": ["ACME"], "E_IMAGING": ["ACME", "MEDTRONIC NAVIGATION"]}
    mfr = [str(rng.choice(firm[c])) for c in cls]
    plat = [json.dumps([{"class": c, "platform": f"P{int(rng.integers(0, 4))}_{c[0]}"}]) for c in cls]
    d = pd.DataFrame({"event_id": [f"E{i:05d}" for i in range(n)], "mdr_report_key": [str(10 ** 6 + i) for i in range(n)],
                      "technology_class_primary": cls, "manufacturer": mfr, "platform_evidence_json": plat,
                      "year": rng.choice([2010, 2015, 2020, 2024], n, p=[0.1, 0.2, 0.3, 0.4]),
                      "report_source_code": rng.choice(["Manufacturer report", "User facility"], n, p=[0.9, 0.1])})
    for j, oc in enumerate(ALL_OUTCOMES):
        base = [0.25, 0.1, 0.03, 0.005][j % 4]
        pr = base * np.where(cls == "A_ROBOTIC", 1.6, np.where(cls == "C_INTEGRATED", 1.9, 1.0))
        d[oc] = (rng.random(n) < pr).astype(int)
    return d


def cmd_selftest():
    import statsmodels.api as sm
    results = []

    def check(name, ok):
        results.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name)

    d = prepare(invented())
    res = analyse(d)
    prim = d[d["technology_class_primary"].isin(CLS)]
    rec = res["core"]["model_primary_serious_harm"]
    mc = res["model_contrasts"]["primary_serious_harm"]["contrasts"]
    term = {e["term"]: e for e in rec["estimates"]}["technology_class_primary[A_ROBOTIC vs B_NAVIGATION]"]
    check("A versus B equals the model's own term",
          abs(mc["A_vs_B"]["or"] - term["odds_ratio"]) < 1e-9 and abs(mc["A_vs_B"]["lci"] - term["or_lci"]) < 1e-6)
    # the same model written with robotic-assisted as the reference gives C versus A directly
    X = np.column_stack([np.ones(len(prim)),
                         (prim["technology_class_primary"] == "B_NAVIGATION").astype(float),
                         (prim["technology_class_primary"] == "C_INTEGRATED").astype(float)]
                        + [(prim["era"] == v).astype(float) for v in sorted(prim["era"].unique())[1:]]
                        + [(prim["source"] == "other").astype(float)])
    direct = sm.Logit(prim["serious_harm"].to_numpy(), X).fit(disp=0)
    check("C versus A equals the refit with A as reference (estimate and interval)",
          rec["estimator"] == "maximum likelihood"
          and abs(mc["C_vs_A"]["or"] / np.exp(direct.params[2]) - 1) < 1e-5
          and abs(mc["C_vs_A"]["lci"] / np.exp(direct.params[2] - 1.96 * direct.bse[2]) - 1) < 1e-5)
    # clustered sandwich: C versus A against the same sandwich on the reparameterized design
    a = prim.copy()
    fp = (a["_firm"] + ":" + a["_platform"]).to_numpy()
    Xc = np.column_stack([np.ones(len(a)),
                          (a["technology_class_primary"] == "B_NAVIGATION").astype(float),
                          (a["technology_class_primary"] == "C_INTEGRATED").astype(float)]
                         + [(a["era"] == v).astype(float) for v in ("2018_2022", "2012_2017", "pre2012")]
                         + [(a["source"] == "other").astype(float)])
    y = a["serious_harm"].to_numpy(float)
    b, _ = H._fit(Xc, y, np.ones(len(y)), False)
    p = expit(Xc @ b)
    Ai = np.linalg.pinv(Xc.T @ (Xc * (p * (1 - p))[:, None]))
    Uc = pd.DataFrame(Xc * (y - p)[:, None]).groupby(fp).sum().to_numpy()
    G = len(Uc)
    V = G / (G - 1) * Ai @ (Uc.T @ Uc) @ Ai
    cc = res["clustered"]["contrasts"]["C_vs_A"]
    check("clustered C versus A equals the reparameterized sandwich",
          abs(cc["or"] / np.exp(b[2]) - 1) < 1e-5 and abs(cc["uci"] / np.exp(b[2] + 1.96 * np.sqrt(V[2, 2])) - 1) < 1e-5)
    check("secondary models follow the 50-event rule",
          all((f["n_events"] >= 50) == ("model_" + f["outcome"] in res["core"])
              for f in res["core"]["regression_inventory"]["fitted"][1:]
              + res["core"]["regression_inventory"]["not_fitted"]))
    check("within-manufacturer rule: at least two classes of ten or more, and never the residual group",
          all(len(g["qualifying_classes"]) >= 2 and g["group"] != "Other" for g in res["within_manufacturer"])
          and {g["group"] for g in res["within_manufacturer"]} >= {"Medtronic group", "Globus group"}
          and "Brainlab" not in {g["group"] for g in res["within_manufacturer"]})

    # a small robotic class with no events: Firth, and contrasts rebuilt on the penalized fit
    vals = d["technology_class_primary"].map({v: k for k, v in LETTER.items()})
    ia = np.flatnonzero((d["technology_class_primary"] == "A_ROBOTIC").to_numpy()
                        & (d["serious_harm"] == 0).to_numpy())
    small = vals.copy()
    small[d["technology_class_primary"] == "A_ROBOTIC"] = "REMOVE"
    small.iloc[ia[:4]] = "A"
    r2 = analyse(apply_scenario(d, small))
    m2 = r2["core"]["model_primary_serious_harm"]
    c2 = r2["model_contrasts"]["primary_serious_harm"]["contrasts"]
    check("a class of four events without the outcome is fitted by Firth and still estimated",
          m2["estimator"] == "Firth penalized" and c2["A_vs_B"]["n_first"] == 4 and finite(c2["A_vs_B"]["or"])
          and finite(c2["C_vs_A"]["uci"]))
    check("REMOVE drops events", r2["counts"]["events"] == len(d) - int((small == "REMOVE").sum()))
    none = vals.copy()
    none[d["technology_class_primary"] == "A_ROBOTIC"] = "REMOVE"
    r3 = analyse(apply_scenario(d, none))
    c3 = r3["model_contrasts"]["primary_serious_harm"]["contrasts"]
    check("an empty class gives 'not estimable' and the others remain",
          c3["A_vs_B"]["or"] is None and c3["C_vs_A"]["or"] is None and finite(c3["C_vs_B"]["or"])
          and r3["clustered"]["contrasts"]["A_vs_B"]["or"] is None
          and finite(r3["clustered"]["contrasts"]["C_vs_B"]["or"]))
    # reference class not navigation: contrasts still read the right way round
    swap = vals.copy()
    swap[(d["technology_class_primary"] == "B_NAVIGATION") & (np.arange(len(d)) % 10 != 0)] = "C"
    s4 = apply_scenario(d, swap)
    r4 = analyse(s4)
    m4 = r4["model_contrasts"]["primary_serious_harm"]["contrasts"]["C_vs_B"]
    t4 = r4["core"]["model_primary_serious_harm"]["terms"]
    est = {e["term"]: e for e in r4["core"]["model_primary_serious_harm"]["estimates"]}
    key = "technology_class_primary[B_NAVIGATION vs C_INTEGRATED]"
    check("when another class is the model reference, C versus B is the inverse of the printed term",
          key in t4 and abs(m4["or"] * est[key]["odds_ratio"] - 1) < 1e-9)
    check("every flat row builds", len(estimate_rows("A40_0", res)) > 150
          and len(estimate_rows("A40_5b", r3)) > 100)
    # the reproduction comparer
    bad, seen = [], {"numbers": 0, "max_abs_difference": 0.0}
    compare({"x": [1.0004, "a", float("nan")]}, {"x": [1.0, "a", float("nan")]}, "t", bad, seen)
    ok1 = not bad
    compare({"x": [1.001]}, {"x": [1.0]}, "t", bad, seen)
    compare({"x": 1}, {"y": 1}, "t", bad, seen)
    check("comparer accepts 0.0004, refuses 0.001 and different keys", ok1 and len(bad) == 2)
    check("sixteen scenario columns, each once", len(SCENARIOS) == 16 == len({k for k, _ in SCENARIOS}))
    json.loads(dumps(res))
    check("results serialise", True)
    print(f"{sum(results)} of {len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    cmds = {"selftest": cmd_selftest, "record": cmd_record, "reproduce": cmd_reproduce, "run": cmd_run}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]]()
