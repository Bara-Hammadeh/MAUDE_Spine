"""p01 - device resolution, procedure classification, exclusion coding, event linkage.

Reads ONLY the frozen retrieval output. Writes report-level and event-level
datasets to 06_COHORT. Never writes to 05_RAW_DATA.

Every decision this script makes is recorded as a column, with the text span that
drove it, so a reviewer can check any single row without rerunning anything.
"""
from __future__ import annotations
import bisect, datetime as dt, json, os, re, sys, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import paths as P
import ontology as ONT

RAW = P.RAW()
OUT = P.COHORT()
PREFIX = "rnps"

MISSING = {"", "NA", "N/A", "NAN", "NONE", "UNK", "UNKNOWN", "NOT REPORTED", "NOT_REPORTED"}


def fail(msg):
    raise SystemExit(f"p01 FAILED: {msg}")


# ----------------------------------------------------------------- load
def load_normalized() -> pd.DataFrame:
    path = os.path.join(RAW, f"{PREFIX}_normalized.csv")
    if not os.path.exists(path):
        fail(f"missing {path}; run the retrieval first")
    d = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False,
                    low_memory=False)
    need = ["mdr_report_key", "event_type", "date_received", "brand_name",
            "generic_name", "manufacturer", "product_code", "event_text",
            "manufacturer_narrative"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        fail(f"normalized CSV is missing expected columns: {missing}")
    return d


def up(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).upper().strip()


# ----------------------------------------------------------------- device layer
def device_fields(row) -> str:
    """Structured device identification text. A token here IS a device name."""
    return up(" | ".join([row.get("brand_name", ""), row.get("generic_name", ""),
                          row.get("manufacturer", ""), row.get("model_number", ""),
                          row.get("catalog_number", ""), row.get("device_name_openfda", "")]))


def event_narrative(row) -> str:
    """Event description only. Manufacturer boilerplate is kept out on purpose."""
    return up(row.get("event_text", ""))


def full_text(row) -> str:
    return up(row.get("event_text", "") + " \n " + row.get("manufacturer_narrative", ""))


def resolve_platforms(dev: str, narr: str, mfg_narr: str):
    """Every platform the report identifies, with where the evidence came from.

    A structured device field outranks narrative text: openFDA over-matches in
    prose, and an ambiguous token in prose is usually the ordinary word.
    """
    hits = []
    for key, cls, pattern, needs_corr, disq in ONT.PLATFORM_PATTERNS:
        pat = re.compile(pattern)
        for source, text in (("device_field", dev), ("narrative", narr),
                             ("mfr_narrative", mfg_narr)):
            m = pat.search(text)
            if not m:
                continue
            if disq and re.search(disq, text):
                continue
            if needs_corr and not ONT.PLATFORM_CORROBORATION.search(text):
                continue
            hits.append({"platform": key, "class": cls, "evidence_source": source,
                         "span": m.group(0)})
            break
    # A specific generation supersedes its own unspecified parent.
    keys = {h["platform"] for h in hits}
    for specific, parent in (("MAZOR_X_STEALTH", "MAZOR_X"), ("MAZOR_X", "MAZOR_UNSPEC"),
                             ("MAZOR_X_STEALTH", "MAZOR_UNSPEC"),
                             ("MAZOR_RENAISSANCE", "MAZOR_UNSPEC"),
                             ("MAZOR_SPINEASSIST", "MAZOR_UNSPEC"),
                             ("ROSA_SPINE", "ROSA_UNSPEC")):
        if specific in keys and parent in keys:
            hits = [h for h in hits if h["platform"] != parent]
            keys.discard(parent)
    # A named platform supersedes the generic stereotaxic catch-all.
    if len(keys) > 1 and "GENERIC_NAV" in keys:
        hits = [h for h in hits if h["platform"] != "GENERIC_NAV"]
    return hits


def excluded_technologies(dev: str, narr: str):
    out = []
    for name, pat in ONT.EXCLUDED_TECHNOLOGY.items():
        md = pat.search(dev)
        m = md or pat.search(narr)
        if m:
            out.append({"technology": name, "span": m.group(0),
                        "evidence_source": "device_field" if md else "narrative"})
    return out


def n_specific_in_device_field(hits) -> int:
    """Universe platforms evidenced by a STRUCTURED device field.

    The device under report is the one the structured fields name. A platform
    mentioned only in prose may be background: a surgical history that happens to
    record which navigation system was used years earlier does not make the
    report a navigation report.
    """
    return sum(1 for h in hits
               if h["evidence_source"] == "device_field" and h["platform"] != "GENERIC_NAV")


CLASS_PRIORITY = ["C_INTEGRATED", "A_ROBOTIC", "B_NAVIGATION", "E_IMAGING", "D_UNCERTAIN"]


def primary_class(hits):
    """Prespecified hierarchy C > A > B > E > D (device protocol, Section 2.0)."""
    present = {h["class"] for h in hits}
    for c in CLASS_PRIORITY:
        if c in present:
            return c
    return ""


# ----------------------------------------------------------------- procedure layer
LEVEL = ONT.VERTEBRAL_LEVEL
T1 = ONT.TIER1
T2S = ONT.TIER2_SCREW
T2P = ONT.TIER2_SPINE_PROCEDURE
T4 = ONT.TIER4_EXCLUSIONARY


def pedicle_tier(dev: str, narr: str, mfg: str):
    """Tier 1 to 4 with the exact span that decided it.

    The manufacturer narrative can CORROBORATE but never ESTABLISH a tier on its
    own, because it carries templated risk language. A tier reached only in the
    manufacturer narrative is recorded and downgraded one step.
    """
    combined = narr + " \n " + dev

    m = T1.search(combined)
    if m:
        return 1, m.group(0), "event_or_device"
    m4 = T4.search(combined)

    # Tier 2 evidence is read from the EVENT NARRATIVE only. Device fields carry
    # model names and catalog numbers that imitate vertebral levels, which is how
    # "StealthStation S7 System" came to be read as a sacral level.
    lvl = LEVEL.search(narr)
    scr = T2S.search(narr)
    proc = T2P.search(narr)

    def independent(a, b):
        """The two halves must be different evidence, not one phrase counted twice."""
        return not (a.start() < b.end() and b.start() < a.end())

    if lvl and scr and independent(lvl, scr):
        if m4 and not re.search(r"PEDICLE", combined):
            return 4, m4.group(0), "event_or_device"
        return 2, f"{lvl.group(0)} + {scr.group(0)}", "event_or_device"
    if proc and scr and independent(proc, scr):
        if m4 and not re.search(r"PEDICLE", combined):
            return 4, m4.group(0), "event_or_device"
        return 2, f"{proc.group(0)} + {scr.group(0)}", "event_or_device"

    # manufacturer narrative: corroborating only, one step down
    m = T1.search(mfg)
    if m:
        return 2, m.group(0), "mfr_narrative_only"
    lvl_m, scr_m = LEVEL.search(mfg), T2S.search(mfg)
    if lvl_m and scr_m:
        return 3, f"{lvl_m.group(0)} + {scr_m.group(0)}", "mfr_narrative_only"

    if m4:
        return 4, m4.group(0), "event_or_device"

    spine = re.search(r"\bSPIN(?:E|AL)\b|VERTEBR|LUMBAR|THORACIC|CERVICAL", combined + " " + mfg)
    if spine:
        return 3, spine.group(0), "event_or_device"
    return 3, "", "none"


# ----------------------------------------------------------------- exclusion coding
def exclusion_code(row) -> tuple[str, str]:
    """Primary exclusion code and its reason, or ('', '') when the row is eligible."""
    key = str(row["mdr_report_key"]).strip()
    if not key or key.upper() in MISSING:
        return "EX7", "no mdr_report_key; cannot de-duplicate or link"

    dev, narr, mfg = row["_dev"], row["_narr"], row["_mfg"]
    text = narr + " " + mfg

    # An excluded technology with no SPECIFIC universe platform beside it is an
    # unrelated device, whatever procedure its narrative describes. The generic
    # stereotaxic catch-all does not count as a specific platform: an arthroplasty
    # robot carries the generic name "orthopedic stereotaxic instrument" too.
    if row["_n_excluded_tech"] > 0 and not row["_n_specific_platform"]:
        return "EX2", f"only excluded technology identified: {row['_excluded_tech']}"
    if row["_n_platform"] == 0:
        return "EX2", "no device from the universe identified in structured fields or narrative"

    # The structured device fields name an excluded technology and no universe
    # platform. Whatever the prose mentions, the device under report is that one.
    if row["_excluded_tech_devfield"] and not row["_n_specific_devfield"]:
        return "EX2", (f"structured device fields name an excluded technology "
                       f"({row['_excluded_tech_devfield']}) and no universe platform")

    if ONT.LITERATURE_REPORT.search(narr):
        return "EX8", ("literature-monitoring report: the narrative is a published "
                       f"abstract, not a device event ({ONT.LITERATURE_REPORT.search(narr).group(0)[:40]})")

    if ONT.NONCLINICAL.search(text):
        return "EX5", f"nonclinical context: {ONT.NONCLINICAL.search(text).group(0)}"

    has_event_text = bool(narr.strip())
    if not has_event_text and not mfg.strip():
        return "EX7", "no narrative text of any kind"
    if (not has_event_text) and ONT.ADMIN_RECALL_ONLY.search(mfg) and row["_tier"] >= 3:
        return "EX6", "recall or field-action notification with no patient-level event"

    if row["_tier"] == 4:
        return "EX3", f"unrelated procedure: {row['_tier_span']}"
    if row["_tier"] == 3:
        return "EX4", "spinal or navigation event without pedicle screw evidence"
    return "", ""


# ----------------------------------------------------------------- event linkage
def norm_tokens(text: str) -> set:
    t = re.sub(r"[^A-Z0-9 ]+", " ", up(text))
    toks = [w for w in t.split() if len(w) > 2]
    return set(toks)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


SEVERITY_RANK = {"DEATH": 4, "INJURY": 3, "MALFUNCTION": 2, "OTHER": 1, "": 0}


def link_events(d: pd.DataFrame) -> pd.DataFrame:
    """Assign event_id under the frozen linkage protocol (L1, or L2+L3+L4)."""
    d = d.copy()
    d["_ev_tokens"] = d["_narr"].map(norm_tokens)
    parent = {k: k for k in d["mdr_report_key"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # L1: shared manufacturer report number plus manufacturer
    g = collections.defaultdict(list)
    for k, rn, mf in zip(d["mdr_report_key"], d["report_number"], d["_mfr_entity"]):
        rn = str(rn).strip()
        if rn and rn.upper() not in MISSING:
            g[(rn, mf)].append(k)
    n_l1 = 0
    for grp in g.values():
        for other in grp[1:]:
            union(grp[0], other)
            n_l1 += 1

    # L2 + L3 + L4: same device family and manufacturer, compatible dates,
    # similar event descriptions. L3 accepts three situations and all three are
    # implemented here: the same event date, dates within two days, and a date
    # present in one report and absent in the other where the received dates
    # fall within thirty days. Bucketing on the exact date string, as this did
    # before, implemented only the first and silently dropped the undated
    # reports, which under-links and inflates the event count.
    def d8(v):
        s = str(v).strip()[:8]
        if len(s) != 8 or not s.isdigit():
            return None
        try:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None

    blocks = collections.defaultdict(list)
    for i, r in d.iterrows():
        blocks[(r["_platform_primary"], r["_mfr_entity"])].append(i)

    n_same_or_near, n_missing_date, n_blocks_capped = 0, 0, 0

    def considered(ia, ib):
        """L4, the only rule left once L2 and L3 hold."""
        return jaccard(d.at[ia, "_ev_tokens"], d.at[ib, "_ev_tokens"]) >= 0.80

    for _, idxs in blocks.items():
        if len(idxs) < 2:
            continue
        if len(idxs) > 1500:          # a stream of reports, not one event
            n_blocks_capped += 1
            continue
        sub = d.loc[idxs]
        dated, undated = [], []
        for i, r in sub.iterrows():
            doe, dr = d8(r["date_of_event"]), d8(r["date_received"])
            (dated if doe else undated).append((doe, dr, i))

        # L3, first and second situations: identical, or within two days. The
        # list is sorted by event date, so the inner loop stops as soon as the
        # gap exceeds two days rather than walking the whole block.
        dated.sort(key=lambda t: (t[0], t[2]))
        for a in range(len(dated)):
            for b in range(a + 1, len(dated)):
                if (dated[b][0] - dated[a][0]).days > 2:
                    break
                ia, ib = dated[a][2], dated[b][2]
                if considered(ia, ib):
                    union(d.at[ia, "mdr_report_key"], d.at[ib, "mdr_report_key"])
                    n_same_or_near += 1

        # L3, third situation: one report carries an event date and the other
        # does not, and their received dates fall within thirty days. Both
        # sides are sorted by received date and walked with a moving window, so
        # this costs a pass rather than every pair.
        if undated and dated:
            by_recv = sorted((t for t in dated if t[1] is not None), key=lambda t: t[1])
            recv_keys = [t[1] for t in by_recv]
            for _, dru, iu in sorted((t for t in undated if t[1] is not None),
                                     key=lambda t: t[1]):
                lo = bisect.bisect_left(recv_keys, dru - dt.timedelta(days=30))
                hi = bisect.bisect_right(recv_keys, dru + dt.timedelta(days=30))
                for k in range(lo, hi):
                    idx = by_recv[k][2]
                    if considered(iu, idx):
                        union(d.at[iu, "mdr_report_key"], d.at[idx, "mdr_report_key"])
                        n_missing_date += 1

    n_l234 = n_same_or_near + n_missing_date

    d["event_id"] = [find(k) for k in d["mdr_report_key"]]
    d["_sev_rank"] = d["event_type"].str.upper().map(SEVERITY_RANK).fillna(0).astype(int)
    d = d.sort_values(["event_id", "_sev_rank", "date_received", "mdr_report_key"],
                      ascending=[True, False, True, True])
    d["is_event_representative"] = (~d["event_id"].duplicated()).astype(int)
    print(f"   linkage: L1 merges={n_l1}, L2+L3+L4 merges={n_l234} "
          f"(same or near date {n_same_or_near}, one date missing {n_missing_date}), "
          f"{n_blocks_capped} block(s) too large to pair, "
          f"{d['event_id'].nunique()} events from {len(d)} reports")
    return d.drop(columns=["_ev_tokens", "_sev_rank"])


LEGAL = re.compile(r"\b(LTD|INC|LLC|CORP|CORPORATION|CO|COMPANY|GMBH|SA|AG|PLC|LP|SARL|SAS|USA)\b")


def mfr_entity(name: str) -> str:
    """Narrow entity resolution: case, punctuation, legal suffix and whitespace only."""
    s = up(name)
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    s = LEGAL.sub(" ", s)
    s = re.sub(r"\s+", "", s)
    return s or "UNKNOWN"


# ----------------------------------------------------------------- main
def main():
    print("== p01 build cohort ==")
    d = load_normalized()
    n_raw = len(d)
    print(f"   normalized rows: {n_raw}")

    d["_dev"] = d.apply(device_fields, axis=1)
    d["_narr"] = d.apply(event_narrative, axis=1)
    d["_mfg"] = d["manufacturer_narrative"].map(up)
    d["_mfr_entity"] = d["manufacturer"].map(lambda s: mfr_entity(str(s).split(";")[0]))

    # A cheap vectorized prefilter. resolve_platforms can only return a hit when at
    # least one platform pattern matches somewhere in the row's text, so rows that
    # match none of them can skip the per-row loop entirely. Semantics are
    # unchanged; only rows that could possibly match are examined in detail. With
    # a candidate pool near half a million reports this is the difference between
    # minutes and most of an hour.
    any_platform = re.compile("|".join(f"(?:{p})" for _, _, p, _, _ in ONT.PLATFORM_PATTERNS))
    any_excluded = re.compile("|".join(f"(?:{p.pattern})" for p in ONT.EXCLUDED_TECHNOLOGY.values()))
    blob = d["_dev"] + " \n " + d["_narr"] + " \n " + d["_mfg"]
    could_plat = blob.str.contains(any_platform, regex=True, na=False).to_numpy()
    could_excl = (d["_dev"] + " \n " + d["_narr"]).str.contains(
        any_excluded, regex=True, na=False).to_numpy()
    print(f"   prefilter: {int(could_plat.sum()):,} rows can match a platform, "
          f"{int(could_excl.sum()):,} can match an excluded technology, "
          f"of {len(d):,}")

    plat, exts = [], []
    dev_v, narr_v, mfg_v = d["_dev"].to_numpy(), d["_narr"].to_numpy(), d["_mfg"].to_numpy()
    for i in range(len(d)):
        plat.append(resolve_platforms(dev_v[i], narr_v[i], mfg_v[i]) if could_plat[i] else [])
        exts.append(excluded_technologies(dev_v[i], narr_v[i]) if could_excl[i] else [])

    d["_platforms_json"] = [json.dumps(p) for p in plat]
    d["_n_platform"] = [len(p) for p in plat]
    d["_n_specific_platform"] = [sum(1 for h in p if h["platform"] != "GENERIC_NAV") for p in plat]
    d["platforms"] = ["|".join(sorted({h["platform"] for h in p})) for p in plat]
    d["technology_classes"] = ["|".join(sorted({h["class"] for h in p})) for p in plat]
    d["_platform_primary"] = ["" if not p else sorted(
        p, key=lambda h: CLASS_PRIORITY.index(h["class"]))[0]["platform"] for p in plat]
    d["technology_class_primary"] = [primary_class(p) for p in plat]
    d["device_evidence_source"] = ["|".join(sorted({h["evidence_source"] for h in p})) for p in plat]
    # "In the universe" means a SPECIFIC platform resolved. The generic stereotaxic
    # catch-all does not qualify: an arthroplasty robot carries the generic name
    # "orthopedic stereotaxic instrument" too.
    d["n_specific_platform"] = d["_n_specific_platform"]
    d["device_in_universe"] = (d["_n_specific_platform"] > 0).astype(int)
    d["_excluded_tech"] = ["|".join(sorted({h["technology"] for h in e})) for e in exts]
    d["_n_excluded_tech"] = [len(e) for e in exts]
    d["_excluded_tech_devfield"] = ["|".join(sorted(
        {h["technology"] for h in e if h["evidence_source"] == "device_field"})) for e in exts]
    d["_n_specific_devfield"] = [n_specific_in_device_field(p) for p in plat]
    d["n_specific_platform_device_field"] = d["_n_specific_devfield"]

    # Tiering only matters for rows that survive device resolution; a row with no
    # platform is excluded as EX2 whatever its procedure. Tier 3 with no evidence
    # is the correct value for the rest and is what pedicle_tier returns for them.
    tiers = [pedicle_tier(dev_v[i], narr_v[i], mfg_v[i]) if plat[i] else (3, "", "none")
             for i in range(len(d))]
    d["_tier"] = [t[0] for t in tiers]
    d["_tier_span"] = [t[1] for t in tiers]
    d["pedicle_tier"] = d["_tier"]
    d["pedicle_tier_evidence"] = d["_tier_span"]
    d["pedicle_tier_source"] = [t[2] for t in tiers]

    codes = [exclusion_code(r) for _, r in d.iterrows()]
    d["exclusion_code"] = [c[0] for c in codes]
    d["exclusion_reason"] = [c[1] for c in codes]
    d["eligible"] = (d["exclusion_code"] == "").astype(int)

    print("   exclusion tally:")
    for k, v in d["exclusion_code"].value_counts().items():
        print(f"      {k or '(eligible)':6s} {v}")
    print("   tier tally:", dict(d["pedicle_tier"].value_counts().sort_index()))
    print("   class tally:", dict(d.loc[d.eligible == 1, "technology_class_primary"].value_counts()))

    # event linkage over the eligible set plus the Tier 3 stratum, so the
    # comparison stratum carries event ids too
    linkable = d[d["exclusion_code"].isin(["", "EX4"])].copy()
    linked = link_events(linkable)
    d = d.merge(linked[["mdr_report_key", "event_id", "is_event_representative"]],
                on="mdr_report_key", how="left")
    d["event_id"] = d["event_id"].fillna("")
    d["is_event_representative"] = d["is_event_representative"].fillna(0).astype(int)

    drop = [c for c in d.columns if c.startswith("_") and c not in ("_platforms_json",)]
    rep = d.drop(columns=drop).rename(columns={"_platforms_json": "platform_evidence_json"})
    rep_path = os.path.join(OUT, f"{PREFIX}_REPORT_LEVEL_V1.csv")
    rep.to_csv(rep_path, index=False, encoding="utf-8")

    # Section 4.1 of the linkage protocol: outcome variables are the union
    # across a linked group, never only the representative's. This is built
    # AFTER the report-level file is written, so that file keeps every
    # narrative verbatim and the collapse stays reversible.
    union_text, group_size, group_keys = {}, {}, {}
    linked_rows = d[d["event_id"] != ""]
    for eid, grp in linked_rows.groupby("event_id"):
        if len(grp) < 2:
            continue
        # Not named `rep`: that is the report-level frame, and shadowing it here
        # left the closing log line reporting one row for a file holding 164,674.
        rep_idx = grp.index[grp["is_event_representative"] == 1]
        if len(rep_idx) != 1:
            continue
        key = d.at[rep_idx[0], "mdr_report_key"]
        group_size[key] = int(len(grp))
        group_keys[key] = ";".join(str(k) for k in grp["mdr_report_key"])
        for col in ("event_text", "manufacturer_narrative"):
            seen, parts = set(), []
            for value in grp[col]:
                s = str(value).strip()
                if s and s not in seen:
                    seen.add(s)
                    parts.append(s)
            union_text.setdefault(key, {})[col] = " \n [LINKED REPORT] \n ".join(parts)
    print(f"   outcome union: {len(union_text)} linked group(s) of more than one report")

    def apply_union(frame):
        """Replace a representative's narratives with the group's union."""
        frame = frame.copy()
        frame["n_reports_in_event"] = frame["mdr_report_key"].map(group_size).fillna(1).astype(int)
        frame["linked_report_keys"] = frame["mdr_report_key"].map(group_keys).fillna("")
        for col in ("event_text", "manufacturer_narrative"):
            merged = frame["mdr_report_key"].map(
                lambda k: union_text.get(k, {}).get(col))
            frame[col] = merged.where(merged.notna(), frame[col])
        return frame

    ev = apply_union(d[(d["eligible"] == 1) & (d["is_event_representative"] == 1)])
    ev = ev.drop(columns=drop).rename(columns={"_platforms_json": "platform_evidence_json"})
    ev_path = os.path.join(OUT, f"{PREFIX}_EVENT_LEVEL_V1.csv")
    ev.to_csv(ev_path, index=False, encoding="utf-8")

    t3 = apply_union(d[(d["exclusion_code"] == "EX4") & (d["is_event_representative"] == 1)])
    t3_path = os.path.join(OUT, f"{PREFIX}_TIER3_STRATUM_V1.csv")
    t3.drop(columns=drop).rename(columns={"_platforms_json": "platform_evidence_json"}
                                 ).to_csv(t3_path, index=False, encoding="utf-8")

    audit = {
        "n_normalized_rows": int(n_raw),
        "n_unique_report_keys": int(d["mdr_report_key"].nunique()),
        "exclusions": {k or "ELIGIBLE": int(v) for k, v in d["exclusion_code"].value_counts().items()},
        "pedicle_tier": {str(k): int(v) for k, v in d["pedicle_tier"].value_counts().sort_index().items()},
        "n_eligible_reports": int((d["eligible"] == 1).sum()),
        "n_primary_events": int(len(ev)),
        "n_tier3_events": int(len(t3)),
        "primary_class": {k: int(v) for k, v in ev["technology_class_primary"].value_counts().items()},
        "platforms": {k: int(v) for k, v in ev["platforms"].value_counts().head(40).items()},
        "device_evidence_source": {k: int(v) for k, v in ev["device_evidence_source"].value_counts().items()},
        "ontology_version": ONT.ONTOLOGY_VERSION,
    }
    with open(os.path.join(P.AUDIT(), "COHORT_CONSTRUCTION_AUDIT.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=1)

    print(f"\n   report level -> {rep_path}  ({len(rep)} rows)")
    print(f"   event level  -> {ev_path}  ({len(ev)} events)")
    print(f"   tier 3       -> {t3_path}  ({len(t3)} events)")


if __name__ == "__main__":
    main()
