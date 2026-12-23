"""q16 - the R1 human-review workbook (revision after peer review, draft amendment A39).

All three reviewers asked for a human reference standard in place of the two
language-model readers. This builds the instrument once, before any label exists:

* 3_EVENTS: every event the frozen classifier (ontology 1.1.0) called serious
  harm, a census, plus a stratified random sample of classifier-negative events
  in the three compared classes, so that predictive value, sensitivity and the
  class assignment can be estimated by class and the primary model refitted on
  human labels with design weights;
* 2_PLATFORMS: every platform the cohort resolved, to be classified by the rater
  from FDA clearance records, blind to the class the study assigned;
* 5_LINKAGE_PAIRS: a stratified sample of report pairs, linked and unlinked, to
  validate the Jaccard >= 0.80 linkage rule and to measure the links the size
  cap on the largest blocks prevented;
* 3_CALIBRATION: fifteen records outside every sampled set, for the raters to
  label and discuss before independent reading starts.

Two identical rater copies are written. The key that maps every review
identifier back to its record, stratum and sampling weight is a separate file
whose SHA-256 is recorded in the manifest, so scoring can show it was not
altered after labelling began.

    python q16_build_r1_review_workbook.py

Refuses to overwrite an existing workbook, which may already hold labels.
"""
from __future__ import annotations
import os, re, sys, json, math, bisect, hashlib, datetime as dt, itertools, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink

import paths as P
import p01_build_cohort as P1
import ontology as ONT

SEED = 20261015
PREFIX = "rnps"
COMPARED = ["A_ROBOTIC", "B_NAVIGATION", "C_INTEGRATED"]
NEG_ALLOC = {"A_ROBOTIC": (60, 40), "B_NAVIGATION": (60, 40), "C_INTEGRATED": (60, 40)}
PAIR_ALLOC = {"LINKED": 50, "CAP": 40, "XB": 40, "NM": 40, "LO": 30}
BATCH = 50
LONG = 3500          # records longer than this also go to 7_FULL_TEXT
CELL_MAX = 31000     # Excel holds 32,767 characters in a cell
CHUNK = 2500
RATERS = (1, 2)
OUT_DIR = os.path.join(P.ANNOT(), "R1_REVIEW")
DELIV_DIR = os.path.join(P.DELIV(), "R1")
KEY_EVENTS = os.path.join(OUT_DIR, "_SEALED_R1_KEY_EVENTS.csv")
KEY_PAIRS = os.path.join(OUT_DIR, "_SEALED_R1_KEY_PAIRS.csv")
KEY_PLATFORMS = os.path.join(OUT_DIR, "_SEALED_R1_KEY_PLATFORMS.csv")
MANIFEST = os.path.join(OUT_DIR, "R1_REVIEW_MANIFEST.json")


def wb_path(r: int) -> str:
    return os.path.join(OUT_DIR, f"R1_HUMAN_REVIEW_RATER_{r}.xlsx")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(s) -> str:
    s = "" if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    return ILLEGAL_CHARACTERS_RE.sub(" ", s).strip()


def ymd(v) -> str:
    s = clean(v)[:8]
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if re.fullmatch(r"\d{8}", s) else "not given"


# ----------------------------------------------------------------- platforms
# Every specific platform the cohort resolved. The three unresolved keys
# (GENERIC_NAV, MAZOR_UNSPEC, ROSA_UNSPEC) are class D by construction and are not
# platforms to verify. "universe" names the DEVICE_UNIVERSE_MASTER row, whose
# clearance numbers are listed; the rater finds the rest.
PLATFORMS = [
    ("MAZOR_SPINEASSIST", "Mazor SpineAssist", "Mazor SpineAssist",
     "SpineAssist, Spine Assist",
     "First-generation Mazor bone-mounted robot."),
    ("MAZOR_RENAISSANCE", "Mazor Renaissance", "Mazor Renaissance",
     "Renaissance, Renaissance X, with a spine or robot context",
     "Second-generation Mazor bone-mounted robot."),
    ("MAZOR_X", "Mazor X", "Mazor X",
     "Mazor X, Mazor X System, Mazor X Guidance System, without the word Stealth",
     "Reports name model number TPL0059 under both 'Mazor X System' and 'Mazor X Stealth "
     "Edition'. The study assigns a report to this row when 'Stealth' does not appear."),
    ("MAZOR_X_STEALTH", "Mazor X Stealth Edition", "Mazor X Stealth Edition",
     "Mazor X Stealth Edition, Mazor X Stealth System, MXSE",
     "See the Mazor X row about the shared model number."),
    ("CIRQ", "Brainlab Cirq", "Brainlab Cirq",
     "Cirq", "Robotic alignment arm made by Brainlab."),
    ("EXCELSIUS", "Globus ExcelsiusGPS", "Globus ExcelsiusGPS",
     "Excelsius, ExcelsiusGPS, Excelsius Robotics System (any Excelsius string)",
     "The Excelsius family also includes Excelsius3D imaging and ExcelsiusHub; the study "
     "rule matches any Excelsius string."),
    ("ROSA_SPINE", "Zimmer Biomet ROSA Spine / ROSA ONE Spine",
     "Zimmer Biomet ROSA Spine / ROSA ONE Spine", "ROSA Spine, ROSA ONE Spine",
     "ROSA named without 'Spine' is left unresolved; ROSA Brain is excluded."),
    ("REMI", "Accelus Remi", "Accelus Remi Robotic Navigation System",
     "Remi, Fusion Robotics, Accelus", ""),
    ("SURGIVISIO", "eCential SurgiVisio", None, "SurgiVisio, eCential", ""),
    ("STEALTHSTATION", "Medtronic StealthStation", "Medtronic StealthStation",
     "StealthStation, Stealth S7, S8, i7, Treon, Tria", ""),
    ("NAVLOCK", "Medtronic NavLock instruments", "Medtronic NavLock navigated spinal instruments",
     "NavLock", "Navigated instrument trackers."),
    ("MDT_NAV_ACCESSORY", "Medtronic navigation accessories",
     "Medtronic navigation reference and tracking accessories",
     "Open spine clamp, spinous process clamp, navigated pedicle probe or feeler, NAV "
     "thoracic probe or driver", "Reference frames and navigated instruments."),
    ("BRAINLAB", "Brainlab spine navigation", "Brainlab spinal navigation",
     "Brainlab, Spine & Trauma navigation software, VectorVision", ""),
    ("STRYKER_NAV", "Stryker spine navigation", "Stryker spinal navigation",
     "SpineMap, SpineMask, Q Guidance, SureTrak, Stryker Navigation", ""),
    ("XVISION", "Augmedics xvision", "Augmedics xvision Spine System",
     "xvision, XVS, Augmedics", "Head-mounted augmented reality."),
    ("SEVEND", "7D Surgical FLASH", "7D Surgical FLASH Navigation",
     "7D Surgical, FLASH Navigation, Machine-vision", ""),
    ("NEXTAR", "Medacta NextAR Spine", "Medacta NextAR Spine", "NextAR", "Augmented reality."),
    ("VALENCE", "Alphatec Valence", "Alphatec Valence Navigated Spine System", "Valence", ""),
    ("PULSE_NUVASIVE", "NuVasive Pulse", None, "NuVasive Pulse, Pulse platform, LessRay", ""),
    ("OARM", "Medtronic O-arm", "Medtronic O-arm", "O-arm", "Intraoperative imaging."),
    ("AIRO", "Brainlab Airo", "Brainlab Airo mobile CT", "Airo", "Intraoperative CT."),
]
PLATFORM_CHOICES = [p[1] for p in PLATFORMS] + [
    "Mazor, generation not stated", "ROSA, model not stated",
    "Navigation named, platform not named", "Other platform (name it in NOTE)",
    "No guidance platform named"]
K_URL = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID={}"
FDA_510K_SEARCH = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm"


# ----------------------------------------------------------------- label fields
YN_U = ("yn_u", [1, 0, "U"])
YN = ("yn", [1, 0])
TICK = ("tick", [1])
LISTS = {
    "yn_u": [1, 0, "U"], "yn": [1, 0], "tick": [1],
    "platform": PLATFORM_CHOICES,
    "robot_nav": ["Y", "N", "NS", "NA"],
    "cls": ["A", "B", "C", "E", "D"],
    "tier": [1, 2, 3, 4],
    "exc": ["EX1", "EX2", "EX3", "EX5", "EX6", "EX7", "EX8"],
    "detect": ["PRE", "SETUP", "EXEC", "POST", "NS"],
    "course": ["NONE", "PAUSE", "HANDOFF", "CONVERT", "ABORT", "U"],
    "sh_source": ["ED", "MN", "BOTH"],
    "harm_nature": ["INJURY", "PROC", "UNCLEAR"],
    "device_link": ["MALF", "TEMP", "OTHER", "UNCLEAR"],
    "same_event": [1, 0, "U"],
    "basis": ["Same occurrence, details match", "Follow-up or supplement of one report",
              "Same occurrence, different device or component", "Template wording, different occurrences",
              "Different occurrence, details differ", "Cannot tell"],
    "ynu_txt": ["Y", "N", "U"],
    "cls_x": ["A", "B", "C", "E", "D", "X"],
}
COMPONENTS = [("DEATH", "Death of the patient"),
              ("SCI", "Spinal cord injury"),
              ("NEURO", "Neurologic injury: nerve root injury, radiculopathy attributed to the "
                        "event, sensory or motor deficit, cauda equina syndrome"),
              ("MOTOR", "Motor deficit: weakness, palsy, foot drop"),
              ("VASC", "Vascular injury"),
              ("DURAL", "Dural tear or durotomy, repaired or not"),
              ("CSF", "Cerebrospinal fluid leak"),
              ("HEMOR", "Hemorrhage as an event; blood loss given only as a routine quantity is not"),
              ("VISC", "Visceral injury"),
              ("REOP", "Reoperation or revision: a further procedure or return to theatre after "
                       "the event, attributable to it"),
              ("PERM", "Permanent impairment stated")]
EVENT_FIELDS = [
    ("DEV", "yn_u", 6, "1 when a guidance platform (robot, navigation, intraoperative imaging "
                       "used for navigation) is involved in this event. 0 when the only device is "
                       "an implant, an arthroplasty or soft-tissue robot, a cranial or sinus "
                       "system, or a conductivity probe."),
    ("PLATFORM", "platform", 26, "The guidance platform the report concerns. Use 2_PLATFORMS. "
                                 "If several, the one whose behaviour the report is about; "
                                 "set MULTI_PLAT = 1."),
    ("ROBOT_NAV", "robot_nav", 9, "Only when a robot is involved: was real-time navigation "
                                  "tracking (camera, reference frame or array, navigated "
                                  "instruments, Stealth navigation) part of the robotic workflow "
                                  "described? Y, N, NS not stated, NA no robot."),
    ("CLS", "cls", 6, "Primary technology class of the device, from your 2_PLATFORMS work and "
                      "ROBOT_NAV. Several classes: C, then A, then B, then E. Generation not "
                      "resolvable: D."),
    ("MULTI_PLAT", "yn", 8, "1 when more than one guidance platform is named as involved."),
    ("TIER", "tier", 6, "Pedicle screw evidence: 1 stated directly, 2 inferred from level plus "
                        "screw-placement vocabulary, 3 spinal or navigation event reaching "
                        "neither, 4 procedure excludes pedicle screws."),
    ("EXC", "exc", 7, "Blank unless the record should leave the cohort: EX1 duplicate, EX2 "
                      "unrelated device, EX3 unrelated procedure, EX5 no patient use, EX6 recall "
                      "notice only, EX7 no usable text, EX8 other (literature series)."),
    ("MAL", "yn_u", 6, "Device malfunction stated. Decide on the device's behaviour alone, "
                       "before reading about the patient."),
    ("DETECT", "detect", 8, "When the problem the report describes (the device problem, "
                            "or the adverse occurrence when there is none) was first recognised: PRE before the procedure or at "
                            "set-up before patient contact; SETUP during registration, planning, "
                            "verification or arm positioning, before any instrument entered "
                            "bone; EXEC while or after an instrument or screw was advanced; POST "
                            "after the procedure; NS not stated."),
    ("COURSE", "course", 10, "NONE continued as planned; PAUSE paused, re-registered or "
                             "rebooted and continued with the same guidance; HANDOFF robot "
                             "abandoned, continued under navigation; CONVERT guidance abandoned, "
                             "continued freehand or fluoroscopic; ABORT procedure stopped, "
                             "postponed or rescheduled; U."),
    ("MALP", "yn_u", 6, "Screw outside its intended position: malposition, breach, cortical "
                        "perforation, wrong level, screw repositioned or removed for position. "
                        "A trajectory corrected before a screw was advanced is 0."),
    ("INJ", "yn_u", 6, "Any patient consequence stated."),
    ("SH", "yn_u", 6, "Serious harm: 1 when the text states that any component in the next "
                      "eleven columns happened to this patient in this event, whatever caused "
                      "it. Cause goes in DEVICE_LINK, never into SH."),
] + [(c, "tick", 6, "Tick 1 when stated (only when SH = 1). " + d) for c, d in COMPONENTS] + [
    ("SH_SOURCE", "sh_source", 9, "Where the serious harm is stated: ED event description, MN "
                                  "manufacturer narrative only, BOTH."),
    ("HARM_NATURE", "harm_nature", 11, "When INJ = 1. INJURY a documented injury to the patient "
                                       "(deficit, injury confirmed on examination or imaging, "
                                       "death); PROC a procedural complication or corrective "
                                       "intervention with no lasting injury documented; UNCLEAR."),
    ("DEVICE_LINK", "device_link", 11, "When INJ = 1, as the report describes it, not your "
                                       "causal judgement. MALF harm follows a stated malfunction "
                                       "or guidance inaccuracy; TEMP device is the subject but "
                                       "the text does not connect its behaviour to the harm; "
                                       "OTHER harm attributed to patient, technique or another "
                                       "device; UNCLEAR."),
    ("BOILER", "yn", 7, "1 when the text contains generic risk-disclosure wording listing "
                        "possible complications."),
    ("NOTE", None, 40, "Required for any U, for 'Other platform', and whenever a record was hard."),
]


# ----------------------------------------------------------------- data
def load():
    coh = P.COHORT()
    ar = pd.read_csv(os.path.join(coh, f"{PREFIX}_ANALYSIS_READY_V1.csv"), dtype=str,
                     keep_default_na=False, na_filter=False, low_memory=False)
    cols = ["mdr_report_key", "report_number", "manufacturer", "brand_name", "generic_name",
            "model_number", "product_code", "event_type", "date_of_event", "date_received",
            "report_source_code", "event_text", "manufacturer_narrative",
            "platform_evidence_json", "technology_class_primary", "exclusion_code", "eligible",
            "event_id"]
    rep = pd.read_csv(os.path.join(coh, f"{PREFIX}_REPORT_LEVEL_V1.csv"), usecols=cols,
                      dtype=str, keep_default_na=False, na_filter=False)
    t3 = pd.read_csv(os.path.join(coh, f"{PREFIX}_TIER3_CLASSIFIED_V1.csv"),
                     usecols=["mdr_report_key", "event_id", "is_event_representative",
                              "serious_harm", "conversion_or_abort", "technology_class_primary",
                              "linked_report_keys", "event_type"],
                     dtype=str, keep_default_na=False, na_filter=False)
    t3 = t3[t3["is_event_representative"] == "1"]
    return ar, rep, t3


def dev_keys() -> set:
    path = os.path.join(P.ANNOT(), "DEVELOPMENT_INSPECTED_KEYS.txt")
    keys = set()
    for line in open(path, encoding="utf-8"):
        tok = line.split("#")[0].strip()
        if tok:
            keys.add(tok)
    return keys


def high_signal(df: pd.DataFrame) -> pd.Series:
    """A classifier negative carrying any sign of a patient consequence."""
    pat = [c for c in df.columns if (c.startswith("pat_") or c.startswith("patm_"))
           and not c.endswith("_span") and "no_patient_harm" not in c]
    flag = (df[pat].replace("", "0").astype(float) > 0).any(axis=1)
    return df["event_type"].isin(["Injury", "Death"]) | flag


def select_events(ar: pd.DataFrame, rng) -> pd.DataFrame:
    ar = ar.copy()
    ar["_hi"] = high_signal(ar)
    pos = ar[ar["serious_harm"] == "1"].copy()
    pos["stratum"], pos["frame_n"], pos["n_drawn"] = "POS_CENSUS", len(pos), len(pos)
    picks = [pos]
    dk = dev_keys()
    for cls, (n_hi, n_lo) in NEG_ALLOC.items():
        neg = ar[(ar["serious_harm"] == "0") & (ar["technology_class_primary"] == cls)]
        neg = neg[~neg["mdr_report_key"].isin(dk)]
        for lab, sub, n in (("NEG_HI", neg[neg["_hi"]], n_hi), ("NEG_LO", neg[~neg["_hi"]], n_lo)):
            k = min(n, len(sub))
            take = sub.loc[rng.choice(sub.index.to_numpy(), size=k, replace=False)].copy()
            take["stratum"], take["frame_n"], take["n_drawn"] = f"{lab}_{cls[0]}", len(sub), k
            picks.append(take)
    ev = pd.concat(picks, ignore_index=True)
    ev["weight"] = ev["frame_n"].astype(float) / ev["n_drawn"].astype(float)
    ev = ev.iloc[rng.permutation(len(ev))].reset_index(drop=True)
    ev["review_id"] = [f"R{i + 1:04d}" for i in range(len(ev))]
    ev["batch"] = [f"B{i // BATCH + 1:02d}" for i in range(len(ev))]
    return ev


def select_calibration(ar, t3, taken: set, rng) -> pd.DataFrame:
    """Fifteen events no sampled set contains: Tier 3 stratum harms and conversions,
    and high-signal negatives from the classes the negative sample does not draw."""
    out = []
    plan = [(t3[(t3.serious_harm == "1") & (t3.technology_class_primary == c)], n, "T3_SH")
            for c, n in (("A_ROBOTIC", 2), ("B_NAVIGATION", 2), ("C_INTEGRATED", 2), ("E_IMAGING", 1))]
    plan.append((t3[(t3.serious_harm == "0") & (t3.conversion_or_abort == "1") &
                    t3.technology_class_primary.isin(COMPARED)], 3, "T3_CONV"))
    ar = ar.copy()
    ar["_hi"] = high_signal(ar)
    for c, n in (("D_UNCERTAIN", 3), ("E_IMAGING", 2)):
        plan.append((ar[(ar.serious_harm == "0") & (ar.technology_class_primary == c) & ar._hi],
                     n, "COHORT_NEG_HI"))
    for sub, n, lab in plan:
        sub = sub[~sub["mdr_report_key"].isin(taken)]
        take = sub.loc[rng.choice(sub.index.to_numpy(), size=n, replace=False)].copy()
        take["cal_source"] = lab
        out.append(take[["mdr_report_key", "linked_report_keys", "technology_class_primary",
                         "serious_harm", "cal_source"]])
    cal = pd.concat(out, ignore_index=True)
    cal = cal.iloc[rng.permutation(len(cal))].reset_index(drop=True)
    cal["review_id"] = [f"C{i + 1:02d}" for i in range(len(cal))]
    return cal


def d8(v):
    s = str(v).strip()[:8]
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except ValueError:
        return None


def candidate_pairs(rep: pd.DataFrame) -> pd.DataFrame:
    """Every pair of cohort reports that is date-compatible under L3 (event dates
    within two days) and reaches a Jaccard of 0.50 on the L4 tokens, linked or not,
    plus every pair inside a linked cohort event."""
    link = rep[rep["exclusion_code"].isin(["", "EX4"])].copy()
    link["_mfr"] = link["manufacturer"].map(lambda s: P1.mfr_entity(str(s).split(";")[0]))

    def prim(js):
        p = json.loads(js) if js else []
        return "" if not p else sorted(p, key=lambda h: P1.CLASS_PRIORITY.index(h["class"]))[0]["platform"]
    link["_pp"] = link["platform_evidence_json"].map(prim)
    size = link.groupby(["_pp", "_mfr"]).size()
    capped = set(size[size > 1500].index)
    link["_block"] = list(zip(link["_pp"], link["_mfr"]))
    link["_capped"] = link["_block"].isin(capped)
    el = link[link["eligible"] == "1"].copy()
    el["_tok"] = el["event_text"].map(lambda s: P1.norm_tokens(s))
    el["_doe"] = el["date_of_event"].map(d8)
    el = el.set_index("mdr_report_key", drop=False)

    rows, seen = [], set()
    dated = el[el["_doe"].notna()].sort_values("_doe")
    dates, keys = dated["_doe"].tolist(), dated.index.tolist()
    for k, r in dated.iterrows():
        lo = bisect.bisect_left(dates, r["_doe"] - dt.timedelta(days=2))
        hi = bisect.bisect_right(dates, r["_doe"] + dt.timedelta(days=2))
        for j in range(lo, hi):
            k2 = keys[j]
            if k2 == k or (k2, k) in seen:
                continue
            seen.add((k, k2))
            o = el.loc[k2]
            jac = P1.jaccard(r["_tok"], o["_tok"])
            linked = r["event_id"] == o["event_id"]
            if jac < 0.5 and not linked:
                continue
            rows.append((k, k2, jac, linked))
    for eid, g in el.groupby("event_id"):
        if len(g) < 2:
            continue
        for a, b in itertools.combinations(g.index.tolist(), 2):
            if (a, b) not in seen and (b, a) not in seen:
                seen.add((a, b))
                rows.append((a, b, P1.jaccard(el.at[a, "_tok"], el.at[b, "_tok"]), True))
    pr = pd.DataFrame(rows, columns=["key_x", "key_y", "jaccard", "linked"])
    for side in ("x", "y"):
        pr[f"class_{side}"] = pr[f"key_{side}"].map(el["technology_class_primary"])
        pr[f"block_{side}"] = pr[f"key_{side}"].map(el["_block"].map(lambda b: f"{b[0]}@{b[1]}"))
        pr[f"capped_{side}"] = pr[f"key_{side}"].map(el["_capped"])
    pr["same_block"] = pr["block_x"] == pr["block_y"]
    pr["capped"] = pr["capped_x"] | pr["capped_y"]
    pr["stratum"] = np.select(
        [pr["linked"],
         (pr["jaccard"] >= 0.8) & pr["same_block"] & pr["capped"],
         (pr["jaccard"] >= 0.8) & ~pr["same_block"],
         (pr["jaccard"] >= 0.65), (pr["jaccard"] >= 0.5)],
        ["LINKED", "CAP", "XB", "NM", "LO"], default="OTHER")
    return pr


def select_pairs(pr: pd.DataFrame, rng) -> pd.DataFrame:
    """Within each stratum, every pair touching a robotic or integrated report first,
    because those classes carry few candidate pairs, then a random fill."""
    out = []
    for s, n in PAIR_ALLOC.items():
        sub = pr[pr["stratum"] == s]
        pri = sub["class_x"].isin(["A_ROBOTIC", "C_INTEGRATED"]) | sub["class_y"].isin(
            ["A_ROBOTIC", "C_INTEGRATED"])
        a, b = sub[pri], sub[~pri]
        ka = min(len(a), n)
        kb = min(len(b), n - ka)
        for lab, part, k in (("AC", a, ka), ("OTHER", b, kb)):
            if k == 0:
                continue
            take = part.loc[rng.choice(part.index.to_numpy(), size=k, replace=False)].copy()
            take["substratum"], take["frame_n"], take["n_drawn"] = f"{s}_{lab}", len(part), k
            out.append(take)
    sp = pd.concat(out, ignore_index=True)
    sp["weight"] = sp["frame_n"].astype(float) / sp["n_drawn"].astype(float)
    sp = sp.iloc[rng.permutation(len(sp))].reset_index(drop=True)
    sp["review_id"] = [f"P{i + 1:03d}" for i in range(len(sp))]
    return sp


# ----------------------------------------------------------------- record text
def report_segments(r, i: int, n: int) -> list:
    """(bold, text) segments for one report."""
    dev = " / ".join(x for x in (clean(r["brand_name"]), clean(r["generic_name"])) if x) or "not given"
    head = (f"REPORT {i} OF {n}   ·   Event type: {clean(r['event_type']) or 'not given'}   ·   "
            f"Event date: {ymd(r['date_of_event'])}   ·   Received: {ymd(r['date_received'])}   ·   "
            f"Source: {clean(r['report_source_code']) or 'not given'}")
    devl = (f"Device: {dev}   ·   Manufacturer: {clean(r['manufacturer']) or 'not given'}   ·   "
            f"Model: {clean(r['model_number']) or 'not given'}   ·   "
            f"Product code: {clean(r['product_code']) or 'not given'}")
    return [(True, head + "\n"), (False, devl + "\n\n"),
            (True, "EVENT DESCRIPTION\n"), (False, (clean(r["event_text"]) or "(none)") + "\n\n"),
            (True, "MANUFACTURER NARRATIVE\n"), (False, clean(r["manufacturer_narrative"]) or "(none)")]


def event_segments(keys: list, rep_by_key: pd.DataFrame) -> list:
    rows = [rep_by_key.loc[k] for k in keys if k in rep_by_key.index]
    rep0, rest = rows[0], sorted(rows[1:], key=lambda r: (r["date_received"], r.name))
    segs = []
    for i, r in enumerate([rep0] + rest, 1):
        if i > 1:
            segs.append((False, "\n\n" + "═" * 60 + "\n"))
        segs.extend(report_segments(r, i, len(rows)))
    return segs


def plain(segs) -> str:
    return "".join(t for _, t in segs)


def rich(segs, limit=CELL_MAX, tail="") -> CellRichText:
    out, used = [], 0
    bold = InlineFont(b=True, sz=9, rFont="Arial", color="1F3864")
    norm = InlineFont(sz=9, rFont="Arial")
    for b, t in segs:
        if used + len(t) > limit:
            t = t[:max(0, limit - used)]
            if t:
                out.append(TextBlock(bold if b else norm, t))
            out.append(TextBlock(InlineFont(b=True, sz=9, rFont="Arial", color="C00000"), tail))
            return CellRichText(out)
        if t:
            out.append(TextBlock(bold if b else norm, t))
        used += len(t)
    return CellRichText(out)


def row_height(text: str, width_chars: float) -> float:
    per_line = max(20, int(width_chars * 1.18))
    lines = sum(max(1, math.ceil(len(p) / per_line)) for p in text.split("\n"))
    return float(min(409, max(30, lines * 12 + 6)))


# ----------------------------------------------------------------- workbook
def F(**kw):
    return Font(name="Arial", **kw)


THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
INPUT_FILL = PatternFill("solid", fgColor="FFF9DB")
LOCK_FILL = PatternFill("solid", fgColor="F2F2F2")
WARN_FILL = PatternFill("solid", fgColor="F8CBAD")
WRAP_TOP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)


def header(ws, cols, row=1):
    for j, (name, width, note) in enumerate(cols, 1):
        c = ws.cell(row=row, column=j, value=name)
        c.font = F(bold=True, color="FFFFFF", size=9)
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
        ws.column_dimensions[get_column_letter(j)].width = width
        if note:
            cm = Comment(note, "Study team")
            cm.width, cm.height = 320, 160
            c.comment = cm
    ws.row_dimensions[row].height = 30


def add_lists(wb):
    ws = wb.create_sheet("Lists")
    refs = {}
    for j, (name, vals) in enumerate(LISTS.items(), 1):
        ws.cell(row=1, column=j, value=name)
        for i, v in enumerate(vals, 2):
            ws.cell(row=i, column=j, value=v)
        col = get_column_letter(j)
        refs[name] = f"=Lists!${col}$2:${col}${len(vals) + 1}"
    ws.sheet_state = "hidden"
    return refs


def validate(ws, refs, list_name, col, first, last):
    dv = DataValidation(type="list", formula1=refs[list_name], allow_blank=True,
                        showErrorMessage=True, errorTitle="Not in the list",
                        error="Choose a value from the drop-down list.")
    ws.add_data_validation(dv)
    dv.add(f"{col}{first}:{col}{last}")


def write_start(wb, rater: int, counts: dict):
    ws = wb.active
    ws.title = "0_START_HERE"
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110
    rows = [
        ("R1 HUMAN REVIEW", None, "title"),
        (f"Rater {rater} copy", "Each rater works in their own copy, alone. Do not discuss individual "
                                "records with the other rater until both copies are returned, except "
                                "the calibration records.", None),
        ("Rater name", "", "input"), ("Clinical specialty", "", "input"),
        ("Date started", "", "input"), ("Date finished", "", "input"),
        ("", "", None),
        ("WHY THIS REVIEW", None, "h"),
        ("Purpose", "Peer reviewers asked for a human reference standard for the study's "
                    "classifications: whether a report states serious patient harm, which "
                    "technology class the device belongs to, whether the case involved pedicle "
                    "screw placement, what happened to the procedure, and whether two reports "
                    "describe the same occurrence. Your labels become that reference.", None),
        ("", "", None),
        ("WHAT IS IN THIS WORKBOOK", None, "h"),
        ("1_CODEBOOK", "The rules for every field. Read it before starting and keep it open.", None),
        ("1b_EXAMPLES", "Three invented events and one invented pair, labelled correctly, showing the "
                        "expected format of every field.", None),
        ("2_PLATFORMS", f"{counts['platforms']} guidance platforms. Classify each from FDA clearance "
                        "records. Do this FIRST: it fixes your platform-to-class mapping for the "
                        "event labels. About 3 to 4 hours.", None),
        ("3_CALIBRATION", f"{counts['calibration']} records, labelled exactly like 4_EVENTS. Both "
                          "raters label them alone, then meet to compare and discuss with the "
                          "coordinator. These labels are not used in any estimate. About 1 hour "
                          "plus the meeting.", None),
        ("4_EVENTS", f"{counts['events']} events in {counts['batches']} batches of {BATCH}, "
                     f"{counts['event_reports']} MAUDE reports in all, because some events link "
                     "several reports. The main task. About 2 to 3 minutes per event, 30 to 40 "
                     "hours in all; one or two batches a day.", None),
        ("5_LINKAGE_PAIRS", f"{counts['pairs']} pairs of reports. For each, decide whether the two "
                            "describe the same occurrence in the same patient. About 1 to 2 "
                            "minutes per pair, 4 to 6 hours.", None),
        ("6_PROGRESS", "Counts of completed rows and of rows the CHECK column flags. Updates itself.", None),
        ("7_FULL_TEXT", "Long records split into readable pieces. The link in column D of "
                        "4_EVENTS (and of 3_CALIBRATION, 5_LINKAGE_PAIRS) opens the piece.", None),
        ("", "", None),
        ("ORDER OF WORK", None, "h"),
        ("1", "Read 1_CODEBOOK and 1b_EXAMPLES.", None),
        ("2", "Complete 2_PLATFORMS.", None),
        ("3", "Complete 3_CALIBRATION, then the calibration meeting.", None),
        ("4", "Complete 4_EVENTS batch by batch, in order. Save after every batch.", None),
        ("5", "Complete 5_LINKAGE_PAIRS.", None),
        ("6", "Clear every flag in the CHECK columns, save, and return the file to the coordinator "
              "under its original name.", None),
        ("", "", None),
        ("BLINDING", None, "h"),
        ("Do not", "Do not open any study output, classifier file, the earlier adjudication sheets, "
                   "or the other rater's copy while labelling. Do not look a record up in MAUDE.", None),
        ("The records", "The events are a mixture drawn from the study cohort, in random order. Some "
                        "describe serious harm and many do not. There is no expected number of "
                        "positives in any batch.", None),
        ("Labels are final", "Do not change a label after talking to anyone about a record. If you "
                             "notice your own slip while still working, correct it and say so in "
                             "NOTE.", None),
        ("", "", None),
        ("HOW TO LABEL", None, "h"),
        ("Yellow cells", "Are the only cells you can edit. Most have a drop-down list; choose from it.", None),
        ("Header notes", "Hover over any column header to see its rule.", None),
        ("U", "Means the text does not settle the question. Write U rather than guessing, and say "
              "why in NOTE. U is never a way to say you are unsure who or what caused something.", None),
        ("CHECK column", "Turns orange and names the problem when a row is incomplete or "
                         "inconsistent. A finished row has an empty CHECK cell.", None),
        ("Long records", "Click the record cell and read it in the formula bar, or follow the "
                         "'Read' link to 7_FULL_TEXT.", None),
    ]
    r = 1
    for a, b, kind in rows:
        ca = ws.cell(row=r, column=1, value=a)
        if kind == "title":
            ca.font = F(bold=True, size=16, color="1F3864")
        elif kind == "h":
            ca.font = F(bold=True, size=11, color="FFFFFF")
            ca.fill = HEAD_FILL
            ws.cell(row=r, column=2).fill = HEAD_FILL
        else:
            ca.font = F(bold=True, size=10)
            ca.alignment = WRAP_TOP
        if b is not None:
            cb = ws.cell(row=r, column=2, value=b)
            cb.alignment = WRAP_TOP
            cb.font = F(size=10)
            if kind == "input":
                cb.fill = INPUT_FILL
                cb.border = BORDER
                cb.protection = Protection(locked=False)
            if b:
                ws.row_dimensions[r].height = max(15, 15 * math.ceil(len(b) / 115))
        r += 1
    ws.protection.sheet = True


CODEBOOK = [
    ("PRINCIPLES", "", ""),
    ("Reading rule", "", "Label what the text states. Never label what it implies about the world. "
                         "Absence of a statement is not evidence of absence."),
    ("Event description first", "", "Read the event description first. The manufacturer narrative "
                                    "corroborates; it often carries risk-disclosure boilerplate, "
                                    "which is never evidence that something happened."),
    ("Manufacturer narrative alone", "", "A patient consequence found only in the manufacturer "
                                         "narrative counts only when the event type shown in the "
                                         "record header is Injury or Death."),
    ("Linked reports", "", "Some events link several reports (REPORT 1 OF 2 ...). Read them together "
                           "and label the event as a whole."),
    ("Order", "", "Device (DEV, PLATFORM, ROBOT_NAV, CLS, MULTI_PLAT), then procedure (TIER, EXC), "
                  "then the device's behaviour (MAL, DETECT), then the course (COURSE, MALP), then "
                  "the patient (INJ, SH and components, SH_SOURCE, HARM_NATURE, DEVICE_LINK), then "
                  "BOILER and NOTE. Deciding harm before malfunction invites inferring one from the "
                  "other."),
    ("TECHNOLOGY CLASS", "", ""),
    ("A  Robotic-assisted", "", "Robotic actuation (the robot positions or holds the trajectory) "
                                "without real-time navigation tracking integrated in the same "
                                "cleared system."),
    ("B  Navigation-guided", "", "Real-time navigation tracking of instruments against patient "
                                 "imaging, no robotic actuation. Includes head-mounted augmented "
                                 "reality navigation."),
    ("C  Integrated", "", "Robotic actuation and navigation tracking integrated in one cleared "
                          "system. A robot whose described workflow includes real-time navigation "
                          "tracking from its integrated navigation (ROBOT_NAV = Y) is C."),
    ("E  Imaging-integrated", "", "An intraoperative imaging platform (O-arm, Airo) used as part of "
                                  "a navigation workflow, with no robot or navigation system named "
                                  "as the subject."),
    ("D  Unresolvable", "", "A guidance device whose platform or generation the record does not "
                            "resolve, for example 'navigation system' with no platform named, or a "
                            "robot whose generations fall in different classes and is not named."),
    ("Several classes", "", "Primary class by C, then A, then B, then E. Set MULTI_PLAT = 1."),
    ("PEDICLE SCREW TIER", "", ""),
    ("1", "", "Pedicle screw placement stated: pedicle screw(s), pedicle instrumentation, "
              "transpedicular screw, screw placement or trajectory with a vertebral level, or a "
              "named navigated or robotic pedicle screw instrument."),
    ("2", "", "The phrase is absent, but a vertebral level with screw, pilot hole, tap, awl, "
              "cannulated driver, trajectory, breach or pedicle wall establishes pedicle screw "
              "placement on the balance of the text."),
    ("3", "", "A spinal or navigation event reaching neither. 'Navigation used during a lumbar "
              "case' is 3: a lumbar case is not necessarily a pedicle screw case."),
    ("4", "", "A procedure that excludes pedicle screws: cranial, ENT, skull base, knee or hip."),
    ("SERIOUS HARM (unchanged definition)", "", ""),
    ("SH = 1", "", "The text states that any of these happened to this patient in this event: "
                   "death, spinal cord injury, neurologic injury, motor deficit, vascular injury, "
                   "dural tear, cerebrospinal fluid leak, hemorrhage, visceral injury, reoperation "
                   "or revision, permanent impairment. Tick every component stated."),
    ("Not SH", "", "Pain alone, sensory disturbance alone, and a longer operation alone."),
    ("Cause is not part of SH", "", "Whether the device, the surgeon or the disease caused the "
                                    "harm does not change SH. Record what the report says about "
                                    "cause in DEVICE_LINK. Do not write U because the cause is "
                                    "unclear."),
    ("Indication and anatomy", "", "The reason for surgery is not an injury (myelopathy, "
                                   "radiculopathy or stenosis as the indication). Anatomy named "
                                   "near a device ('close to the nerve root') is not an injury."),
    ("'Revision' as the index operation", "", "When 'revision surgery' names the operation in "
                                              "which the event happened (a revision of an older "
                                              "construct), it is not REOP. REOP needs a further "
                                              "procedure or return to theatre after the event, "
                                              "attributable to it."),
    ("Same sitting", "", "A screw repositioned or removed during the same operation is MALP = 1, "
                         "not REOP."),
    ("Negated or prospective", "", "'No injury', 'revision is not planned', 'may require revision' "
                                   "are 0 for that component."),
    ("Devices", "", "A device that 'died' or is 'dead' is not a death."),
    ("Boilerplate", "", "'Complications may include dural tear, nerve injury...' states no event."),
    ("SH = 1 requires INJ = 1", "", "If you write INJ = 0 and SH = 1, one of them is wrong."),
    ("PROCEDURAL FIELDS", "", ""),
    ("COURSE", "", "NONE, PAUSE, HANDOFF, CONVERT, ABORT, U. A robot abandoned with the case "
                   "continued under navigation is HANDOFF, not CONVERT. A case continued freehand "
                   "or under fluoroscopy is CONVERT. Stopped, postponed or rescheduled is ABORT. If "
                   "both happened, the later one."),
    ("DETECT", "", "When the problem the report describes was first recognised: the device "
                   "problem, or the adverse occurrence when there is no device problem. SETUP covers registration, planning, "
                   "verification and arm positioning before any instrument entered bone. EXEC "
                   "covers anything recognised while or after a drill, tap, awl, guide wire or "
                   "screw was advanced. POST covers postoperative imaging or symptoms."),
    ("MALP", "", "A trajectory deviation caught and corrected before a screw was advanced is 0. A "
                 "breach felt or seen after a screw was advanced is 1. An apparent malposition that "
                 "re-registration shows was a display error is 0 (record it under MAL)."),
    ("MAL", "", "1 when the device itself behaved wrongly: registration drift or loss, tracking "
                "loss, camera or array failure, calibration failure, freeze, error, halt, "
                "mechanical failure, breakage, inaccurate guidance attributed to the system. 0 when "
                "the text says it performed as intended or names user technique only. U when the "
                "event type is Malfunction but no behaviour is described."),
    ("LINKAGE PAIRS", "", ""),
    ("SAME_EVENT", "", "1 when both reports describe the same occurrence in the same patient, even "
                       "if they concern different devices or components, or one is a follow-up. 0 "
                       "when the details show different patients or occurrences. Identical template "
                       "wording is not by itself evidence of the same occurrence. U when the text "
                       "cannot settle it."),
    ("PLATFORMS", "", ""),
    ("How to verify", "", "Use the FDA 510(k) and PMA databases (links in the sheet) and the "
                          "device's labelling or instructions for use. Record the clearance numbers "
                          "you relied on. Decide ROBOTIC_ACTUATION and NAV_TRACKING for the cleared "
                          "system, then VERIFIED_CLS by the class definitions above. X means the "
                          "device is not a spinal guidance platform."),
]


def write_codebook(wb):
    ws = wb.create_sheet("1_CODEBOOK")
    header(ws, [("Topic", 34, None), ("", 2, None), ("Rule", 120, None)])
    r = 2
    for a, _, c in CODEBOOK:
        ws.cell(row=r, column=1, value=a)
        cc = ws.cell(row=r, column=3, value=c)
        if not c:
            for j in (1, 2, 3):
                ws.cell(row=r, column=j).fill = PatternFill("solid", fgColor="D9E2F3")
            ws.cell(row=r, column=1).font = F(bold=True, size=10, color="1F3864")
        else:
            ws.cell(row=r, column=1).font = F(bold=True, size=10)
            ws.cell(row=r, column=1).alignment = WRAP_TOP
            cc.alignment = WRAP_TOP
            cc.font = F(size=10)
            ws.row_dimensions[r].height = max(15, 14 * math.ceil(len(c) / 125))
        r += 1
    ws.freeze_panes = "A2"
    ws.protection.sheet = True


EXAMPLES = [
    ("EX1", [(True, "INVENTED EXAMPLE   ·   Event type: Malfunction\n"),
             (True, "EVENT DESCRIPTION\n"),
             (False, "During L4-L5 fusion using the StealthStation navigation system, the reference "
                     "array was bumped and the displayed trajectory shifted. The surgeon recognised "
                     "the discrepancy, re-registered, and completed both pedicle screws without "
                     "further issue. No patient injury.\n\n"),
             (True, "MANUFACTURER NARRATIVE\n"), (False, "(none)")],
     {"DEV": 1, "PLATFORM": "Medtronic StealthStation", "ROBOT_NAV": "NA", "CLS": "B",
      "MULTI_PLAT": 0, "TIER": 1, "MAL": 1, "DETECT": "SETUP", "COURSE": "PAUSE", "MALP": 0,
      "INJ": 0, "SH": 0, "BOILER": 0,
      "NOTE": "Re-registration then continued under navigation: procedural disruption, no conversion."}),
    ("EX2", [(True, "INVENTED EXAMPLE   ·   Event type: Injury\n"),
             (True, "EVENT DESCRIPTION\n"),
             (False, "During T10-L2 fusion with the Mazor Renaissance, the robotic arm deflected during "
                     "cannula placement at T10. The surgeon abandoned robotic guidance and placed the "
                     "remaining screws freehand under fluoroscopy. Post-operative computed tomography "
                     "showed a medial breach at T10 with new left leg weakness. The patient returned "
                     "to theatre on day two for screw revision.\n\n"),
             (True, "MANUFACTURER NARRATIVE\n"), (False, "(none)")],
     {"DEV": 1, "PLATFORM": "Mazor Renaissance", "ROBOT_NAV": "N", "CLS": "A", "MULTI_PLAT": 0,
      "TIER": 1, "MAL": 1, "DETECT": "EXEC", "COURSE": "CONVERT", "MALP": 1, "INJ": 1, "SH": 1,
      "NEURO": 1, "MOTOR": 1, "REOP": 1, "SH_SOURCE": "ED", "HARM_NATURE": "INJURY",
      "DEVICE_LINK": "MALF", "BOILER": 0, "NOTE": ""}),
    ("EX3", [(True, "INVENTED EXAMPLE   ·   Event type: Injury\n"),
             (True, "EVENT DESCRIPTION\n"),
             (False, "During T11-L3 pedicle screw placement with the StealthStation, a dural tear was "
                     "noted after the right L2 screw was inserted. It was repaired primarily and the "
                     "case was completed. It is unknown whether the navigation contributed.\n\n"),
             (True, "MANUFACTURER NARRATIVE\n"),
             (False, "Potential complications of spinal surgery include dural tear, nerve injury and "
                     "infection. The system was tested and met specifications.")],
     {"DEV": 1, "PLATFORM": "Medtronic StealthStation", "ROBOT_NAV": "NA", "CLS": "B",
      "MULTI_PLAT": 0, "TIER": 1, "MAL": 0, "DETECT": "EXEC", "COURSE": "NONE", "MALP": 0,
      "INJ": 1, "SH": 1, "DURAL": 1, "SH_SOURCE": "ED", "HARM_NATURE": "PROC",
      "DEVICE_LINK": "TEMP", "BOILER": 1,
      "NOTE": "The cause is unknown: that goes in DEVICE_LINK, and SH stays 1. The narrative's "
              "complication list is boilerplate and is not why SH = 1."}),
]


def write_examples(wb):
    ws = wb.create_sheet("1b_EXAMPLES")
    ctx = [("ID", 7, None), ("Set", 6, None), ("RECORD (invented, never from the study)", 100, None),
           ("Long", 6, None)]
    header(ws, ctx + [(f, w, note) for f, _, w, note in EVENT_FIELDS])
    first = len(ctx) + 1
    for i, (rid, segs, lab) in enumerate(EXAMPLES, 2):
        ws.cell(row=i, column=1, value=rid).font = F(bold=True, size=10)
        ws.cell(row=i, column=2, value="EXAMPLE")
        ws.cell(row=i, column=3).value = rich(segs)
        ws.cell(row=i, column=3).alignment = WRAP_TOP
        for j, (f, *_r) in enumerate(EVENT_FIELDS):
            c = ws.cell(row=i, column=first + j, value=lab.get(f))
            c.alignment = CENTER if f != "NOTE" else WRAP_TOP
            c.font = F(size=9, bold=True, color="375623")
            c.fill = PatternFill("solid", fgColor="E2EFDA")
            c.border = BORDER
        ws.row_dimensions[i].height = 110
    r = len(EXAMPLES) + 3
    ws.cell(row=r, column=1, value="Linkage pair example (5_LINKAGE_PAIRS)").font = F(
        bold=True, size=10, color="1F3864")
    ex = [("ID", "EXP"), ("SAME_EVENT", 1), ("BASIS", "Same occurrence, different device or component"),
          ("NOTE", "Same date, level, surgeon action and outcome; one report concerns the navigation "
                   "camera and the other the navigated driver."),
          ("REPORT X (invented)", "Event date 2024-03-12. Navigation camera lost line of sight during "
                                  "L5 screw placement; the remaining screws were placed with fluoroscopy."),
          ("REPORT Y (invented)", "Event date 2024-03-12. Navigated driver not recognised during L5 "
                                  "screw placement; the case was completed under fluoroscopy.")]
    for j, (h, v) in enumerate(ex, 1):
        hc = ws.cell(row=r + 1, column=j, value=h)
        hc.font, hc.fill = F(bold=True, color="FFFFFF", size=9), HEAD_FILL
        c = ws.cell(row=r + 2, column=j, value=v)
        c.alignment, c.border = WRAP_TOP, BORDER
        c.font = F(size=9, bold=j <= 4, color="375623" if j <= 4 else None)
    ws.row_dimensions[r + 2].height = 60
    ws.freeze_panes = f"{get_column_letter(first)}2"
    ws.protection.sheet = True


def write_platforms(wb, refs, universe: pd.DataFrame):
    ws = wb.create_sheet("2_PLATFORMS")
    cols = [("ID", 6, None), ("Platform", 26, None), ("Manufacturer (FDA applicant)", 22, None),
            ("Names under which it appears in MAUDE reports", 34, None),
            ("Identification note", 34, None),
            ("FDA records already listed by the study", 22, None),
            ("FDA 510(k) search", 14, None),
            ("CLEARANCE_NUMBERS", 22, "The 510(k), De Novo or PMA numbers you relied on, "
                                      "separated by spaces."),
            ("ROBOTIC_ACTUATION", 11, "Y when the cleared system includes a robot that positions "
                                      "or holds the instrument trajectory."),
            ("NAV_TRACKING", 11, "Y when the same cleared system includes real-time navigation "
                                 "tracking of instruments against patient imaging."),
            ("IMAGING_DEVICE", 10, "Y when the device is an intraoperative imaging platform."),
            ("VERIFIED_CLS", 9, "A, B, C, E, D, or X when it is not a spinal guidance platform."),
            ("SOURCE", 30, "Where you found it: URL or document."),
            ("NOTE", 40, "Generations, software versions, or configurations that matter, and "
                         "anything unclear.")]
    header(ws, cols)
    uni = universe.set_index("canonical_device_name")
    for i, (key, name, uname, seen_as, note) in enumerate(PLATFORMS, 2):
        mfr, ks = "", []
        if uname and uname in uni.index:
            u = uni.loc[uname]
            mfr = u["manufacturer"]
            ks = sorted(set(re.findall(r"\b(?:K|P|DEN)\d{6}\b", u["evidence_supporting_inclusion"])))
        vals = [f"D{i - 1:02d}", name, mfr, seen_as, note, " ".join(ks) or "none listed",
                "Open search"]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.alignment = WRAP_TOP
            c.font = F(size=9, bold=(j == 2))
            c.fill = LOCK_FILL
            c.border = BORDER
        if ks:
            ws.cell(row=i, column=6).hyperlink = K_URL.format(ks[0])
            ws.cell(row=i, column=6).font = F(size=9, color="0563C1", underline="single")
        ws.cell(row=i, column=7).hyperlink = FDA_510K_SEARCH
        ws.cell(row=i, column=7).font = F(size=9, color="0563C1", underline="single")
        for j in range(8, len(cols) + 1):
            c = ws.cell(row=i, column=j)
            c.fill, c.border, c.alignment = INPUT_FILL, BORDER, WRAP_TOP
            c.protection = Protection(locked=False)
        ws.row_dimensions[i].height = 60
    last = len(PLATFORMS) + 1
    for col, lst in (("I", "ynu_txt"), ("J", "ynu_txt"), ("K", "ynu_txt"), ("L", "cls_x")):
        validate(ws, refs, lst, col, 2, last)
    ws.freeze_panes = "C2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False


def write_event_sheet(wb, refs, title, items, rep_by_key, full_text_rows, with_batch=True):
    ws = wb.create_sheet(title)
    ctx = [("ID", 7, None), ("Batch", 6, None),
           ("RECORD  (event header, device, event description, manufacturer narrative)", 100, None),
           ("Long", 6, "Long records: follow 'Read' to 7_FULL_TEXT.")]
    if not with_batch:
        ctx[1] = ("Set", 6, None)
    fields = [(f, w, note) for f, _, w, note in EVENT_FIELDS] + [("CHECK", 28, "Empty when the row is "
                                                                   "complete and consistent.")]
    header(ws, ctx + fields)
    first_lab = len(ctx) + 1
    col_of = {f: get_column_letter(first_lab + i) for i, (f, *_rest) in enumerate(EVENT_FIELDS)}
    col_check = get_column_letter(first_lab + len(EVENT_FIELDS))
    for i, it in enumerate(items, 2):
        segs = event_segments(it["keys"], rep_by_key)
        text = plain(segs)
        long = len(text) > LONG
        ws.cell(row=i, column=1, value=it["review_id"]).font = F(bold=True, size=10)
        ws.cell(row=i, column=2, value=it.get("batch", ""))
        c = ws.cell(row=i, column=3)
        c.value = rich(segs, tail="\n[... CONTINUES: read the rest in 7_FULL_TEXT]")
        for j in (1, 2, 3, 4):
            cc = ws.cell(row=i, column=j)
            cc.alignment = WRAP_TOP if j == 3 else CENTER
            cc.border = BORDER
            cc.fill = LOCK_FILL
        if long:
            anchor = full_text_rows(it["review_id"], text)
            d = ws.cell(row=i, column=4, value="Read")
            d.hyperlink = Hyperlink(ref=d.coordinate, location=f"'7_FULL_TEXT'!A{anchor}")
            d.font = F(size=9, color="0563C1", underline="single", bold=True)
        ws.row_dimensions[i].height = row_height(text[:CELL_MAX], 100)
        for j in range(first_lab, first_lab + len(EVENT_FIELDS)):
            cc = ws.cell(row=i, column=j)
            cc.fill, cc.border = INPUT_FILL, BORDER
            cc.alignment = CENTER if get_column_letter(j) != col_of["NOTE"] else WRAP_TOP
            cc.protection = Protection(locked=False)
        ws.cell(row=i, column=first_lab + len(EVENT_FIELDS)).value = check_formula(i, col_of)
        ck = ws.cell(row=i, column=first_lab + len(EVENT_FIELDS))
        ck.alignment, ck.border = WRAP_TOP, BORDER
        ck.font = F(size=8, color="9C0006")
    last = len(items) + 1
    for f, lst, *_ in EVENT_FIELDS:
        if lst:
            validate(ws, refs, lst, col_of[f], 2, last)
    ws.conditional_formatting.add(
        f"{col_check}2:{col_check}{last}",
        FormulaRule(formula=[f'LEN({col_check}2)>0'], fill=WARN_FILL))
    ws.freeze_panes = f"{get_column_letter(first_lab)}2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    return ws, col_of, col_check


def check_formula(r: int, c: dict) -> str:
    def x(f):
        return f"{c[f]}{r}"
    comps = f"{c['DEATH']}{r}:{c['PERM']}{r}"
    allf = f"{c['DEV']}{r}:{c['NOTE']}{r}"
    req = ["DEV", "PLATFORM", "ROBOT_NAV", "CLS", "MULTI_PLAT", "TIER", "MAL", "DETECT", "COURSE",
           "MALP", "INJ", "SH", "BOILER"]
    missing = "+".join(f'({x(f)}="")' for f in req)
    parts = [
        f'IF(({missing})>0,"Missing "&({missing})&" required field(s). ","")',
        f'IF(AND({x("SH")}=1,{x("INJ")}<>1),"SH=1 needs INJ=1. ","")',
        f'IF(AND({x("SH")}=1,COUNTIF({comps},1)=0),"Tick the component(s). ","")',
        f'IF(AND({x("SH")}<>1,COUNTIF({comps},1)>0),"Components only when SH=1. ","")',
        f'IF(AND({x("SH")}=1,{x("SH_SOURCE")}=""),"SH_SOURCE missing. ","")',
        f'IF(AND({x("INJ")}=1,OR({x("HARM_NATURE")}="",{x("DEVICE_LINK")}="")),'
        f'"HARM_NATURE and DEVICE_LINK needed. ","")',
        f'IF(AND(COUNTIF({allf},"U")>0,{x("NOTE")}=""),"NOTE required for U. ","")',
        f'IF(AND(LEFT({x("PLATFORM")},5)="Other",{x("NOTE")}=""),"Name the platform in NOTE. ","")',
        f'IF(AND({x("ROBOT_NAV")}="NA",OR(LEFT({x("PLATFORM")},5)="Mazor",{x("CLS")}="A",'
        f'{x("CLS")}="C")),"ROBOT_NAV is NA but a robot is named. ","")',
    ]
    return f'=IF(COUNTA({allf})=0,"",' + "&".join(parts) + ")"


def write_pairs(wb, refs, pairs, rep_by_key, full_text_rows):
    ws = wb.create_sheet("5_LINKAGE_PAIRS")
    cols = [("ID", 7, None),
            ("SAME_EVENT", 10, "1 same occurrence in the same patient; 0 different; U cannot tell."),
            ("BASIS", 30, "What decided it."),
            ("NOTE", 30, "Required for U."),
            ("CHECK", 18, None),
            ("Long", 6, "Long reports: follow 'Read' to 7_FULL_TEXT."),
            ("REPORT X", 75, None), ("REPORT Y", 75, None)]
    header(ws, cols)
    for i, p in enumerate(pairs.itertuples(), 2):
        ws.cell(row=i, column=1, value=p.review_id).font = F(bold=True, size=10)
        texts = []
        for col, k in ((7, p.key_x), (8, p.key_y)):
            segs = report_segments(rep_by_key.loc[k], 1, 1)
            segs[0] = (True, segs[0][1].replace("REPORT 1 OF 1   ·   ", ""))
            t = plain(segs)
            texts.append(t)
            c = ws.cell(row=i, column=col)
            c.value = rich(segs, limit=15000, tail="\n[... CONTINUES: read the rest in 7_FULL_TEXT]")
            c.alignment, c.border, c.fill = WRAP_TOP, BORDER, LOCK_FILL
        if max(len(t) for t in texts) > LONG:
            anchor = full_text_rows(p.review_id, f"REPORT X\n\n{texts[0]}\n\n{'═' * 60}\nREPORT Y\n\n{texts[1]}")
            d = ws.cell(row=i, column=6, value="Read")
            d.hyperlink = Hyperlink(ref=d.coordinate, location=f"'7_FULL_TEXT'!A{anchor}")
            d.font = F(size=9, color="0563C1", underline="single", bold=True)
        for j in (1, 6):
            ws.cell(row=i, column=j).alignment = CENTER
            ws.cell(row=i, column=j).border = BORDER
            ws.cell(row=i, column=j).fill = LOCK_FILL
        for j in (2, 3, 4):
            c = ws.cell(row=i, column=j)
            c.fill, c.border, c.alignment = INPUT_FILL, BORDER, WRAP_TOP
            c.protection = Protection(locked=False)
        ws.cell(row=i, column=5).value = (
            f'=IF(AND(B{i}="",C{i}="",D{i}=""),"",IF(B{i}="","SAME_EVENT missing. ","")&'
            f'IF(C{i}="","BASIS missing. ","")&IF(AND(B{i}="U",D{i}=""),"NOTE required for U. ",""))')
        ws.cell(row=i, column=5).font = F(size=8, color="9C0006")
        ws.cell(row=i, column=5).alignment = WRAP_TOP
        ws.row_dimensions[i].height = row_height(max(texts, key=len)[:15000], 75)
    last = len(pairs) + 1
    validate(ws, refs, "same_event", "B", 2, last)
    validate(ws, refs, "basis", "C", 2, last)
    ws.conditional_formatting.add(f"E2:E{last}", FormulaRule(formula=["LEN(E2)>0"], fill=WARN_FILL))
    ws.freeze_panes = "G2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False


def write_progress(wb, n_events, ev_cols, ev_check, n_cal, cal_cols, cal_check, n_pairs):
    ws = wb.create_sheet("6_PROGRESS")
    header(ws, [("Part", 22, None), ("Records", 10, None), ("Started", 10, None),
                ("Complete, no flags", 18, None), ("Flagged by CHECK", 16, None),
                ("Not started", 12, None)])
    sh, ck = ev_cols["SH"], ev_check
    rows = [("2_PLATFORMS", len(PLATFORMS), "=COUNTA('2_PLATFORMS'!L2:L200)",
             "=COUNTA('2_PLATFORMS'!L2:L200)", "=0", None),
            ("3_CALIBRATION", n_cal, f"=COUNTA('3_CALIBRATION'!{cal_cols['DEV']}2:{cal_cols['DEV']}200)",
             f"=COUNTIFS('3_CALIBRATION'!{cal_cols['SH']}2:{cal_cols['SH']}200,\"<>\","
             f"'3_CALIBRATION'!{cal_check}2:{cal_check}200,\"\")",
             f"=COUNTIF('3_CALIBRATION'!{cal_check}2:{cal_check}200,\"?*\")", None)]
    nb = math.ceil(n_events / BATCH)
    for b in range(1, nb + 1):
        lab = f"B{b:02d}"
        n = min(BATCH, n_events - (b - 1) * BATCH)
        rows.append((f"4_EVENTS {lab}", n,
                     f"=COUNTIFS('4_EVENTS'!B2:B{n_events + 1},\"{lab}\",'4_EVENTS'!{ev_cols['DEV']}2:{ev_cols['DEV']}{n_events + 1},\"<>\")",
                     f"=COUNTIFS('4_EVENTS'!B2:B{n_events + 1},\"{lab}\",'4_EVENTS'!{sh}2:{sh}{n_events + 1},\"<>\",'4_EVENTS'!{ck}2:{ck}{n_events + 1},\"\")",
                     f"=COUNTIFS('4_EVENTS'!B2:B{n_events + 1},\"{lab}\",'4_EVENTS'!{ck}2:{ck}{n_events + 1},\"?*\")",
                     None))
    rows.append(("5_LINKAGE_PAIRS", n_pairs, f"=COUNTA('5_LINKAGE_PAIRS'!B2:B{n_pairs + 1})",
                 f"=COUNTIFS('5_LINKAGE_PAIRS'!B2:B{n_pairs + 1},\"<>\",'5_LINKAGE_PAIRS'!E2:E{n_pairs + 1},\"\")",
                 f"=COUNTIF('5_LINKAGE_PAIRS'!E2:E{n_pairs + 1},\"?*\")", None))
    for i, (a, n, s, c, f, _) in enumerate(rows, 2):
        for j, v in enumerate((a, n, s, c, f, f"=B{i}-C{i}"), 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.border = BORDER
            cell.font = F(size=10, bold=(j == 1))
    t = len(rows) + 2
    ws.cell(row=t, column=1, value="TOTAL").font = F(bold=True)
    for j, col in ((2, "B"), (3, "C"), (4, "D"), (5, "E"), (6, "F")):
        ws.cell(row=t, column=j, value=f"=SUM({col}2:{col}{t - 1})").font = F(bold=True)
    ws.protection.sheet = True


class FullText:
    def __init__(self, wb):
        self.ws = wb.create_sheet("7_FULL_TEXT")
        header(self.ws, [("ID", 8, None), ("Part", 7, None), ("Text", 130, None)])
        self.r = 2
        self.ws.freeze_panes = "A2"

    def __call__(self, rid: str, text: str) -> int:
        start = self.r
        chunks, buf = [], ""
        for para in text.split("\n"):
            while len(para) > CHUNK:
                cut = para.rfind(" ", 0, CHUNK)
                cut = cut if cut > CHUNK // 2 else CHUNK
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.append(para[:cut])
                para = para[cut:].lstrip()
            if len(buf) + len(para) + 1 > CHUNK and buf:
                chunks.append(buf)
                buf = ""
            buf = f"{buf}\n{para}" if buf else para
        if buf:
            chunks.append(buf)
        for k, ch in enumerate(chunks, 1):
            self.ws.cell(row=self.r, column=1, value=rid).font = F(bold=True, size=9)
            self.ws.cell(row=self.r, column=2, value=f"{k}/{len(chunks)}").font = F(size=9)
            c = self.ws.cell(row=self.r, column=3, value=ch)
            c.alignment, c.font = WRAP_TOP, F(size=10)
            self.ws.row_dimensions[self.r].height = row_height(ch, 130)
            self.r += 1
        return start


def build_workbook(rater, events, cal, pairs, rep_by_key, universe, counts, path):
    wb = Workbook()
    write_start(wb, rater, counts)
    write_codebook(wb)
    write_examples(wb)
    refs = add_lists(wb)
    write_platforms(wb, refs, universe)
    # 7_FULL_TEXT is created now so the hyperlinks resolve, and moved last below
    ft = FullText(wb)
    cal_items = [{"review_id": r.review_id, "keys": r.keys, "batch": "CAL"} for r in cal.itertuples()]
    _, cal_cols, cal_check = write_event_sheet(wb, refs, "3_CALIBRATION", cal_items, rep_by_key, ft,
                                               with_batch=False)
    ev_items = [{"review_id": r.review_id, "keys": r.keys, "batch": r.batch} for r in events.itertuples()]
    _, ev_cols, ev_check = write_event_sheet(wb, refs, "4_EVENTS", ev_items, rep_by_key, ft)
    write_pairs(wb, refs, pairs, rep_by_key, ft)
    write_progress(wb, len(events), ev_cols, ev_check, len(cal), cal_cols, cal_check, len(pairs))
    ft.ws.protection.sheet = True
    ft.ws.protection.formatRows = False
    ft.ws.protection.formatColumns = False
    order = ["0_START_HERE", "1_CODEBOOK", "1b_EXAMPLES", "2_PLATFORMS", "3_CALIBRATION", "4_EVENTS",
             "5_LINKAGE_PAIRS", "6_PROGRESS", "7_FULL_TEXT", "Lists"]
    wb._sheets = [wb[n] for n in order]
    wb.active = 0
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)


# ----------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for r in RATERS:
        if os.path.exists(wb_path(r)):
            raise SystemExit(f"q16 REFUSED: {wb_path(r)} exists and may hold labels. Move it aside first.")
    rng = np.random.default_rng(SEED)
    print("q16: loading cohort, report-level text and the Tier 3 stratum ...")
    ar, rep, t3 = load()
    rep_by_key = rep.drop_duplicates("mdr_report_key").set_index("mdr_report_key", drop=False)

    events = select_events(ar, rng)
    events["keys"] = [[k0] + [k for k in lk.split(";") if k and k != k0]
                      for k0, lk in zip(events["mdr_report_key"], events["linked_report_keys"])]
    events["n_reports"] = events["keys"].map(len)

    print("q16: scoring candidate linkage pairs ...")
    pr = candidate_pairs(rep)
    pairs = select_pairs(pr, rng)

    taken = set(itertools.chain.from_iterable(events["keys"])) | set(pairs["key_x"]) | set(pairs["key_y"])
    cal = select_calibration(ar, t3, taken, rng)
    cal["keys"] = [[k0] + [k for k in str(lk).split(";") if k and k != k0]
                   for k0, lk in zip(cal["mdr_report_key"], cal["linked_report_keys"])]
    missing = [k for k in itertools.chain(*events["keys"], *cal["keys"], pairs["key_x"], pairs["key_y"])
               if k not in rep_by_key.index]
    if missing:
        raise SystemExit(f"q16 FAILED: no report text for {missing[:10]} ...")

    universe = pd.read_csv(os.path.join(P.UNIVERSE(), "DEVICE_UNIVERSE_MASTER.csv"), dtype=str,
                           keep_default_na=False)
    counts = {"events": len(events), "batches": events["batch"].nunique(),
              "event_reports": int(events["n_reports"].sum()), "calibration": len(cal),
              "pairs": len(pairs), "pair_reports": len(set(pairs["key_x"]) | set(pairs["key_y"])),
              "platforms": len(PLATFORMS)}
    for r in RATERS:
        print(f"q16: writing rater {r} workbook ...")
        build_workbook(r, events, cal, pairs, rep_by_key, universe, counts, wb_path(r))

    # ---- sealed keys
    comp = ["pat_death", "pat_spinal_cord_injury", "pat_neuro_injury_any", "pat_motor_deficit",
            "pat_vascular_injury", "pat_dural_injury", "pat_csf_leak", "pat_hemorrhage",
            "pat_visceral_injury", "pat_reoperation", "pat_permanent_impairment"]
    keep = (["review_id", "batch", "stratum", "frame_n", "n_drawn", "weight", "event_id",
             "mdr_report_key", "linked_report_keys", "n_reports", "technology_class_primary",
             "technology_classes", "platforms", "pedicle_tier", "event_type", "manufacturer",
             "year_received", "report_source_code", "serious_harm", "serious_harm_strict",
             "injury_present", "malfunction_present", "conversion_or_abort",
             "proc_conversion_manual", "proc_procedure_aborted", "screw_malposition_any",
             "neurologic_injury", "revision_reoperation", "death"]
            + comp + [c.replace("pat_", "patm_") for c in comp])
    events[keep].to_csv(KEY_EVENTS, index=False, encoding="utf-8")
    cal_key = cal[["review_id", "mdr_report_key", "linked_report_keys", "technology_class_primary",
                   "serious_harm", "cal_source"]].copy()
    cal_key.to_csv(KEY_EVENTS.replace("EVENTS", "CALIBRATION"), index=False, encoding="utf-8")
    pairs[["review_id", "substratum", "stratum", "frame_n", "n_drawn", "weight", "key_x", "key_y",
           "jaccard", "linked", "same_block", "capped", "class_x", "class_y", "block_x",
           "block_y"]].to_csv(KEY_PAIRS, index=False, encoding="utf-8")
    pd.DataFrame([{"review_id": f"D{i:02d}", "platform_key": p[0], "platform": p[1],
                   "study_class": next(c for k, c, *_ in ONT.PLATFORM_PATTERNS if k == p[0])}
                  for i, p in enumerate(PLATFORMS, 1)]).to_csv(KEY_PLATFORMS, index=False,
                                                                encoding="utf-8")
    pr.groupby(["stratum", "class_x"]).size().rename("n").reset_index().to_csv(
        os.path.join(OUT_DIR, "R1_PAIR_FRAME_COUNTS.csv"), index=False, encoding="utf-8")

    man = {
        "amendment": "A39 (draft): human reference standard requested in peer review, round 1",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "ontology_version": "1.1.0 (frozen, unchanged)",
        "design": {
            "events": {"positives": "census of every event the classifier called serious harm",
                       "negatives": {c: {"high_signal": a, "low_signal": b} for c, (a, b) in NEG_ALLOC.items()},
                       "high_signal_definition": "event_type Injury or Death, or any patient-consequence "
                                                 "flag set in either text field",
                       "development_keys_removed_from_negative_frames": True,
                       "by_stratum": {k: int(v) for k, v in events["stratum"].value_counts().items()},
                       "frames": {s: int(g["frame_n"].iloc[0]) for s, g in events.groupby("stratum")},
                       "batch_size": BATCH},
            "pairs": {"allocation": PAIR_ALLOC,
                      "by_substratum": {k: int(v) for k, v in pairs["substratum"].value_counts().items()},
                      "frames": {k: int(v) for k, v in pr["stratum"].value_counts().items()},
                      "definition": "cohort report pairs with event dates within two days and Jaccard >= 0.50 "
                                    "on the L4 tokens, plus every pair inside a linked cohort event"},
            "calibration": {k: int(v) for k, v in cal["cal_source"].value_counts().items()},
            "platforms": len(PLATFORMS)},
        "counts": counts,
        "withheld_from_raters": ["mdr_report_key", "event_id", "stratum", "sampling weight",
                                 "classifier labels", "language-model labels", "study class per platform",
                                 "Jaccard and linkage status of pairs"],
        "files": {os.path.basename(wb_path(r)): sha256(wb_path(r)) for r in RATERS},
        "keys": {os.path.basename(p): sha256(p) for p in
                 (KEY_EVENTS, KEY_EVENTS.replace("EVENTS", "CALIBRATION"), KEY_PAIRS, KEY_PLATFORMS)},
    }
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1)
    os.makedirs(DELIV_DIR, exist_ok=True)
    for r in RATERS:
        shutil.copy2(wb_path(r), os.path.join(DELIV_DIR, os.path.basename(wb_path(r))))
    print(f"q16: {counts}")
    print(f"     events by stratum {man['design']['events']['by_stratum']}")
    print(f"     pairs by substratum {man['design']['pairs']['by_substratum']}")
    print(f"     -> {OUT_DIR}")


if __name__ == "__main__":
    main()
