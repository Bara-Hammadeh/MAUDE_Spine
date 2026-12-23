"""ontology.py - frozen classification dictionaries for the robotic and navigated
pedicle screw MAUDE study.

Every pattern here is a human-readable rule. No large language model classifies
any record. Every flag a classifier sets carries the exact text span that set it,
so a reviewer can check it without rerunning anything.

Four layers, applied in order:
  1. DEVICE       which platform, which technology class
  2. PROCEDURE    is this pedicle screw placement, and at what tier
  3. MALFUNCTION  what the device did
  4. CONSEQUENCE  what happened to the procedure and to the patient

Layers 3 and 4 stay separate on purpose. A malfunction is not a harm and a harm
is not a malfunction; Section 15 of the protocol forbids conflating them.

Missing-value convention:
    NA            the MAUDE field exists and is empty
    NOT_REPORTED  the narrative does not state this
    UNKNOWN       stated as unknown, or indeterminate from the evidence
    N/A           not applicable to this record
"""
from __future__ import annotations
import re

NOT_REPORTED = "NOT_REPORTED"
UNKNOWN = "UNKNOWN"

ONTOLOGY_VERSION = "1.1.0"
ONTOLOGY_FROZEN = "2026-09-20 (v1.1.0: pre-analysis tier correction, no result seen)"


def rx(*alts: str) -> re.Pattern:
    return re.compile("|".join(alts))


# =============================================================================
# 0. GUARDS - negation, hypothetical, and narrative provenance
# =============================================================================
# MAUDE manufacturer narratives carry risk-disclosure and boilerplate that reads
# exactly like a description of events that occurred. A phenotype must never be
# set by boilerplate.
NEGATION = rx(r"\bNO\b", r"\bNOT\b", r"\bWITHOUT\b", r"\bDENIE[SD]\b", r"\bABSENT\b",
              r"\bNEGATIVE\s+FOR\b", r"\bRULED\s+OUT\b", r"\bFREE\s+OF\b",
              r"\bNONE\b", r"\bUNREMARKABLE\b", r"\bNO\s+EVIDENCE\b")

HYPOTHETICAL = rx(r"RISKS?\s+(?:INCLUDE|OF|MAY|ASSOCIATED)", r"MAY\s+(?:INCLUDE|CAUSE|RESULT|LEAD)",
                  r"POTENTIAL\s+(?:RISK|COMPLICATION|HARM|ADVERSE)",
                  r"POSSIBLE\s+(?:RISK|COMPLICATION|ADVERSE)",
                  r"COULD\s+(?:CAUSE|RESULT|LEAD)",
                  r"WARN(?:ING|S)?\s+(?:OF|THAT|AGAINST)", r"INFORMED\s+CONSENT",
                  r"INSTRUCTIONS?\s+FOR\s+USE", r"\bIFU\b",
                  r"LABEL(?:ING|LED)?\s+(?:STATES|WARNS|INDICATES)",
                  r"KNOWN\s+(?:RISK|COMPLICATION)S?\s+(?:INCLUDE|OF)",
                  r"ADVERSE\s+EVENTS?\s+(?:MAY|CAN|COULD)",
                  r"IN\s+THE\s+EVENT\s+(?:OF|THAT)",
                  r"IF\s+(?:THE|A)\s+\w+\s+(?:FAILS|OCCURS|IS\s+DETECTED)")

# Boilerplate openings that carry no event information.
BOILERPLATE = rx(r"NO\s+(?:ADDITIONAL\s+)?INFORMATION\s+(?:WAS\s+)?(?:PROVIDED|AVAILABLE|OBTAINED)",
                 r"THE\s+DEVICE\s+(?:WAS\s+)?(?:NOT\s+)?RETURNED",
                 r"INVESTIGATION\s+(?:IS\s+)?(?:ONGOING|PENDING|COULD\s+NOT)",
                 r"UNABLE\s+TO\s+(?:CONTACT|OBTAIN|DETERMINE|CONFIRM)",
                 r"NO\s+PATIENT\s+(?:INJURY|HARM|ADVERSE)",
                 r"THIS\s+(?:IS\s+A\s+)?(?:FOLLOW|SUPPLEMENT)")

NONCLINICAL = rx(r"\bBENCH\s+TEST", r"\bSIMULAT(?:ION|ED|OR)", r"\bTRAINING\b", r"\bDEMO(?:NSTRATION)?\b",
                 r"\bCADAVER", r"\bPHANTOM\b", r"\bDRY\s+RUN\b", r"\bIN\s+VITRO\b",
                 r"NOT\s+USED\s+ON\s+A\s+PATIENT", r"PRIOR\s+TO\s+(?:ANY\s+)?PATIENT\s+(?:USE|CONTACT)",
                 r"\bLAB\s+TEST", r"LABORATORY\s+EVALUATION", r"LLM\s+ANALYSIS")

ADMIN_RECALL_ONLY = rx(r"\bRECALL\b", r"FIELD\s+(?:SAFETY|ACTION|CORRECTION)",
                       r"CORRECTION\s+AND\s+REMOVAL", r"URGENT\s+(?:MEDICAL\s+)?DEVICE",
                       r"CUSTOMER\s+(?:LETTER|NOTIFICATION)", r"SAFETY\s+NOTICE")


# Negation scope terminates at a clause boundary, as in NegEx. Without this, a
# negation several clauses earlier suppresses an unrelated finding: "re-registered
# the anatomy twice WITHOUT success AND converted to freehand" would otherwise
# read as a negated conversion, and "the camera could NOT see the spheres. The
# case was delayed" would read as a negated delay.
SCOPE_TERMINATOR = re.compile(
    r"[.;:]|\bAND\b|\bBUT\b|\bHOWEVER\b|\bALTHOUGH\b|\bEXCEPT\b|\bWHEREAS\b|\bTHEN\b")


def _scoped_left(text: str, start: int, window: int) -> str:
    """The text immediately left of a match, truncated at the nearest clause boundary."""
    seg = text[max(0, start - window):start]
    last = None
    for m in SCOPE_TERMINATOR.finditer(seg):
        last = m
    return seg[last.end():] if last else seg


def negated(text: str, start: int, window: int = 50) -> bool:
    """True when a negation token governs the match inside the same clause.

    Documented trade-off: treating "and" as a scope terminator means a shared
    negation across a conjoined list ("no nausea and vomiting") negates only the
    first item. In this corpus the conjoined form almost always repeats its own
    negation ("no injury and no dural tear"), while an unterminated backward
    window suppressed genuine findings, so the terminator earns its place.
    """
    return bool(NEGATION.search(_scoped_left(text, start, window)))


def hypothetical(text: str, start: int, window: int = 120) -> bool:
    """True when the match sits inside a risk-disclosure or conditional clause.

    Scope runs from the start of the sentence holding the match, so a risk list
    in one sentence cannot suppress a finding stated in the next.
    """
    seg = text[max(0, start - window):start + 20]
    cut = max(seg.rfind(". "), seg.rfind("; "))
    if 0 <= cut < window:
        seg = seg[cut + 1:]
    return bool(HYPOTHETICAL.search(seg))


# =============================================================================
# 1. DEVICE LAYER - platform identification and technology class
# =============================================================================
# Assigned from the DEVICE UNIVERSE, applied to brand, generic, model, catalog
# and manufacturer fields first, and to narrative text only as a fallback.

PLATFORM_PATTERNS = [
    # (platform key, class, regex, requires_corroboration, disqualifier)
    ("MAZOR_X_STEALTH", "C_INTEGRATED", r"MAZOR\s*-?\s*X\s*STEALTH|\bMXSE\b", False, None),
    ("MAZOR_X",         "A_ROBOTIC",    r"MAZOR\s*-?\s*X\b", False, r"STEALTH"),
    ("MAZOR_RENAISSANCE", "A_ROBOTIC",  r"\bRENAISSANCE\b", True,
     r"DENTAL|CROWN|ABUTMENT|ACETABUL|FEMORAL\s+STEM|ORTHODONT"),
    ("MAZOR_SPINEASSIST", "A_ROBOTIC",  r"SPINE\s*-?\s*ASSIST", False, None),
    ("MAZOR_UNSPEC",    "D_UNCERTAIN",  r"\bMAZOR\b", False, None),
    ("EXCELSIUS",       "C_INTEGRATED", r"EXCELSIUS", False, None),
    ("ROSA_SPINE",      "C_INTEGRATED", r"ROSA\s*(?:ONE\s*)?SPINE", False, None),
    ("ROSA_UNSPEC",     "D_UNCERTAIN",  r"\bROSA\b", True, r"ROSA\s*BRAIN|SEEG|STEREOELECTRO|EPILEP|\bDBS\b"),
    ("REMI",            "C_INTEGRATED", r"\bREMI\b|FUSION\s+ROBOTICS|ACCELUS", True, r"DENTAL|MONTAGE"),
    ("CIRQ",            "A_ROBOTIC",    r"\bCIRQ\b", False, None),
    ("SURGIVISIO",      "C_INTEGRATED", r"SURGIVISIO|ECENTIAL", False, None),
    ("STEALTHSTATION",  "B_NAVIGATION", r"STEALTH\s*-?\s*STATION|\bSTEALTH\s*(?:S7|S8|I7|TREON|TRIA)\b", False, None),
    ("NAVLOCK",         "B_NAVIGATION", r"NAV\s*-?\s*LOCK", False, None),
    ("MDT_NAV_ACCESSORY", "B_NAVIGATION",
     r"OPEN\s+SPINE\s+CLAMP|SPINOUS\s+PROCESS\s+CLAMP|PEDICLE\s+(?:PROBE|FEELER)|NAV\s+(?:THORACIC|DRIVER)|THORACIC\s+PROBE", False, None),
    ("BRAINLAB",        "B_NAVIGATION", r"BRAIN\s*-?\s*LAB|SPINE\s*(?:&|AND)\s*TRAUMA|VECTOR\s*VISION", False, None),
    ("STRYKER_NAV",     "B_NAVIGATION", r"SPINE\s*-?\s*MAP|SPINE\s*-?\s*MASK|Q\s+GUIDANCE|SURE\s*-?\s*TRAK|STRYKER\s+NAVIGATION", False, None),
    ("XVISION",         "B_NAVIGATION", r"X\s*-?\s*VISION|\bXVS\b|AUGMEDICS", False, None),
    ("SEVEND",          "B_NAVIGATION", r"\b7D\s+SURGICAL|FLASH\s+NAVIGATION|MACHINE\s*-?\s*VISION", False, None),
    ("NEXTAR",          "B_NAVIGATION", r"NEXT\s*-?\s*AR", False, None),
    ("VALENCE",         "B_NAVIGATION", r"\bVALENCE\b", True, r"DENTAL|BATTERY|CHEMICAL"),
    ("ONPOINT",         "B_NAVIGATION", r"ON\s*-?\s*POINT\s+SURGICAL", False, None),
    ("PULSE_NUVASIVE",  "B_NAVIGATION", r"NUVASIVE\s+PULSE|PULSE\s+PLATFORM|LESS\s*RAY", True,
     r"PULSE\s+OXIM|OXIMET|SPO2|PULSE\s+GENERATOR|PACEMAKER"),
    ("OARM",            "E_IMAGING",    r"\bO\s*-?\s*ARM\b", False, None),
    ("AIRO",            "E_IMAGING",    r"\bAIRO\b", True, r"AIRWAY|AIRLINE|AIRFLOW"),
    # generic stereotaxic identification, class D
    ("GENERIC_NAV",     "D_UNCERTAIN",
     r"NAVIGATION\s+SYSTEM|STEREOTAX|IMAGE\s*-?\s*GUID|COMPUTER\s*-?\s*ASSISTED\s+SURG", False, None),
]

# Corroboration for an ambiguous platform token.
PLATFORM_CORROBORATION = rx(r"NAVIGAT", r"STEREOTAX", r"ROBOT", r"TRACKING", r"REGISTRAT",
                            r"TRAJECTOR", r"PEDICLE", r"VERTEBR", r"\bSPINE\b", r"SPINAL",
                            r"SCREW", r"REFERENCE\s+(?:FRAME|ARRAY)", r"END\s+EFFECTOR")

# Excluded technologies, identified so they are removed rather than quietly mixed in.
EXCLUDED_TECHNOLOGY = {
    "ARTHROPLASTY_ROBOT": rx(r"\bMAKO\b", r"\bRIO\b", r"ROBOTIC\s+ARM\s+INTERACTIVE",
                             r"\bNAVIO\b", r"\bCORI\b", r"REAL\s+INTELLIGENCE",
                             r"\bVELYS\b", r"TSOLUTION", r"OMNIBOTIC", r"ORTHALIGN",
                             r"BLUE\s+BELT"),
    "SOFT_TISSUE_ROBOT":  rx(r"DA\s+VINCI", r"ENDOWRIST", r"INTUITIVE\s+SURGICAL"),
    "ENT_NAVIGATION":     rx(r"FUSION\s+(?:COMPACT|ENT)", r"FLEX\s*ENT", r"LANDMARX", r"TRUDI",
                             r"\bAXIEM\b\s*ENT"),
    "CRANIAL_STEREOTAXY": rx(r"NEUROMATE", r"NEUROLOCATE", r"CLEARPOINT", r"AUTOGUIDE",
                             r"LEKSELL", r"ROSA\s*BRAIN"),
    "SCREW_GUIDANCE_NONNAV": rx(r"PEDI\s*-?\s*GUARD", r"SPINEGUARD"),
    # Bone grafts and biologics. A manual review of the provisional cohort found
    # 164 events whose reported device was Infuse rhBMP-2, drawn in because a
    # surgical history mentioned navigation. The device under report is the
    # biologic, and navigation appears only as background.
    "BIOLOGIC_GRAFT": rx(r"\bINFUSE\b", r"RH\s*-?\s*BMP", r"\bBMP\s*-?\s*2\b",
                         r"BONE\s+GRAFT", r"MASTERGRAFT", r"GRAFTON",
                         r"DEMINERALIZED\s+BONE", r"\bOSTEOCEL\b", r"\bATTRAX\b"),
}

# Literature-monitoring reports. Manufacturers must report adverse events they
# learn of from published literature, and those submissions carry a journal
# abstract rather than a device event. They describe cohorts rather than one
# occurrence, so counting them would break the event as the unit of analysis and
# would double-count published series. Only strong signatures qualify: an author
# citation, a digital object identifier, a uniform resource locator, or the word
# abstract. Weak cues such as "n =" or "methods:" are deliberately absent,
# because genuine manufacturer investigations use them too.
LITERATURE_REPORT = rx(
    r"\bET\s+AL\b", r"DOI\s*\.\s*ORG", r"\bDOI\s*:", r"HTTPS?\s*:\s*//",
    r"\bABSTRACT\s*:", r"^\s*ABSTRACT\b", r"\bPMID\b",
    r"\bPUBLISHED\s+IN\s+THE\b", r"LITERATURE\s+(?:REPORT|ARTICLE|REVIEW|SEARCH)",
    r"\bJ\s+NEUROSURG\b", r"\bSPINE\s+J\b", r"\bEUR\s+SPINE\s+J\b",
    r"\bWORLD\s+NEUROSURG", r"\bGLOBAL\s+SPINE\s+J\b",
    r"\b(?:19|20)\d{2}\s*[;,]\s*\d+\s*\(\s*\d+\s*\)\s*:\s*\d+",   # volume(issue):page
    # Submissions that summarize a publication without carrying its citation.
    # Found by manual reading of the provisional cohort: "THE JOURNAL ARTICLE WAS
    # FORWARDED BY A MEDTRONIC REPRESENTATIVE. A RETROSPECTIVE STUDY FROM JANUARY
    # 2013 TO SEPTEMBER 2013 EVALUATED THE ACCURACY OF ..."
    r"JOURNAL\s+ARTICLE",
    r"(?:ARTICLE|PUBLICATION|MANUSCRIPT)\s+WAS\s+(?:FORWARDED|RECEIVED|PROVIDED)",
    r"\bA\s+(?:RETROSPECTIVE|PROSPECTIVE)\s+(?:STUDY|REVIEW|ANALYSIS|COHORT)",
    r"\bCASE\s+SERIES\b", r"\bMETA\s*-?\s*ANALYSIS\b", r"\bCOHORT\s+STUDY\b",
    r"\bSYSTEMATIC\s+REVIEW\b", r"\bRANDOMIZED\s+(?:CONTROLLED\s+)?TRIAL\b",
    r"THE\s+(?:STUDY|ARTICLE|AUTHORS?)\s+(?:EVALUATED|REPORTED|CONCLUDED|DESCRIBED|FOUND|AIMED)",
)


# =============================================================================
# 2. PROCEDURE LAYER - pedicle screw tiering
# =============================================================================
# Numeric levels are bounded to real anatomy (C1 to C7, T1 to T12, L1 to L6,
# S1 to S5) and are refused when a device noun follows. Without both guards the
# StealthStation model names "S7" and "S8" read as sacral levels: a pre-analysis
# audit of the provisional cohort found 1,072 reports tiered on "S7 + FUSION" or
# "S8 + FUSION" alone, none of which described a sacral level.
_DEVICE_NOUN = (r"(?!\s*-?\s*(?:SYSTEM|STATION|SOFTWARE|VERSION|CART|UNIT|MODULE|"
                r"PREMIUM|NAVIGATION|PLANNING|SUITE|SCREEN|MONITOR|TOWER))")
VERTEBRAL_LEVEL = rx(
    r"\bC\s?-?\s?[1-7]\b" + _DEVICE_NOUN,
    r"\bT\s?-?\s?(?:1[0-2]|[1-9])\b" + _DEVICE_NOUN,
    r"\bL\s?-?\s?[1-6]\b" + _DEVICE_NOUN,
    r"\bS\s?-?\s?[1-5]\b" + _DEVICE_NOUN,
    r"\bS2AI\b",
    r"\bLUMBAR\b", r"\bTHORACIC\b", r"\bCERVICAL\b", r"\bSACRAL\b", r"\bSACRUM\b",
    r"\bILIAC\s+SCREW\b", r"THORACOLUMBAR", r"LUMBOSACRAL", r"\bVERTEBRA\w*")

# --- Tier 1: explicit pedicle screw evidence ---
TIER1 = rx(r"PEDICLE\s+SCREWS?", r"PEDICLE\s+INSTRUMENTATION", r"TRANSPEDICULAR\s+SCREW",
           r"PEDICLE\s+SCREW\s+(?:PLACEMENT|INSERTION|FIXATION|TRAJECTOR)",
           r"PEDICULAR\s+SCREW", r"\bPEDICLE\s+(?:PROBE|FEELER|TAP|AWL)\b",
           r"SCREW\s+(?:PLACEMENT|INSERTION)\s+(?:IN|AT|INTO)\s+THE\s+PEDICLE",
           r"NAVIGATED\s+(?:PEDICLE\s+)?SCREW", r"ROBOTIC\s+(?:PEDICLE\s+)?SCREW",
           r"PEDICLE\s+(?:WALL|BREACH|CORTEX|BORDER)",
           r"POSTERIOR\s+SPINAL\s+(?:FUSION|INSTRUMENTATION)\s+WITH\s+SCREW")

# --- Tier 2 components: a level PLUS genuine screw-placement vocabulary ---
# "Fusion", "instrumentation" and "fixation" were removed from this list on
# 20 September 2026. Each was too weak to establish pedicle screw placement on its
# own: a lumbar fusion may be interbody only, and "fusion" additionally collides
# with Medtronic's Fusion ENT navigation product name. In the provisional cohort,
# 2,341 reports reached Tier 2 on the span "SPINAL FUSION + FUSION", where one
# phrase satisfied both halves of the rule, which is circular rather than
# corroborating.
TIER2_SCREW = rx(r"\bSCREWS?\b", r"\bPEDICLE\b", r"\bPILOT\s+HOLE\b",
                 r"\bTAP(?:PED|PING)?\b", r"\bAWL\b", r"CANNULATED",
                 r"\bK\s*-?\s*WIRE\b", r"GUIDE\s*WIRE",
                 r"\bDRILL(?:ED|ING)?\b", r"\bTRAJECTOR", r"\bBREACH")

# A named posterior instrumented procedure. Anterior and lateral-only approaches
# (ALIF, XLIF, OLIF, LLIF) are deliberately absent: they do not by themselves
# imply pedicle screw placement.
TIER2_SPINE_PROCEDURE = rx(r"POSTERIOR\s+(?:SPINAL\s+)?FUSION", r"POSTEROLATERAL\s+FUSION",
                           r"\bPLIF\b", r"\bTLIF\b", r"\bMIS\s+TLIF\b",
                           r"SPONDYLOLISTHESIS", r"\bSCOLIOSIS\b",
                           r"DEFORMITY\s+CORRECTION", r"SPINAL\s+INSTRUMENTATION",
                           r"POSTERIOR\s+INSTRUMENTATION", r"PEDICLE\s+INSTRUMENTATION")

# --- Tier 4: procedures that exclude pedicle screw placement ---
TIER4_EXCLUSIONARY = rx(r"CRANIOTOM", r"\bCRANIAL\b", r"BRAIN\s+(?:TUMO|BIOPS|LESION)",
                        r"DEEP\s+BRAIN\s+STIMULAT", r"\bDBS\b", r"\bSEEG\b",
                        r"STEREOELECTROENCEPHALOGRAP", r"EPILEPSY\s+SURGER",
                        r"VENTRICULOSTOM", r"\bSHUNT\b", r"ANEURYSM",
                        r"\bSINUS\s+SURGER", r"ENDOSCOPIC\s+SINUS", r"\bFESS\b",
                        r"ETHMOID", r"SEPTOPLAST", r"TURBINATE", r"SKULL\s+BASE",
                        r"TOTAL\s+(?:KNEE|HIP)", r"\bARTHROPLAST", r"\bTKA\b", r"\bTHA\b",
                        r"FEMORAL\s+(?:COMPONENT|CUT|HEAD)", r"ACETABUL",
                        r"UNICOMPARTMENTAL", r"PATELLA", r"\bMENISC",
                        r"PROSTATECTOM", r"HYSTERECTOM", r"CHOLECYSTECTOM",
                        r"\bDENTAL\b", r"\bIMPLANT\s+ABUTMENT\b")


# =============================================================================
# 3. MALFUNCTION LAYER - what the device did
# =============================================================================
MALFUNCTION: dict[str, tuple[str, ...]] = {
    # --- guidance accuracy ---
    "inaccuracy_imprecision": (
        r"\bINACCURA\w*", r"\bIMPRECIS\w*", r"\bACCURACY\s+(?:ISSUE|PROBLEM|ERROR|CONCERN|CHECK\s+FAIL)",
        r"NOT\s+ACCURATE", r"OUT\s+OF\s+TOLERANCE", r"VERIFICATION\s+FAIL",
        r"ACCURACY\s+(?:VERIFICATION|VALIDATION)\s+(?:FAIL|ERROR)",
        r"DID\s+NOT\s+MATCH\s+THE\s+(?:ANATOMY|IMAGE|PLAN)",
        r"OFF\s+(?:BY|TARGET)", r"DISCREPANC\w*\s+BETWEEN"),
    "registration_failure": (
        r"REGISTRATION\s+(?:FAIL|ERROR|ISSUE|PROBLEM|LOST|COULD\s+NOT)",
        r"(?:UNABLE|FAILED|COULD\s+NOT)\s+TO\s+REGISTER", r"RE\s*-?\s*REGISTER",
        r"REREGISTRAT\w*", r"REGISTRATION\s+(?:WAS\s+)?REPEATED",
        r"MERGE\s+(?:FAIL|ERROR)", r"IMAGE\s+REGISTRATION"),
    "tracking_failure": (
        r"(?:LOST|LOSS\s+OF)\s+TRACKING", r"TRACKING\s+(?:FAIL|ERROR|ISSUE|LOST|PROBLEM)",
        r"LINE\s+OF\s+SIGHT", r"CAMERA\s+(?:FAIL|ERROR|COULD\s+NOT|LOST|DID\s+NOT)",
        r"(?:UNABLE|FAILED)\s+TO\s+(?:TRACK|DETECT|SEE)",
        r"REFLECTIVE\s+(?:SPHERE|MARKER)\w*\s+(?:FAIL|LOST|FELL|DISLODG)",
        r"MARKER\s+(?:NOT\s+)?(?:DETECT|RECOGNI|VISIBLE)",
        r"NOT\s+(?:BEING\s+)?(?:RECOGNIZED|DETECTED)\s+BY\s+THE\s+(?:CAMERA|SYSTEM)"),
    "optical_tracking": (r"OPTICAL\s+TRACK", r"\bNDI\b", r"POLARIS", r"INFRARED",
                         r"REFLECTIVE\s+SPHERE", r"PASSIVE\s+SPHERE"),
    "electromagnetic_tracking": (r"ELECTROMAGNETIC\s+(?:TRACK|INTERFER|FIELD)", r"\bEM\s+TRACK",
                                 r"\bAXIEM\b", r"FIELD\s+GENERATOR", r"\bEM\s+(?:NAVIG|DISTORT)"),
    "reference_frame_failure": (
        r"REFERENCE\s+(?:FRAME|ARRAY|BASE)\s+(?:MOV|SHIFT|LOOSE|SLIPP|FAIL|DISLODG|FELL|BENT|BROK)",
        r"(?:DYNAMIC\s+)?REFERENCE\s+BASE", r"CLAMP\s+(?:LOOSE|SLIPP|MOV|FAIL|CAME\s+OFF|DETACH)",
        r"(?:TRACKER|ARRAY)\s+(?:LOOSE|SLIPP|MOV|SHIFT|DISLODG|FELL)",
        r"SPINOUS\s+PROCESS\s+(?:FRACTUR|BROK|CRACK)"),
    "robotic_arm_failure": (
        r"ROBOTIC?\s+ARM\s+(?:FAIL|ERROR|STOPP|DRIFT|MOV|COLLID|DID\s+NOT|WOULD\s+NOT|LOCK)",
        r"ARM\s+(?:DRIFT|DEFLECT|DEVIAT)", r"END\s+EFFECTOR\s+(?:FAIL|MOV|LOOSE|DRIFT)",
        r"ROBOT\s+(?:FAIL|ERROR|STOPP|FROZE|HALT|WOULD\s+NOT|DID\s+NOT)",
        r"\bSKIV(?:E|ED|ING)\b", r"GUIDE\s+(?:SLIPP|SKIV|DEFLECT|WALK)",
        r"(?:CANNULA|GUIDE\s+TUBE)\s+(?:MOV|SHIFT|DEFLECT)"),
    "targeting_trajectory_error": (
        r"TRAJECTOR\w*\s+(?:ERROR|WRONG|INCORRECT|CHANGED|DEVIAT|OFF)",
        r"WRONG\s+TRAJECTOR", r"INCORRECT\s+(?:TRAJECTOR|TARGET|PLAN)",
        r"TARGETING\s+(?:ERROR|FAIL|PROBLEM)", r"PLANNED\s+TRAJECTORY\s+(?:COULD\s+NOT|WAS\s+NOT)"),
    "software_failure": (
        r"SOFTWARE\s+(?:ERROR|FAIL|ISSUE|BUG|CRASH|GLITCH|PROBLEM|UPDATE)",
        r"\bCRASH(?:ED|ING)?\b", r"\bFROZE\b", r"\bFREEZ(?:E|ING)\b", r"\bHUNG\b",
        r"\bREBOOT(?:ED|ING)?\b", r"\bRESTART(?:ED|ING)?\b", r"ERROR\s+(?:MESSAGE|CODE)",
        r"BLUE\s+SCREEN", r"APPLICATION\s+(?:CLOSED|TERMINATED|STOPPED)",
        r"SYSTEM\s+(?:ERROR|FAULT)", r"WOULD\s+NOT\s+(?:LOAD|OPEN|LAUNCH)"),
    "hardware_failure": (
        r"HARDWARE\s+(?:FAIL|ERROR|ISSUE|PROBLEM)",
        # "broke out" and "broke through" describe a screw leaving the pedicle,
        # which is a breach rather than a fracture of the guidance hardware.
        r"\bBROKE(?:N)?\b(?!\s+(?:OUT|THROUGH|INTO))",
        r"\bFRACTUR(?:E|ED)\b", r"\bCRACK(?:ED)?\b", r"\bBENT\b",
        r"\bSNAPP(?:ED)?\b", r"\bSHEAR(?:ED)?\b", r"\bDEFORM(?:ED|ATION)\b",
        r"\bSEPARAT(?:ED)?\s+FROM\b", r"\bDETACH(?:ED|MENT)\b", r"CAME\s+APART",
        r"\bLOOSE(?:NED)?\b", r"\bSTRIPP(?:ED)?\b", r"\bWORN\b", r"\bWEAR\b"),
    "power_failure": (r"POWER\s+(?:FAIL|LOSS|OUTAGE|SUPPLY|DOWN)", r"LOST\s+POWER",
                      r"BATTER(?:Y|IES)\s+(?:FAIL|DEAD|DEPLET|LOW)", r"WOULD\s+NOT\s+POWER"),
    "communication_failure": (
        r"COMMUNICATION\s+(?:ERROR|FAIL|LOSS|ISSUE)", r"LOST\s+(?:CONNECTION|COMMUNICATION|SIGNAL)",
        r"(?:NETWORK|ETHERNET|CABLE|USB)\s+(?:ERROR|FAIL|ISSUE|DISCONNECT)",
        r"DID\s+NOT\s+COMMUNICATE", r"NO\s+SIGNAL", r"CONNECTIVITY"),
    "calibration_failure": (r"CALIBRAT\w*\s+(?:FAIL|ERROR|ISSUE|LOST|COULD\s+NOT|REQUIRED)",
                            r"(?:UNABLE|FAILED)\s+TO\s+CALIBRAT", r"OUT\s+OF\s+CALIBRATION",
                            r"VERIFICATION\s+(?:DIVOT|POINT)"),
    "instrument_recognition": (
        r"(?:INSTRUMENT|TOOL)\s+(?:NOT\s+)?(?:RECOGNI|DETECT|IDENTIF)\w*",
        r"WRONG\s+(?:INSTRUMENT|TOOL)\s+(?:DISPLAY|SHOWN|SELECTED)",
        r"INSTRUMENT\s+(?:MISMATCH|INCOMPATIB)"),
    "imaging_failure": (r"(?:IMAGE|IMAGING|SCAN)\s+(?:FAIL|ERROR|QUALITY|ARTIFACT|COULD\s+NOT)",
                        r"POOR\s+(?:IMAGE|IMAGING)\s+QUALITY", r"\bARTIFACT", r"\bMOTION\s+BLUR",
                        r"(?:CT|FLUORO|SCAN)\s+(?:FAIL|ABORT|REPEAT)",
                        r"GANTRY\s+(?:FAIL|STOPP|COLLID|WOULD\s+NOT)"),
    "accessory_disposable_failure": (
        r"(?:DISPOSABLE|SINGLE\s*-?\s*USE|ACCESSORY)\s+(?:FAIL|BROK|DEFECT)",
        r"DRAPE\s+(?:TORE|TORN|FAIL|BREACH)", r"\bPIN\s+(?:BENT|BROK|LOOSE|BACKED\s+OUT|MIGRAT)",
        r"\bSTAR\s*-?\s*BURST\b", r"PIN\s+(?:PULL|SLIPP)"),
    "compatibility_failure": (
        r"INCOMPATIB\w*", r"NOT\s+COMPATIBLE", r"(?:WOULD|DID)\s+NOT\s+(?:FIT|MATE|CONNECT|SEAT)",
        r"WRONG\s+(?:SIZE|ADAPTER|CONNECTOR)", r"MISMATCH"),
    "unexpected_movement": (
        r"UNEXPECTED\s+(?:MOVE|MOTION)", r"MOVED\s+(?:ON\s+ITS\s+OWN|UNEXPECTEDLY|WITHOUT)",
        r"UNCOMMANDED", r"UNINTENDED\s+(?:MOVE|MOTION)", r"COLLI(?:SION|DED)"),
    "startup_shutdown": (r"(?:WOULD|DID)\s+NOT\s+(?:START|BOOT|TURN\s+ON|POWER\s+UP)",
                         r"SHUT\s+(?:DOWN|OFF)\s+(?:UNEXPECT|SPONTANEOUS|DURING)",
                         r"SYSTEM\s+SHUTDOWN", r"AUTOMATICALLY\s+SHUT"),
}

# A malfunction that is a hardware failure of the guidance system is not the same
# as an implant breaking. These phrases mark implant failure, not device failure.
IMPLANT_FAILURE_CONTEXT = rx(r"SCREW\s+(?:BROKE|FRACTUR|BACKED\s+OUT|LOOSEN|PULL\s*-?\s*OUT|MIGRAT)",
                             r"ROD\s+(?:BROKE|FRACTUR|BENT)", r"SET\s+SCREW",
                             r"HARDWARE\s+(?:FAILURE|BREAKAGE)\s+(?:AT|POSTOPERATIVE)",
                             r"PSEUDARTHROS", r"NONUNION")


# =============================================================================
# 4a. PROCEDURAL CONSEQUENCE LAYER
# =============================================================================
PROCEDURAL: dict[str, tuple[str, ...]] = {
    "screw_malposition": (r"MALPOSITION\w*", r"MIS\s*-?\s*PLAC\w*", r"MISPOSITION\w*",
                          r"IMPROPERLY\s+PLACED", r"INCORRECTLY\s+(?:PLACED|POSITIONED)",
                          r"POORLY\s+POSITIONED", r"SUBOPTIMAL\s+(?:PLACEMENT|POSITION)",
                          r"NOT\s+IN\s+(?:THE\s+)?(?:CORRECT|PROPER|PLANNED)\s+POSITION"),
    "breach": (r"\bBREACH(?:ED|ING)?\b", r"\bPERFORAT(?:ED|ION)\b",
               r"(?:MEDIAL|LATERAL|ANTERIOR|INFERIOR|SUPERIOR)\s+(?:WALL\s+)?(?:BREACH|PERFORAT|VIOLAT)",
               r"CORTICAL\s+(?:BREACH|PERFORAT|VIOLAT)", r"PEDICLE\s+(?:WALL\s+)?(?:BREACH|VIOLAT)",
               r"VIOLAT(?:ED|ION)\s+(?:OF\s+)?THE\s+(?:PEDICLE|CORTEX|CANAL)",
               r"(?:INTO|WITHIN)\s+THE\s+(?:SPINAL\s+)?CANAL",
               r"\bEXTRAPEDICULAR\b", r"OUT\s+OF\s+THE\s+PEDICLE",
               r"BROKE\s+(?:OUT|THROUGH)", r"BLEW\s+OUT"),
    "breach_medial": (r"MEDIAL\s+(?:WALL\s+)?(?:BREACH|PERFORAT|VIOLAT|MALPOSITION)",
                      r"BREACH(?:ED)?\s+MEDIAL", r"MEDIALLY\s+(?:BREACH|PLACED|DIRECTED|DEVIAT)"),
    "breach_lateral": (r"LATERAL\s+(?:WALL\s+)?(?:BREACH|PERFORAT|VIOLAT|MALPOSITION)",
                       r"BREACH(?:ED)?\s+LATERAL", r"LATERALLY\s+(?:BREACH|PLACED|DIRECTED|DEVIAT)"),
    "breach_anterior": (r"ANTERIOR\s+(?:WALL\s+)?(?:BREACH|PERFORAT|VIOLAT)",
                        r"ANTERIORLY\s+(?:BREACH|PLACED|DIRECTED)", r"THROUGH\s+THE\s+ANTERIOR"),
    "wrong_level": (r"WRONG\s+(?:LEVEL|VERTEBRA|SEGMENT|SITE)",
                    r"INCORRECT\s+(?:LEVEL|VERTEBRA|SEGMENT)",
                    r"ONE\s+LEVEL\s+(?:OFF|ABOVE|BELOW)", r"LEVEL\s+DISCREPANC"),
    "screw_repositioned": (r"(?:SCREW|SCREWS)\s+(?:WAS|WERE)?\s*REPOSITION",
                           r"REPOSITION(?:ED|ING)?\s+THE\s+SCREW", r"REDIRECT(?:ED)?\s+THE\s+SCREW",
                           r"SCREW\s+(?:WAS\s+)?(?:RE\s*-?\s*)?(?:PLACED|DIRECTED)\s+AGAIN"),
    "screw_removed": (r"(?:SCREW|SCREWS)\s+(?:WAS|WERE)?\s*REMOV", r"REMOVED\s+THE\s+SCREW",
                      r"BACKED\s+(?:THE\s+SCREW\s+)?OUT", r"EXPLANT"),
    "conversion_manual": (r"\bFREE\s*-?\s*HAND\b", r"FREEHAND", r"MANUAL\s+(?:TECHNIQUE|PLACEMENT|METHOD)",
                          r"CONVERT(?:ED|ING|ED\s+TO)\s+(?:TO\s+)?(?:FREEHAND|MANUAL|OPEN|CONVENTIONAL|FLUORO)",
                          r"(?:ABANDON|ABORT)\w*\s+(?:THE\s+)?(?:ROBOT|NAVIGATION|SYSTEM|CASE|PROCEDURE)",
                          r"(?:ROBOT|NAVIGATION|SYSTEM)\s+(?:WAS\s+)?(?:ABANDON|ABORT|DISCONTINU|NOT\s+USED)",
                          r"COMPLETED\s+(?:THE\s+CASE\s+)?WITHOUT\s+(?:THE\s+)?(?:ROBOT|NAVIGATION)",
                          r"REVERT(?:ED)?\s+TO", r"PROCEEDED\s+WITHOUT"),
    "procedure_aborted": (r"(?:CASE|PROCEDURE|SURGERY)\s+(?:WAS\s+)?(?:ABORT|CANCEL|TERMINAT|POSTPON)",
                          r"ABORT(?:ED)?\s+THE\s+(?:CASE|PROCEDURE)", r"DID\s+NOT\s+PROCEED"),
    "delay": (r"\bDELAY(?:ED|S)?\b", r"PROLONG(?:ED|ATION)", r"ADDITIONAL\s+(?:TIME|MINUTES)",
              r"\d+\s*(?:MIN(?:UTE)?S?|HOURS?)\s+(?:DELAY|LONGER|ADDITIONAL|LOST)",
              r"EXTENDED\s+(?:OPERATIVE|SURGICAL|PROCEDURE)\s+TIME"),
    "repeat_imaging": (r"(?:REPEAT|ADDITIONAL|ANOTHER)\s+(?:SCAN|IMAGE|IMAGING|CT|FLUORO|X\s*-?\s*RAY)",
                       r"RE\s*-?\s*(?:SCAN|IMAGE)", r"SPIN\s+(?:WAS\s+)?REPEAT",
                       r"ADDITIONAL\s+RADIATION"),
    "system_replaced": (r"(?:REPLAC|SWAPP|EXCHANG)\w*\s+(?:THE\s+)?(?:SYSTEM|DEVICE|UNIT|COMPONENT|ARM|CAMERA)",
                        r"BACKUP\s+(?:SYSTEM|UNIT|DEVICE)", r"SPARE\s+(?:UNIT|SYSTEM)"),
}


# =============================================================================
# 4b. PATIENT CONSEQUENCE LAYER
# =============================================================================
PATIENT: dict[str, tuple[str, ...]] = {
    "neuro_injury_any": (r"NERVE\s+(?:INJUR|DAMAG|ROOT\s+INJUR|IRRITAT|COMPRESS)",
                         r"NEUROLOGIC(?:AL)?\s+(?:INJUR|DEFICIT|COMPLICATION|CHANGE|SEQUEL)",
                         r"NEURAPRAXIA", r"NEUROPRAXIA", r"RADICULOPATH", r"RADICULAR",
                         r"NERVE\s+ROOT", r"\bNEURAL\s+(?:INJUR|ELEMENT\s+INJUR)"),
    "motor_deficit": (r"MOTOR\s+(?:DEFICIT|WEAKNESS|LOSS|FUNCTION\s+LOSS|IMPAIR)",
                      r"\bWEAKNESS\b", r"\bPARESIS\b", r"\bPARALY\w*", r"\bPLEGIA\b",
                      r"FOOT\s+DROP", r"DROP\s+FOOT", r"UNABLE\s+TO\s+(?:MOVE|WALK|LIFT|DORSIFLEX)",
                      r"DECREASED\s+STRENGTH", r"\bMONOPARESIS\b", r"\bPARAPARESIS\b"),
    "sensory_deficit": (r"SENSORY\s+(?:DEFICIT|LOSS|CHANGE|DISTURB|IMPAIR)",
                        r"\bNUMB(?:NESS)?\b", r"PARESTHESI\w*", r"DYSESTHESI\w*",
                        r"HYPO\w*ESTHESI\w*", r"\bTINGLING\b", r"LOSS\s+OF\s+SENSATION",
                        r"DECREASED\s+SENSATION"),
    "spinal_cord_injury": (r"SPINAL\s+CORD\s+(?:INJUR|DAMAG|COMPRESS|CONTUS|IMPINGE)",
                           r"CORD\s+(?:INJUR|COMPRESS|CONTUS|SIGNAL\s+CHANGE)",
                           r"MYELOPATH", r"\bTETRAPLEG", r"\bQUADRIPLEG", r"\bPARAPLEG",
                           r"CAUDA\s+EQUINA"),
    "dural_injury": (r"DURAL\s+(?:TEAR|INJUR|PUNCTUR|VIOLAT|BREACH|LACERAT)",
                     r"\bDUROTOM", r"TEAR\s+(?:IN|OF)\s+THE\s+DURA", r"DURA\s+(?:WAS\s+)?(?:TORN|PUNCTUR)"),
    "csf_leak": (r"\bCSF\s+LEAK", r"CEREBROSPINAL\s+FLUID\s+(?:LEAK|DRAIN)",
                 r"\bPSEUDOMENINGOCELE\b", r"CSF\s+(?:FISTULA|COLLECTION)"),
    "vascular_injury": (r"VASCULAR\s+(?:INJUR|DAMAG|COMPLICATION)",
                        r"(?:AORT|ILIAC|VERTEBRAL\s+ARTER|SEGMENTAL\s+ARTER|VENA\s+CAVA)\w*\s*(?:INJUR|LACERAT|PERFORAT|TEAR)",
                        r"ARTERIAL\s+(?:INJUR|LACERAT|PERFORAT)",
                        r"INJUR\w*\s+(?:TO\s+)?THE\s+(?:AORTA|ILIAC|ARTERY|VEIN)",
                        r"VESSEL\s+(?:INJUR|LACERAT|PERFORAT)"),
    "hemorrhage": (r"\bHEMORRHAG\w*", r"\bHAEMORRHAG\w*", r"EXCESSIVE\s+(?:BLOOD\s+LOSS|BLEEDING)",
                   r"SIGNIFICANT\s+BLEEDING", r"BLOOD\s+TRANSFUS",
                   r"ESTIMATED\s+BLOOD\s+LOSS\s+(?:OF\s+)?\d{3,}"),
    "hematoma": (r"\bHEMATOMA\b", r"\bHAEMATOMA\b", r"EPIDURAL\s+(?:HEMATOMA|COLLECTION)"),
    "visceral_injury": (r"(?:BOWEL|COLON|URETER|KIDNEY|LUNG|PLEURA|ESOPHAG)\w*\s*(?:INJUR|PERFORAT|LACERAT)",
                        r"\bPNEUMOTHORA", r"\bHEMOTHORA"),
    "infection": (r"\bINFECT(?:ION|ED|IOUS)\b", r"SURGICAL\s+SITE\s+INFECTION", r"\bSSI\b",
                  r"\bSEPSIS\b", r"\bSEPTIC\b", r"\bABSCESS\b", r"WOUND\s+(?:INFECTION|DEHISC)",
                  r"\bOSTEOMYELITIS\b", r"\bDISCITIS\b"),
    "reoperation": (r"\bREOPERATION\b", r"\bRE\s*-?\s*OPERAT", r"REVISION\s+(?:SURGER|PROCEDUR|OPERATION)",
                    r"RETURN(?:ED)?\s+TO\s+(?:THE\s+)?(?:OR|OPERATING\s+ROOM)",
                    r"\bTAKEN\s+BACK\s+TO\s+(?:THE\s+)?(?:OR|SURGERY)",
                    r"SECOND\s+(?:SURGER|OPERATION|PROCEDURE)",
                    r"SUBSEQUENT\s+(?:SURGER|OPERATION|PROCEDURE)",
                    r"REQUIRED\s+(?:A\s+)?(?:REVISION|REOPERATION)"),
    "prolonged_hospitalization": (r"PROLONG(?:ED)?\s+(?:HOSPITAL|STAY|ADMISSION)",
                                  r"EXTENDED\s+(?:HOSPITAL\s+)?STAY",
                                  r"(?:READMIT|READMISSION)", r"\bICU\s+ADMISSION"),
    "permanent_impairment": (r"\bPERMANENT\w*\s+(?:DEFICIT|INJUR|DAMAG|IMPAIR|DISABIL|PARALY|WEAKNESS)",
                             r"\bIRREVERSIBL", r"PERMANENT\s+HARM", r"DID\s+NOT\s+(?:FULLY\s+)?RECOVER",
                             r"\bDISABILITY\b", r"\bDISABLED\b", r"RESIDUAL\s+(?:DEFICIT|WEAKNESS)"),
    "death": (r"\bDEATH\b", r"\bDIED\b", r"\bEXPIRED\b", r"\bFATAL\w*", r"\bDECEASED\b",
              r"\bMORTALITY\b", r"PRONOUNCED\s+DEAD"),
    "pain": (r"\bPAIN\b", r"\bRADICULAR\s+PAIN\b", r"INCREASED\s+PAIN"),
    "no_patient_harm": (r"NO\s+(?:PATIENT\s+)?(?:INJUR|HARM|ADVERSE|COMPLICATION|SEQUEL)",
                        r"PATIENT\s+(?:WAS\s+)?(?:NOT\s+)?(?:HARMED|INJURED)?\s*(?:UNHARMED|UNAFFECTED)",
                        r"WITHOUT\s+(?:PATIENT\s+)?(?:INJURY|HARM|CONSEQUENCE)",
                        r"NO\s+(?:CLINICAL\s+)?(?:CONSEQUENCE|IMPACT)\s+TO\s+THE\s+PATIENT",
                        r"PATIENT\s+(?:RECOVERED|DISCHARGED)\s+WITHOUT"),
}

# --- composite definitions, prespecified ---
SERIOUS_HARM_COMPONENTS = ("death", "spinal_cord_injury", "neuro_injury_any", "motor_deficit",
                           "vascular_injury", "dural_injury", "csf_leak", "hemorrhage",
                           "visceral_injury", "reoperation", "permanent_impairment")

# Alternative, stricter composite for Sensitivity Analysis 9.
SERIOUS_HARM_STRICT = ("death", "spinal_cord_injury", "motor_deficit", "vascular_injury",
                       "visceral_injury", "permanent_impairment", "reoperation")

SEVERITY_LADDER = [
    (7, "death", ("death",)),
    (6, "permanent_disability", ("permanent_impairment", "spinal_cord_injury")),
    (5, "reoperation_revision", ("reoperation",)),
    (4, "serious_injury", ("neuro_injury_any", "motor_deficit", "vascular_injury",
                           "dural_injury", "csf_leak", "hemorrhage", "hematoma",
                           "visceral_injury", "infection")),
    (3, "temporary_injury", ("sensory_deficit", "pain")),
    (2, "procedure_disruption", None),   # set from the PROCEDURAL layer
    (1, "malfunction_only", None),       # set from the MALFUNCTION layer
    (0, "no_event_classified", None),
]

MALFUNCTION_CATEGORIES = tuple(MALFUNCTION)
PROCEDURAL_CATEGORIES = tuple(PROCEDURAL)
PATIENT_CATEGORIES = tuple(PATIENT)

# Compiled once.
_MAL = {k: rx(*v) for k, v in MALFUNCTION.items()}
_PROC = {k: rx(*v) for k, v in PROCEDURAL.items()}
_PAT = {k: rx(*v) for k, v in PATIENT.items()}


def flags(text: str, table: dict[str, re.Pattern], *, guard: bool = True):
    """Every category matching `text`, with the span that matched it.

    Returns {category: (matched_text, start, end)}. A match inside a negation or a
    risk-disclosure clause is not returned, and the reason is not recorded here
    because the caller records the guard decision separately.
    """
    out = {}
    for key, pat in table.items():
        for mt in pat.finditer(text):
            if guard and (negated(text, mt.start()) or hypothetical(text, mt.start())):
                continue
            out[key] = (mt.group(0), mt.start(), mt.end())
            break
    return out


def malfunction_flags(text, guard=True):
    return flags(text, _MAL, guard=guard)


def procedural_flags(text, guard=True):
    return flags(text, _PROC, guard=guard)


def patient_flags(text, guard=True):
    return flags(text, _PAT, guard=guard)
