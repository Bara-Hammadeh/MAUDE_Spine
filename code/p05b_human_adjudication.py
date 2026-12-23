"""p05b - the serious-harm composite scored against human adjudication (amendment A37).

The prespecified serious-harm criterion failed against the dual-reader consensus
(A36). The investigator then read, by hand and blind to every machine label,
each record in the validation sample that the frozen classifier called serious
harm (sheet built by q14). This stage reads those labels and reports:

1. the positive predictive value of the classifier's serious-harm call against
   the human reading, with an exact interval, judged against the prespecified
   criterion and against the stricter criterion the investigator set after A36
   and before any adjudication label was written;
2. how the human reading compares with each language-model reader and with
   their consensus on the same records, as a descriptive check on the readers;
3. the predictive value within each technology class, descriptive only, as the
   evidence available on whether misclassification differs by class.

Sensitivity is not re-estimated: the classifier's negatives were not
adjudicated, so a human-referenced sensitivity is not estimable here.

Written and tested before the labels existed. It never modifies the classifier,
the consensus, the earlier verdict, or the sheet.

    python p05b_human_adjudication.py                  # score the returned sheet
    python p05b_human_adjudication.py --sheet X.docx   # score another copy
    python p05b_human_adjudication.py --dry-run        # print, write nothing
    python p05b_human_adjudication.py --allow-unlabelled
        # score a sheet with SH cells left blank: each is set aside, counted, and
        # bounded both ways, so the verdict is shown not to depend on it
"""
from __future__ import annotations
import os, sys, json, hashlib, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from docx import Document

import paths as P
import statlib as S

ADJ_DIR = os.path.join(P.ANNOT(), "ADJUDICATION")
SHEET = os.path.join(ADJ_DIR, "ADJUDICATION_SERIOUS_HARM.docx")              # blank, as q14 built it
LABELLED = os.path.join(ADJ_DIR, "ADJUDICATION_SERIOUS_HARM_LABELLED.docx")  # the reader's copy, unaltered
KEY = os.path.join(ADJ_DIR, "_SEALED_ADJUDICATION_KEY.csv")
MANIFEST = os.path.join(ADJ_DIR, "ADJUDICATION_MANIFEST.json")

# Section 10.0 of the analysis plan.
PPV_FLOOR = 0.80
PPV_LCB_FLOOR = 0.70
# Set by the investigator on 5 October 2026, after the A36 verdict was seen and
# before any adjudication label was written. Stricter than the plan, so it can
# only make acceptance harder. The plan's lower-bound rule is kept beside it.
INVESTIGATOR_PPV_FLOOR = 0.85

_YES, _NO, _UNC = {"1", "YES", "Y"}, {"0", "NO", "N"}, {"U", "UNCERTAIN", "UNSURE", "?"}


def normalize_sh(text) -> str | None:
    """'1', '0', 'U', '' for an empty cell, or None for anything unreadable."""
    t = str(text or "").strip().upper().rstrip(".").strip()
    if t == "":
        return ""
    if t in _YES:
        return "1"
    if t in _NO:
        return "0"
    if t in _UNC:
        return "U"
    return None


def read_sheet(path: str) -> pd.DataFrame:
    """The label columns of the adjudication table, one row per record."""
    doc = Document(path)
    tables = [t for t in doc.tables if t.rows and t.rows[0].cells[0].text.strip() == "ID"]
    if len(tables) != 1:
        raise ValueError(f"expected one adjudication table in {path}, found {len(tables)}")
    rows = []
    for r in tables[0].rows[1:]:
        c = r.cells
        if len(c) < 5:
            raise ValueError(f"a row of the table has {len(c)} cells; the sheet expects 5")
        rows.append({"adjudication_id": c[0].text.strip().upper(), "record": c[1].text,
                     "sh_raw": c[2].text.strip(),
                     "basis": " ".join(c[3].text.split()), "note": " ".join(c[4].text.split())})
    df = pd.DataFrame(rows)
    df["SH"] = df["sh_raw"].map(normalize_sh)
    return df


def criterion(k: int, n: int, floor: float, lcb_floor: float = PPV_LCB_FLOOR) -> dict:
    p, lo, hi = S.clopper_pearson(k, n)
    return {"n": n, "n_confirmed": k, "estimate": p, "lci": lo, "uci": hi,
            "point_floor": floor, "lower_bound_floor": lcb_floor,
            "meets_point_floor": bool(p >= floor),
            "meets_lower_bound_floor": bool(lo > lcb_floor),
            "meets_criterion": bool(p >= floor and lo > lcb_floor)}


def compare(h: pd.Series, m: pd.Series) -> dict:
    ok = h.isin(["0", "1"]) & m.isin(["0", "1"])
    x, y = h[ok].tolist(), m[ok].tolist()
    out = {"n": len(x)}
    if x:
        out["agreement"] = sum(a == b for a, b in zip(x, y)) / len(x)
        out["human_1_machine_0"] = sum(a == "1" and b == "0" for a, b in zip(x, y))
        out["human_0_machine_1"] = sum(a == "0" and b == "1" for a, b in zip(x, y))
    if len(x) >= 10 and len(set(x)) > 1 and len(set(y)) > 1:
        out["kappa"] = S.cohen_kappa(x, y)["kappa"]
    return out


def evaluate(lab: pd.DataFrame) -> dict:
    """lab: one row per adjudicated record, with SH and the unsealed key columns."""
    d = lab[lab["SH"].isin(["0", "1"])]
    k, n = int((d["SH"] == "1").sum()), int(len(d))
    res = {"n_adjudicated": int(len(lab)), "n_uncertain": int((lab["SH"] == "U").sum()),
           "n_scored": n, "n_confirmed": k,
           "prespecified_criterion": criterion(k, n, PPV_FLOOR),
           "investigator_criterion": criterion(k, n, INVESTIGATOR_PPV_FLOOR)}
    res["by_consensus_group"] = {
        g: {"n": int(len(x)), "human_1": int((x["SH"] == "1").sum()),
            "human_0": int((x["SH"] == "0").sum()), "human_U": int((x["SH"] == "U").sum())}
        for g, x in lab.groupby("consensus_group")}
    res["human_vs_machine_readers"] = {
        "note": "Among the records the classifier called serious harm only; a restricted "
                "population, so these describe the readers and are not general agreement.",
        "reader_A": compare(lab["SH"], lab["reader_A_SH"].astype(str)),
        "reader_B": compare(lab["SH"], lab["reader_B_SH"].astype(str)),
        "consensus": compare(lab["SH"], lab["consensus_SH"].fillna("").astype(str))}
    by_cls = {}
    for c, x in lab.groupby(lab["technology_class_primary"].astype(str).str[:1]):
        xs = x[x["SH"].isin(["0", "1"])]
        kk, nn = int((xs["SH"] == "1").sum()), int(len(xs))
        e = {"n": nn, "n_confirmed": kk}
        if nn:
            e["ppv"], e["lci"], e["uci"] = S.clopper_pearson(kk, nn)
        by_cls[c] = e
    res["ppv_by_class_descriptive"] = by_cls
    # ADDED AFTER THE LABELS WERE RETURNED (8 October 2026): bounds on the records
    # the reader left undecided. A37 sets a U aside; these show how far the
    # estimate could move if every undecided record had gone one way or the other.
    def both(kk, nn):
        return {"prespecified": criterion(kk, nn, PPV_FLOOR),
                "investigator": criterion(kk, nn, INVESTIGATOR_PPV_FLOOR)}
    u = int((lab["SH"] == "U").sum())
    blank = int((lab["SH"] == "").sum())
    res["n_unlabelled"] = blank
    res["bounds_added_after_labels"] = {
        "label": "Not part of A37's design; added after the labels were returned. Bounds, "
                 "not estimates.",
        "undecided_all_not_confirmed": both(k, n + u + blank),
        "undecided_all_confirmed": both(k + u + blank, n + u + blank)}
    if blank:
        res["bounds_added_after_labels"]["unlabelled_as_1"] = both(k + blank, n + blank)
        res["bounds_added_after_labels"]["unlabelled_as_0"] = both(k, n + blank)
    basis = lab.loc[lab["SH"] == "1", "basis"].str.lower().str.strip()
    res["basis_given"] = {b: int(v) for b, v in basis.value_counts().items()}
    res["n_basis_missing"] = int((basis == "").sum())
    return res


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=LABELLED if os.path.exists(LABELLED) else SHEET)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-unlabelled", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.exists(a.sheet):
        print(f"p05b: no adjudication sheet at {a.sheet}; skipped")
        return 0
    man = json.load(open(MANIFEST, encoding="utf-8"))
    if sha256(KEY) != man["key_sha256"]:
        raise SystemExit("p05b FAILED: the sealed key does not match the hash recorded when the "
                         "sheet was built")
    sheet = read_sheet(a.sheet)
    if (sheet["SH"] == "").all():
        print("p05b: the adjudication sheet holds no labels yet; skipped")
        return 0
    key = pd.read_csv(KEY, dtype=str, keep_default_na=False, na_filter=False)
    problems = []
    if sorted(sheet["adjudication_id"]) != sorted(key["adjudication_id"]):
        problems.append("the table's identifiers do not match the key: missing "
                        f'{sorted(set(key["adjudication_id"]) - set(sheet["adjudication_id"]))}, '
                        f'unexpected {sorted(set(sheet["adjudication_id"]) - set(key["adjudication_id"]))}')
    blank = sheet.loc[sheet["SH"] == "", "adjudication_id"].tolist()
    bad = sheet.loc[sheet["SH"].isna(), ["adjudication_id", "sh_raw"]].values.tolist()
    u_no_note = sheet.loc[(sheet["SH"] == "U") & (sheet["note"] == ""), "adjudication_id"].tolist()
    if blank and not a.allow_unlabelled:
        problems.append(f"SH left blank on {blank}")
    # the reader's copy must carry the instrument's records unaltered, in place
    if os.path.abspath(a.sheet) != os.path.abspath(SHEET) and os.path.exists(SHEET):
        orig = read_sheet(SHEET).set_index("adjudication_id")["record"]
        moved = [i for i, t in zip(sheet["adjudication_id"], sheet["record"])
                 if orig.get(i) != t]
        if moved:
            problems.append(f"record text differs from the blank instrument on {moved}")
    if bad:
        problems.append(f"SH not 1, 0 or U on {bad}")
    if problems:
        raise SystemExit("p05b FAILED, nothing written:\n  " + "\n  ".join(problems))

    lab = sheet.merge(key, on="adjudication_id", validate="one_to_one")
    res = evaluate(lab)
    res = {"amendment": "A37",
           "label": "Human adjudication of every classifier serious-harm call in the validation "
                    "sample, read blind to machine labels. Decided after the A36 verdict; the "
                    "design and this scoring code were fixed before any label was written.",
           "reader": "first author", "sheet": os.path.basename(a.sheet),
           "sheet_sha256": sha256(a.sheet), "key_sha256": man["key_sha256"],
           "u_without_note": u_no_note, "unlabelled": blank, **res}

    for name in ("prespecified_criterion", "investigator_criterion"):
        c = res[name]
        print(f"   {name:<24} PPV {c['estimate']:.3f} ({c['lci']:.3f} to {c['uci']:.3f}), "
              f"floor {c['point_floor']:.2f} / lower bound > {c['lower_bound_floor']:.2f}: "
              f"{'MET' if c['meets_criterion'] else 'NOT MET'}")
    print(f"   {res['n_confirmed']} of {res['n_scored']} confirmed; {res['n_uncertain']} uncertain")
    for g, v in res["by_consensus_group"].items():
        print(f"   {g:<16} n={v['n']:3d}  human 1={v['human_1']:3d}  0={v['human_0']:3d}  "
              f"U={v['human_U']:3d}")
    if u_no_note:
        print(f"   note missing beside U on {u_no_note} (codebook Section 3.0 asks for one)")
    if blank:
        print(f"   UNLABELLED, set aside: {blank}")
    for name, b in res["bounds_added_after_labels"].items():
        if isinstance(b, dict):
            c, i = b["prespecified"], b["investigator"]
            print(f"   bound {name:<28} PPV {c['estimate']:.3f} ({c['lci']:.3f} to "
                  f"{c['uci']:.3f})  0.80 rule {'MET' if c['meets_criterion'] else 'NOT MET'}"
                  f"  0.85 rule {'MET' if i['meets_criterion'] else 'NOT MET'}")
    if a.dry_run:
        print("   dry run: nothing written")
        return 0
    with open(os.path.join(P.NLP(), "HUMAN_ADJUDICATION_SH.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    lab.drop(columns=["sh_raw", "record"]).to_csv(os.path.join(ADJ_DIR, "ADJUDICATION_LABELS.csv"),
                                        index=False, encoding="utf-8")
    print("   -> 08_NLP/HUMAN_ADJUDICATION_SH.json, ADJUDICATION/ADJUDICATION_LABELS.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
