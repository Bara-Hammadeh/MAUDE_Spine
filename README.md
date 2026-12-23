# Code and data: robotic and navigated pedicle screw placement in MAUDE

Source: openFDA device adverse event endpoint (https://api.fda.gov/device/event.json).
Reports received 1 January 1991 to 31 August 2026. openFDA data version 22 September 2026; final retrieval 5 October 2026.

## Data

| File in `data/` | Content |
|---|---|
| `retrieval_queries.csv` | The 1,288 queries, with the number of records each returned |
| `retrieval_config.yaml` | Retrieval settings, date window, product codes, device names, and screening terms |
| `device_to_class_mapping.csv` | Device and platform names, manufacturers, and technology class |
| `included_report_identifiers.csv` | 5,514 eligible reports and 7 excluded reports linked into an analysed event (5,233 events) |
| `human_review_events.csv` | Sample design (strata and weights) and the rater's answers for 577 events |
| `human_review_report_pairs.csv` | Sample design and the rater's answers for 100 report pairs |
| `a40_scenario_classes.csv` | Class of every event under each Amendment A40 scenario |

## Code

| File in `code/` | Content |
|---|---|
| `ontology.py` | Classification rules |
| `p01_build_cohort.py` | Exclusion and event-linkage algorithms |
| `p02_apply_nlp.py` | Applies the rules to each event |
| `p03_analysis.py`, `statlib.py` | Primary analyses and statistical functions |
| `p05_nlp_validation.py`, `p05b_human_adjudication.py` | Validation of the classifier |
| `p06_sensitivity.py`, `q15_false_high_robustness.py` | Sensitivity and robustness analyses |
| `q16_build_r1_review_workbook.py` | Human review sampling and linkage pair frame |
| `q19_r1_human_review.py` | Human review estimates |
| `q20_r1_computational.py` | Post hoc analyses added at peer review |
| `q29_a40_scenarios.py` | Amendment A40 classification scenarios |
| `paths.py` | Folder layout used by the scripts |

## Running the code

Python 3.12; the Amendment A40 scenarios ran in Python 3.9.0 (NumPy 2.0.2, pandas 2.2.3, SciPy 1.13.1,
statsmodels 0.14.6). Packages are listed in `requirements.txt`.

The scripts are those used in the study (one personal name was replaced). They read and write the study's folder
layout, set in `code/paths.py`, with the scripts in `<project>/17_REPRODUCIBILITY/scripts/`.

## Not included

Report text (public through openFDA), raw query responses, the program that ran the queries and built the input
table, the reviewer's workbooks and free-text notes, the language-model reading scripts, and the scripts that draw
figures and build documents. The scripts therefore do not run from start to finish from this folder alone.
