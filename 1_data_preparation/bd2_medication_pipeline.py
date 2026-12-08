"""
BD2 BBRF baseline medication coding pipeline
=============================================

Rebuilds every participant-level medication variable in Combined_BD2_v11 from source files:

  Step 1  Map each raw CNMD record to the harmonized class taxonomy (crosswalk)
  Step 2  Decide current / past status for each record
            STATUS_METHOD = "dates"    -> start/stop dates vs the baseline visit date
                                          [primary coding in the manuscript]
            STATUS_METHOD = "ongoing"  -> conmed_ongng (1 current, 0 past)
                                          [sensitivity coding reported in the supplement]
  Step 3  Aggregate to one row per participant (class indicators, lithium, any-psych,
          record counts, codes, names, review flags)
  Step 4  Add cohort participants with no CNMD record (left blank, not 0)
  Step 5  (optional) Apply the SCID free-text reconciliation log (manual decisions, 1,085 cells)
  Step 6  Targeted exposures: GLP-1 receptor agonists, metformin, acamprosate
  Step 7  Write the output workbook

Only two files are required: the CNMD export and the class crosswalk. A participant-level
dataset (for baseline dates, SCID medication text and the full participant list) and the SCID
corrections log are optional. Everything you may need to change is in the EDIT block below.

Requires: Python 3.9 or later, pandas, openpyxl   (pip install pandas openpyxl)
Run from a terminal in the folder containing the files:   python bd2_medication_pipeline.py
"""
import os
import re
import sys
import difflib
try:
    import numpy as np
    import pandas as pd
    import openpyxl  # noqa: F401  (needed to read/write Excel files)
except ImportError as _e:
    print(f"MISSING PACKAGE: {_e}. Install with:  pip install pandas openpyxl")
    if os.name == "nt" and "PROMPT" not in os.environ:
        input("Press Enter to close this window...")
    sys.exit(1)

# =============================================================================
#  EDIT THIS SECTION: file names, column names and options
# =============================================================================
# --- Required ---------------------------------------------------------------
CNMD_FILE = "BD2_InauguralRelease_Clinical_CNMD_20260202.csv"     # raw CNMD export (long format)
CROSSWALK_FILE = "BD2_CNMD_medications_coded_wide.xlsx"           # medication -> class crosswalk

# --- Optional: your participant-level dataset (.xlsx or .csv) ---------------
# Set COHORT_FILE = None to run on the CNMD file alone (participants = those in CNMD).
# Otherwise give the file name and type the column names exactly as they appear in it;
# set any column you don't have to None.
COHORT_FILE = None                 # e.g. "My_BD2_baseline_dataset.xlsx"
COHORT_SHEET = 0                   # sheet name or number (Excel only)
ID_COL = "participant_id"          # participant ID column
BASELINE_DATE_COL = None           # baseline visit date column; required for STATUS_METHOD = "dates"
SCID_MEDS_COL = None               # SCID free-text medication list, e.g. "meds"
SCID_AMOUNT_COL = None             # SCID free-text doses/PRNs, e.g. "med_amount"

# --- Optional: manual SCID free-text corrections log (Brittany's BBRF Paper 1) ---
CORRECTIONS_FILE = None            # e.g. "Combined_BD2_v11_Wolff_Meds_Edit.xlsx"
CORRECTIONS_SHEET = "Medication_corrections_log"

# --- Options --------------------------------------------------------------------
STATUS_METHOD = "ongoing"          # "dates"   = exposure at the baseline visit from start/stop dates
                                   #             (primary coding in the manuscript; needs COHORT_FILE
                                   #             and BASELINE_DATE_COL)
                                   # "ongoing" = CNMD current/past flag (sensitivity coding)
DATE_GRACE_DAYS = 0                # stop dates this many days before baseline still count as current
OUTPUT_FILE = "BD2_medication_variables.xlsx"

# To reproduce the BBRF Paper 1 dataset (Combined_BD2_v11) exactly, use:
#   COHORT_FILE = CORRECTIONS_FILE = "Combined_BD2_v11_Wolff_Meds_Edit.xlsx"
#   BASELINE_DATE_COL = "date"; SCID_MEDS_COL = "meds"; SCID_AMOUNT_COL = "med_amount"
# =============================================================================

# Crosswalk corrections: (conmed_name, normalized "Other" text) -> class code
CROSSWALK_OVERRIDES = {
    (1196, "amiloride"): 8,   # diuretic; one crosswalk row had class 3 (mood stabilizer) in error
}

CLASSES = {1: "ap", 2: "ad", 3: "ms", 4: "stim", 5: "sed_hypn", 6: "antichol",
           7: "other_psych", 8: "nonpsych"}
LITHIUM_CODE = 1147
NO_MEDS_CODE = 1190          # special "NO MEDS" code: not a medication record
# "Other" (1196) nonpsychiatric entries whose stated indication is psychiatric are review-flagged
PSYCH_INDICATION = re.compile(r"bipolar|anxi|insomn|\bmania|mood|akathis", re.I)


class SetupError(Exception):
    pass


def read_table(path, sheet=0):
    if not os.path.exists(path):
        raise SetupError(f"File not found: {path!r}. Put it in this folder ({os.getcwd()}) "
                         f"or edit the file name at the top of the script.")
    return pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_excel(path, sheet_name=sheet)


def load_cohort(raw_ids):
    """Participant list (+ optional baseline date and SCID text) with standard column names."""
    if COHORT_FILE is None:
        if STATUS_METHOD == "dates":
            raise SetupError('STATUS_METHOD = "dates" needs a baseline date: set COHORT_FILE and BASELINE_DATE_COL.')
        print("No COHORT_FILE given: using participants in the CNMD file.")
        return pd.DataFrame({"participant_id": pd.unique(raw_ids), "meds": np.nan, "med_amount": np.nan})
    d = read_table(COHORT_FILE, COHORT_SHEET)
    wanted = {"participant_id": ID_COL, "baseline_date": BASELINE_DATE_COL,
              "meds": SCID_MEDS_COL, "med_amount": SCID_AMOUNT_COL}
    missing = [c for c in wanted.values() if c is not None and c not in d.columns]
    if missing:
        raise SetupError(f"Column(s) {missing} not found in {COHORT_FILE}. Check the column names at the top "
                         f"of the script (they must match exactly, including capitals).")
    if STATUS_METHOD == "dates" and BASELINE_DATE_COL is None:
        raise SetupError('STATUS_METHOD = "dates" needs BASELINE_DATE_COL to be set.')
    out = pd.DataFrame({k: (d[v] if v is not None else np.nan) for k, v in wanted.items()})
    out["participant_id"] = out.participant_id.astype(str).str.strip()
    print(f"Cohort file: {len(out)} participants ({COHORT_FILE})")
    return out


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower() if pd.notna(s) else ""


# ---------------------------------------------------------------------------
# STEP 1  Crosswalk
# ---------------------------------------------------------------------------
def load_records():
    raw = read_table(CNMD_FILE)
    raw["source_row"] = np.arange(len(raw))
    cw = pd.read_excel(CROSSWALK_FILE, sheet_name="Medication Crosswalk")
    raw["k"] = raw.med_other_specify.map(norm)
    cw["k"] = cw.med_other_specify.map(norm)
    rec = raw.merge(cw[["conmed_name", "k", "CNMD_DrugLabel", "OurClassCode", "CodingReviewFlag"]],
                    on=["conmed_name", "k"], how="left").sort_values("source_row")
    for (code, text), cls in CROSSWALK_OVERRIDES.items():
        rec.loc[(rec.conmed_name == code) & (rec.k == text), "OurClassCode"] = cls
    unmatched = rec[rec.conmed_name.notna() & rec.CNMD_DrugLabel.isna()]
    if len(unmatched):
        print(f"WARNING: {len(unmatched)} CNMD records not in crosswalk:")
        print(unmatched[["participant_id", "conmed_name", "med_other_specify"]].to_string())
    # display name: CNMD label for coded drugs, the typed text for "Other" (1196)
    psych_ind = ((rec.conmed_name == 1196) & (rec.OurClassCode == 8)
                 & rec.conmed_ind.astype(str).str.contains(PSYCH_INDICATION))
    rec.loc[psych_ind, "CodingReviewFlag"] = "REVIEW_PSYCHIATRIC_INDICATION_NONPSYCH_DRUG"
    rec["label"] = rec.CNMD_DrugLabel.where(rec.conmed_name != 1196,
                                            rec.med_other_specify.astype(str).str.strip())
    return rec


# ---------------------------------------------------------------------------
# STEP 2  Current / past status
# ---------------------------------------------------------------------------
def assign_status(rec, cohort):
    """Adds rec['status'] ('current' / 'past' / 'after' / NaN = unknown) and rec['date_flag'].

    ongoing : conmed_ongng 1 -> current, 0 -> past (the form's own label; CNMD is a living form,
              so 'past' usually means stopped after baseline, by a later form update).
    dates   : exposure AT THE BASELINE DATE (BASELINE_DATE_COL):
                current = started on/before baseline and (still ongoing, or stopped on/after baseline)
                past    = stopped before baseline
                after   = started after baseline (not baseline exposure; ignored, not unknown)
                unknown = not enough date information (flagged for review)
    """
    rec["status_ongoing"] = rec.conmed_ongng.map({1: "current", 0: "past"})
    rec["date_flag"] = np.nan
    if STATUS_METHOD == "ongoing":
        rec["status"] = rec.status_ongoing
        return rec
    base = cohort.set_index("participant_id")["baseline_date"].pipe(pd.to_datetime, errors="coerce")
    b = rec.participant_id.map(base)
    start = pd.to_datetime(rec.conmed_start, errors="coerce")
    end = pd.to_datetime(rec.conmed_end, errors="coerce")
    grace = pd.Timedelta(days=DATE_GRACE_DAYS)
    ongoing = rec.conmed_ongng == 1
    status = pd.Series(np.nan, index=rec.index, dtype=object)
    flag = pd.Series(np.nan, index=rec.index, dtype=object)
    status[ongoing | (end >= b - grace)] = "current"
    status[end < b - grace] = "past"
    status[start > b] = "after"
    # unclear cases -> unknown + flag
    unk = (rec.conmed_ongng == 0) & end.isna() & ~(start > b)
    status[unk] = np.nan; flag[unk] = "STOPPED_NO_END_DATE"
    flag[start.isna() & status.eq("current")] = "MISSING_START_ASSUMED_BEFORE_BASELINE"
    flag[rec.conmed_ongng.isna() & end.isna() & ~(start > b)] = "STATUS_AND_END_MISSING"
    flag[(end < start)] = "END_BEFORE_START"
    nob = b.isna()
    status[nob] = rec.status_ongoing[nob]; flag[nob] = "NO_BASELINE_DATE_USED_ONGOING_FLAG"
    rec["status"] = status
    rec["date_flag"] = flag
    tab = pd.crosstab(rec.status_ongoing.fillna("unknown"), rec.status.fillna("unknown"))
    print("Record status: conmed_ongng (rows) vs baseline-date rule (columns)")
    print(tab.to_string())
    return rec


# ---------------------------------------------------------------------------
# STEP 3  Participant-level summary
# ---------------------------------------------------------------------------
def summarise(rec):
    rows = []
    for pid, g in rec.groupby("participant_id", sort=False):
        r = {"participant_id": pid, "conmed_yn": g.conmed_yn.dropna().iloc[0] if g.conmed_yn.notna().any() else np.nan}
        named = g[g.conmed_name.notna() & (g.conmed_name != NO_MEDS_CODE)]
        unknown = named[named.status.isna()]
        for tier in ["current", "past"]:
            t = named[named.status == tier]
            for code, short in CLASSES.items():
                present = (t.OurClassCode == code).any()
                uncertain = (unknown.OurClassCode == code).any()
                r[f"{tier}_med_{short}"] = 1 if present else (np.nan if uncertain else 0)
            psych = [r[f"{tier}_med_{CLASSES[c]}"] for c in range(1, 8)]
            r[f"{tier}_any_psych_med"] = 1 if 1 in psych else (np.nan if any(pd.isna(x) for x in psych) else 0)
            li_unc = (unknown.conmed_name == LITHIUM_CODE).any()
            r[f"{tier}_lithium"] = 1 if (t.conmed_name == LITHIUM_CODE).any() else (np.nan if li_unc else 0)
            r[f"{tier}_medication_record_count"] = len(t)
            r[f"{tier}_cnmd_codes"] = ";".join(str(int(x)) for x in sorted(t.conmed_name.unique())) or np.nan
            r[f"{tier}_class_codes"] = ";".join(str(int(x)) for x in sorted(t.OurClassCode.dropna().unique())) or np.nan
            r[f"{tier}_medication_names"] = "; ".join(dict.fromkeys(t.label.dropna())) or np.nan
        r["status_unknown_record_count"] = len(unknown)
        flags = set(named.CodingReviewFlag.dropna())
        if len(unknown):
            flags.add("REVIEW_CURRENT_PAST_STATUS_MISSING")
        r["medication_review_flag"] = ";".join(sorted(flags)) or np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 4 + 5  Cohort merge and SCID free-text reconciliation
# ---------------------------------------------------------------------------
def build_class_variables(cohort, rec):
    s = summarise(rec)
    out = cohort[["participant_id"]].merge(s, on="participant_id", how="left")   # absent from CNMD -> blank
    print(f"Participants in cohort: {len(out)}; with CNMD records: {s.participant_id.nunique()}")
    if CORRECTIONS_FILE is not None:
        log = read_table(CORRECTIONS_FILE, CORRECTIONS_SHEET)
        log = log[log.participant_id.isin(out.participant_id)]
        out = out.set_index("participant_id")
        mismatch = 0
        for _, l in log.iterrows():
            cur = out.at[l.participant_id, l.variable]
            if not ((pd.isna(cur) and pd.isna(l.old)) or cur == l.old):
                mismatch += 1
            out.at[l.participant_id, l.variable] = l.new
        out = out.reset_index()
        print(f"Applied {len(log)} SCID reconciliation changes "
              f"({mismatch} where the starting value differed from the log's 'old' value)")
    return out


# ---------------------------------------------------------------------------
# STEP 6  Targeted exposures: GLP-1, metformin, acamprosate
# ---------------------------------------------------------------------------
GLP1 = {
    "semaglutide": ["semaglutide", "semiglutide", "seamglutide", "ozempi[ck]", "ozemic", "wegovy", "wegovey",
                    "rybelsus", "rybelus"],
    "tirzepatide": ["tirzepatide", "tirzep[ei]tide", "mounjaro", "monjaro", "munjaro", "mounjairo", "zepbound"],
    "liraglutide": ["liraglutide", "victoza", "saxenda"],
    "dulaglutide": ["dulaglutide", "trulicity"],
    "exenatide": ["exenatide", "byetta", "bydureon"],
    "lixisenatide": ["lixisenatide", "adlyxin", "lyxumia"],
    "albiglutide": ["albiglutide", "tanzeum", "eperzan"],
    "orforglipron": ["orforglipron", "foundayo"],
    "insulin degludec/liraglutide": ["xultophy", "ideglira"],
    "insulin glargine/lixisenatide": ["soliqua", "suliqua", "iglarlixi"],
    "retatrutide": ["retatrutide"], "mazdutide": ["mazdutide"], "survodutide": ["survodutide"],
    "cagrilintide/semaglutide": ["cagrisema", "cagrilean"],     # cagrilintide alone is NOT counted
}
METFORMIN = {
    "metformin": ["metformin", "metforman", "metfromin", "metfomin", "metfornin", "glucophage", "glucophag",
                  "glucophase", "glumetza", "fortamet", "riomet"],
    "sitagliptin/metformin": ["janumet", "janumate", "zituvimet"],
    "linagliptin/metformin": ["jentadueto"], "saxagliptin/metformin": ["kombiglyze"],
    "alogliptin/metformin": ["kazano"], "empagliflozin/metformin": ["synjardy"],
    "dapagliflozin/metformin": ["xigduo"], "canagliflozin/metformin": ["invokamet"],
    "ertugliflozin/metformin": ["segluromet"], "empagliflozin/linagliptin/metformin": ["trijardy"],
    "pioglitazone/metformin": ["actoplus"],
}
ACAMPROSATE = {"acamprosate": ["acamprosate", "acamprostate", "acomprosate", "acamposate", "acamprosat",
                               "campral", "campril", "camprall"]}
TARGETS = {"glp1": GLP1, "metformin": METFORMIN, "acamprosate": ACAMPROSATE}
PARTIAL = {"glp1": ["sema", "tirz", "reta", "cagri", "mounj", "ozem", "wegov", "trul"],
           "metformin": ["metf", "glucoph", "glumet", "janum", "synjar"],
           "acamprosate": ["acam", "campr"]}
GENERAL_GLP1 = [r"glp[\s-]?1", r"weight[\s-]*loss\s+(injection|shot)", r"weekly\s+injection", r"peptide",
                r"compound"]
# Misspellings confirmed by manual review (Oct 2026)
REVIEWED_MISSPELLINGS = {
    "monjuaro": ("glp1", "tirzepatide", "Mounjaro"), "monjauro": ("glp1", "tirzepatide", "Mounjaro"),
    "mounjarouin": ("glp1", "tirzepatide", "Mounjaro"), "majoro": ("glp1", "tirzepatide", "Mounjaro"),
    "ozampic": ("glp1", "semaglutide", "Ozempic"), "ozyempic": ("glp1", "semaglutide", "Ozempic"),
    "depbound": ("glp1", "tirzepatide", "Zepbound"), "zepbond": ("glp1", "tirzepatide", "Zepbound"),
    "trucility": ("glp1", "dulaglutide", "Trulicity"),
    "metphormin": ("metformin", "metformin", None), "metformine": ("metformin", "metformin", None),
}
BRANDS = {"ozempi": "Ozempic", "ozemic": "Ozempic", "wegov": "Wegovy", "rybel": "Rybelsus",
          "mounjaro": "Mounjaro", "monjaro": "Mounjaro", "munjaro": "Mounjaro", "mounjairo": "Mounjaro",
          "zepbound": "Zepbound", "trulicity": "Trulicity", "victoza": "Victoza", "saxenda": "Saxenda",
          "byetta": "Byetta", "bydureon": "Bydureon", "glucoph": "Glucophage", "glumetza": "Glumetza",
          "fortamet": "Fortamet", "riomet": "Riomet", "janumet": "Janumet", "synjardy": "Synjardy",
          "campral": "Campral"}
CNMD_GLP1_CATEGORY = re.compile(r"GLP-1:Exenatide/Liraglutide/Seamglutide/Tirzepatide/Dulaglutide/Byetta/"
                                r"Bydureon/Victoza/Saxenda/Trulicity/Ozempic/Wegovy/Mounjaro/Zepbound", re.I)
CNMD_MET_CATEGORY = re.compile(r"Metformin/Metformin Combo/Glucophage/.*?Xigduo XR", re.I)
# Manual adjudications for the targeted exposures are participant-level information and are kept
# with the restricted data, not in this repository. Optional CSV with columns
# participant_id, drug (glp1 / metformin / acamprosate), action (exclude / note), note.
ADJUDICATIONS_FILE = "medication_target_adjudications.csv"
TARGET_EXCLUDE, TARGET_NOTES = set(), {}


def load_adjudications():
    if not os.path.exists(ADJUDICATIONS_FILE):
        return
    for _, a in pd.read_csv(ADJUDICATIONS_FILE).iterrows():
        key = (str(a.participant_id).strip(), str(a.drug).strip())
        if str(a.action).strip() == "exclude":
            TARGET_EXCLUDE.add(key)
        else:
            TARGET_NOTES[key] = str(a.note)
    print(f"Adjudications: {len(TARGET_EXCLUDE)} exclusions, {len(TARGET_NOTES)} notes")


def _brand(text):
    t = text.lower()
    return next((v for k, v in BRANDS.items() if t.startswith(k)), None)


def _label(agent, brand):
    return f"{agent} ({brand})" if brand else agent


def _combine(labels):
    labs = list(dict.fromkeys(labels))
    spec = [l for l in labs if "CNMD category" not in l]
    spec = [l for l in spec if not any(o != l and o.startswith(l + " (") for o in spec)]
    return "; ".join(spec) if spec else labs[0]


def code_targets(df, use_scid):
    fields = {"current_medication_names": ("CNMD current", "current"),
              "past_medication_names": ("CNMD past", "past")}
    if use_scid:
        fields.update({"meds": ("SCID meds", "current"), "med_amount": ("SCID med_amount", "current")})
    hits, review = [], []
    for _, row in df.iterrows():
        pid = row.participant_id
        for field, (source, tier) in fields.items():
            text = row.get(field)
            if pd.isna(text):
                continue
            text = str(text)
            if CNMD_GLP1_CATEGORY.search(text):
                hits.append((pid, "glp1", tier, source, "GLP-1 (CNMD category, agent unspecified)"))
                text = CNMD_GLP1_CATEGORY.sub(" ", text)
            if CNMD_MET_CATEGORY.search(text):
                hits.append((pid, "metformin", tier, source, "metformin (CNMD category, product unspecified)"))
                text = CNMD_MET_CATEGORY.sub(" ", text)
            low, spans = text.lower(), []
            for drug, agents in TARGETS.items():
                for agent, terms in agents.items():
                    for term in terms:
                        for m in re.finditer(r"\b" + term, low):
                            spans.append((m.start(), m.end() + 8))
                            hits.append((pid, drug, tier, source, _label(agent, _brand(m.group(0)))))
            for word, (drug, agent, brand) in REVIEWED_MISSPELLINGS.items():
                for m in re.finditer(r"\b" + word + r"\b", low):
                    spans.append((m.start(), m.end()))
                    hits.append((pid, drug, tier, source, _label(agent, brand)))
            for drug, parts in PARTIAL.items():
                for p in parts:
                    for m in re.finditer(r"\b" + p + r"\w*", low):
                        if not any(a <= m.start() < b for a, b in spans):
                            review.append((pid, drug, field, "partial", m.group(0), text))
            for g in GENERAL_GLP1:
                for m in re.finditer(g, low):
                    review.append((pid, "glp1", field, "general", m.group(0), text))
    hits = pd.DataFrame(hits, columns=["participant_id", "drug", "tier", "source", "agent"])
    hits = hits[[(p, d) not in TARGET_EXCLUDE for p, d in zip(hits.participant_id, hits.drug)]]
    out = pd.DataFrame({"participant_id": df.participant_id})
    for drug in TARGETS:
        for tier in ["current", "past"]:
            g = hits[(hits.drug == drug) & (hits.tier == tier)]
            agents = g.groupby("participant_id").agent.apply(_combine)
            out[f"{drug}_{tier}"] = out.participant_id.isin(agents.index).astype(int)
            out[f"{drug}_{tier}_agent"] = out.participant_id.map(agents)
        src = hits[hits.drug == drug].groupby("participant_id").source.apply(lambda s: "; ".join(dict.fromkeys(s)))
        out[f"{drug}_source"] = out.participant_id.map(src)
    for (pid, drug), note in TARGET_NOTES.items():
        mask = (out.participant_id == pid) & out[f"{drug}_current_agent"].notna()
        out.loc[mask, f"{drug}_current_agent"] += " " + note
    out["glp1_metf_acamp_review_flag"] = out.participant_id.isin([p for p, _ in TARGET_EXCLUDE]).astype(int)
    review = pd.DataFrame(review, columns=["participant_id", "drug", "field", "type", "matched_text", "full_text"])
    return out, review


def fuzzy_candidates(df, fields, cutoff=0.7):
    """Words resembling a target drug name - for manual review when new data arrive."""
    vocab = sorted({re.sub(r"[^a-z]", "", t) for d in TARGETS.values() for ts in d.values() for t in ts
                    if len(re.sub(r"[^a-z]", "", t)) >= 5} | {"ozempic"})
    out = []
    for f in fields:
        for pid, text in zip(df.participant_id, df[f]):
            if pd.isna(text):
                continue
            for w in set(re.findall(r"[a-z]{5,}", str(text).lower())):
                best = difflib.get_close_matches(w, vocab, n=1, cutoff=cutoff)
                if best and w not in vocab:
                    out.append((pid, f, w, best[0]))
    return pd.DataFrame(out, columns=["participant_id", "field", "word", "closest_term"])


# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------
def discordance(rec, cohort):
    """Participant-level comparison: conmed_ongng coding vs baseline-date coding (CNMD only)."""
    a = summarise(rec.assign(status=rec.status_ongoing)).set_index("participant_id")
    b = summarise(rec).set_index("participant_id")
    cols = [c for c in a.columns if c.startswith(("current_med_", "current_any", "current_lithium",
                                                   "past_med_", "past_any", "past_lithium"))]
    rows = []
    for pid in a.index:
        for c in cols:
            x, y = a.at[pid, c], b.at[pid, c]
            if not ((pd.isna(x) and pd.isna(y)) or x == y):
                g = rec[rec.participant_id == pid]
                rows.append((pid, c, x, y,
                             "; ".join(f"{l} [{s1}->{s2 if isinstance(s2, str) else 'unknown'}; "
                                       f"start {st}, end {en}]"
                                       for l, s1, s2, st, en in zip(g.label, g.status_ongoing, g.status,
                                                                    g.conmed_start, g.conmed_end)
                                       if s1 != s2)))
    return pd.DataFrame(rows, columns=["participant_id", "variable", "ongoing_flag_value",
                                       "baseline_date_value", "records_that_changed"])


def main():
    load_adjudications()
    records = load_records()
    cohort = load_cohort(records.participant_id)
    rec = assign_status(records, cohort)
    med = build_class_variables(cohort, rec)
    med = med.merge(cohort[["participant_id", "meds", "med_amount"]], on="participant_id", how="left")
    use_scid = SCID_MEDS_COL is not None or SCID_AMOUNT_COL is not None
    targets, review = code_targets(med, use_scid=use_scid)
    final = med.merge(targets, on="participant_id", how="left")
    order = (["participant_id", "conmed_yn"]
             + [f"current_med_{c}" for c in CLASSES.values()] + ["current_any_psych_med", "current_lithium"]
             + [f"past_med_{c}" for c in CLASSES.values()] + ["past_any_psych_med", "past_lithium"]
             + ["current_medication_record_count", "past_medication_record_count", "status_unknown_record_count",
                "current_cnmd_codes", "current_class_codes", "past_cnmd_codes", "past_class_codes",
                "current_medication_names", "past_medication_names", "meds", "med_amount",
                "medication_review_flag"]
             + [c for c in targets.columns if c != "participant_id"])
    final = final[order]
    fz_fields = ["current_medication_names", "past_medication_names"] + (
        ["meds", "med_amount"] if use_scid else [])
    with pd.ExcelWriter(OUTPUT_FILE) as xw:
        final.to_excel(xw, sheet_name="medication_variables", index=False)
        rec.drop(columns=["k"]).to_excel(xw, sheet_name="coded_long_records", index=False)
        if STATUS_METHOD == "dates":
            disc = discordance(rec, cohort)
            disc.to_excel(xw, sheet_name="discordant_vs_ongoing_flag", index=False)
            print(f"Discordant participant-variable pairs (CNMD only): {len(disc)} "
                  f"across {disc.participant_id.nunique()} participants")
        review.to_excel(xw, sheet_name="target_partial_terms_review", index=False)
        fuzzy_candidates(med, fz_fields).to_excel(xw, sheet_name="target_fuzzy_candidates", index=False)
    print(f"\nWrote {OUTPUT_FILE}  (status={STATUS_METHOD}, SCID text searched={use_scid}, "
          f"corrections log={'yes' if CORRECTIONS_FILE else 'no'})")
    for c in final.columns:
        if pd.api.types.is_numeric_dtype(final[c]) and final[c].dropna().isin([0, 1]).all():
            print(f"  {c:30s} {int(final[c].eq(1).sum()):4d} / {int(final[c].notna().sum())}")
    return final


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # look for files next to the script
    try:
        main()
    except SetupError as e:
        print(f"\nSETUP PROBLEM: {e}")
    finally:
        # keep the window open when the script is started by double-clicking on Windows
        if os.name == "nt" and "PROMPT" not in os.environ:
            input("\nPress Enter to close this window...")
