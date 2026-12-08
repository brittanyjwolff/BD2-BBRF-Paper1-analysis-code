"""
Medication coding with the settings used in the manuscript.

Current treatment = medication active at the baseline visit (SCID interview date), from the
concomitant medication (CNMD) start and stop dates, reconciled against the SCID free-text
medication fields (corrections log). Writes data/BD2_medication_variables.xlsx, which
build_dataset.py then uses in place of the medication variables in the merged file.

Files needed in data/:
  BD2_InauguralRelease_Clinical_CNMD_20260202.csv   raw CNMD export (long format)
  BD2_CNMD_medications_coded_wide.xlsx              medication -> class crosswalk
  Combined_BD2_v11_Wolff_Meds_Edit.xlsx             SCID medication text, SCID date, corrections log

Run:  python code_medications.py            (date-based coding, as in the manuscript)
      python code_medications.py ongoing    (CNMD ongoing-treatment flag; sensitivity coding)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
sys.path.insert(0, str(HERE))
import bd2_medication_pipeline as pl

method = sys.argv[1] if len(sys.argv) > 1 else 'dates'
assert method in ('dates', 'ongoing')
pl.CNMD_FILE = str(DATA / 'BD2_InauguralRelease_Clinical_CNMD_20260202.csv')
pl.CROSSWALK_FILE = str(DATA / 'BD2_CNMD_medications_coded_wide.xlsx')
pl.COHORT_FILE = pl.CORRECTIONS_FILE = str(DATA / 'Combined_BD2_v11_Wolff_Meds_Edit.xlsx')
pl.ADJUDICATIONS_FILE = str(DATA / 'medication_target_adjudications.csv')
pl.ID_COL, pl.BASELINE_DATE_COL = 'participant_id', 'date'
pl.SCID_MEDS_COL, pl.SCID_AMOUNT_COL = 'meds', 'med_amount'
pl.STATUS_METHOD = method
pl.OUTPUT_FILE = str(DATA / 'BD2_medication_variables.xlsx')
try:
    pl.main()
except pl.SetupError as e:
    sys.exit(f'SETUP PROBLEM: {e}')
