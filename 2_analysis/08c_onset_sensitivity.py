"""
Step 8c (post hoc, added after co-author review). Onset-age sensitivity for the
childhood PAS analyses. Age at first psychiatric onset = PAS date of first onset
minus date of birth (Combined_BD2_v10). Primary RSA models are refit after excluding
participants with onset at or before age 11 (overlapping the PAS childhood period)
and, separately, before age 13. FDR across the six outcomes within each set.
Output: sensitivity_onset.csv
"""
import importlib, sys
import pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
m7 = importlib.import_module('07_aim2_rsa')
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'data' / 'Combined_BD2_v10_Wolff_Paper1.xlsx'
comb = pd.read_excel(RAW, sheet_name=0, usecols=['participant_id', 'pas_date_of_birth', 'pas_date_of_first_onset_of_psy'])
dob = pd.to_datetime(comb.pas_date_of_birth, errors='coerce')
on = pd.to_datetime(comb.pas_date_of_first_onset_of_psy, errors='coerce')
comb['onset_age'] = (on - dob).dt.days / 365.25
a = pd.read_csv(HERE / 'analysis_data.csv').merge(comb[['participant_id', 'onset_age']], on='participant_id', how='left')
print('onset available', a.onset_age.notna().sum(), '| <=11:', (a.onset_age <= 11).sum(), '| <13:', (a.onset_age < 13).sum())
print('onset_age median [IQR]', a.onset_age.median().round(1), a.onset_age.quantile([.25, .75]).round(1).tolist())
out = pd.concat([
    m7.run_set(a[a.onset_age > 11].reset_index(drop=True), label='O1: onset > age 11 (post hoc)'),
    m7.run_set(a[a.onset_age >= 13].reset_index(drop=True), label='O2: onset >= age 13 (post hoc)')], ignore_index=True)
out.to_csv(HERE / 'sensitivity_onset.csv', index=False)
pd.set_option('display.width', 250)
print(out[['analysis', 'label', 'n', 'a1', 'a1_low', 'a1_high', 'a1_q', 'a3', 'a3_low', 'a3_high', 'a3_p', 'a3_q', 'b_B', 'b_B_p', 'b_P', 'b_P_p']].round(3).to_string() if 'a1_low' in out else out.columns.tolist())
# PAS on onset age, descriptive
from scipy import stats
s = a[['pas_childhood', 'onset_age']].dropna(); print('PAS~onset r', stats.pearsonr(s.pas_childhood, s.onset_age), len(s))
