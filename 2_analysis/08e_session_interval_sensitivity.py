"""
08e  Post hoc sensitivity analysis: interval between the two baseline sessions.

Added after co-author review. Baseline assessment spanned two sessions. Diagnosis, clinician-rated
symptoms, and childhood adjustment were assessed at the first; stress, sleep, cognition, functioning,
blood collection, and BMI at the second. The interval is the median date of the second-session
assessments (cognition, PSQI, PSS, blood collection) minus the MADRS date.

Primary response surface models are refit (a) restricted to participants whose sessions were
0 to 30 days apart and (b) in the full sample with adjustment for the interval.

Requires analysis_data.csv and the source file with assessment dates (Combined_BD2_v10).
Output: sensitivity_session_interval.csv
"""
import importlib, sys
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
m7 = importlib.import_module('07_aim2_rsa')
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'data' / 'Combined_BD2_v10_Wolff_Paper1.xlsx'
FIRST = 'madrs_date_of_assessment'
SECOND = ['wrat_date_of_assessment_v1', 'psqi_date_of_assessment', 'pss_chrpss_interview_date', 'biosample_collection_date']

comb = pd.read_excel(RAW, sheet_name=0, usecols=['participant_id', FIRST] + SECOND)
for c in [FIRST] + SECOND:
    comb[c] = pd.to_datetime(comb[c], errors='coerce')
days = comb[SECOND].apply(lambda s: (s - comb[FIRST]).dt.days)
comb['interval_days'] = days.median(axis=1)
a = pd.read_csv(HERE / 'analysis_data.csv').merge(comb[['participant_id', 'interval_days']], on='participant_id', how='left')

iv = a.interval_days.dropna()
print('interval available %d | median %.0f, IQR %.0f to %.0f | 0-30 days: %d (%.1f%%) | > 60 days: %d (%.1f%%)'
      % (len(iv), iv.median(), iv.quantile(.25), iv.quantile(.75), iv.between(0, 30).sum(), 100 * iv.between(0, 30).mean(),
         (iv > 60).sum(), 100 * (iv > 60).mean()))

out = pd.concat([
    m7.run_set(a[a.interval_days.between(0, 30)].reset_index(drop=True), label='E8: sessions 0 to 30 days apart (post hoc)'),
    m7.run_set(a, covs=('age', 'male', 'site', 'interval_days'), label='E8b: + session interval (post hoc)')], ignore_index=True)
out.to_csv(HERE / 'sensitivity_session_interval.csv', index=False)

if __name__ == '__main__':
    pd.set_option('display.width', 250)
    print(out[['label', 'outcome', 'n', 'a1', 'a1_ci_low', 'a1_ci_high', 'a1_q', 'a3', 'a3_ci_low', 'a3_ci_high', 'a3_q',
               'a2_p', 'a4_p']].round(3).to_string(index=False))
