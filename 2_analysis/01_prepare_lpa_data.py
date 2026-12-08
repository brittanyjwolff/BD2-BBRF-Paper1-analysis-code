"""
Step 1. Build the LPA analysis file from the analytic dataset.

Input : BD2_Paper1_analytic.xlsx (sheet "Data"), produced by build_dataset.py + codebook.py
Output: lpa_data.csv  (participant_id, 8 standardized indicators, raw indicators,
        Aim 2 characterization measures, R3STEP covariates, sensitivity variables)

Indicator decisions (see protocol doc):
  ln hs-CRP, ln fasting insulin (non-fasting set to missing), ln BMI, ApoB,
  ln TSH (0.1 < TSH <= 10 mIU/L; values outside set to missing), cognitive dispersion, PSS-14, PSQI global.
All indicators are z-scored in the full sample before estimation.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'outputs' / 'BD2_Paper1_analytic.xlsx'
OUT = HERE / 'lpa_data.csv'

d = pd.read_excel(SRC, sheet_name='Data')
assert len(d) == 615

out = pd.DataFrame({'participant_id': d.participant_id})

# ---- raw indicators (natural log where prespecified) --------------------------
fasting_insulin = d.insulin_s.where(d.fast_8_hr_plus == 1)          # non-fasting / unknown -> missing
# TSH outside 0.1-10 mIU/L indicates suppressed (hyperthyroid / over-replaced) or overtly hypothyroid status
# rather than variation in thyroid regulation; these values (13 <= 0.1, 5 > 10) are set to missing for TSH only.
tsh = d.tsh_sensitive_s.where((d.tsh_sensitive_s > 0.1) & (d.tsh_sensitive_s <= 10))
raw = pd.DataFrame({
    'crp':        np.log(d.c_reactive_protein_high_sens_s),
    'insulin':    np.log(fasting_insulin),
    'bmi':        np.log(d.bmi_comb),
    'apob':       d.apolipoprotein_b_s,
    'tsh':        np.log(tsh),
    'dispersion': d.cog_dispersion_isd,
    'pss':        d.pss_totalscore,
    'psqi':       d.psqi_total,
})
INDICATORS = list(raw.columns)
for c in INDICATORS:
    out[c + '_raw'] = raw[c]
    out[c] = (raw[c] - raw[c].mean()) / raw[c].std()               # z score

# ---- sensitivity indicators ---------------------------------------------------
g = d.global_comp_min5
out['global_cog'] = (g - g.mean()) / g.std()
ft4 = d.t4_thyroxine_free_s
out['ft4'] = (ft4 - ft4.mean()) / ft4.std()
pc = d.pas_childhood
out['pas_child_z'] = (pc - pc.mean()) / pc.std()
out['tsh_all_winsor'] = np.clip((np.log(d.tsh_sensitive_s) - np.log(d.tsh_sensitive_s).mean()) / np.log(d.tsh_sensitive_s).std(), -3, 3)   # sensitivity: all TSH, winsorized at +/-3 SD
out['crp_gt10'] = (d.c_reactive_protein_high_sens_s > 10).astype(float).where(d.c_reactive_protein_high_sens_s.notna())

# ---- Aim 2 characterization measures ------------------------------------------
out['pas_childhood'] = d.pas_childhood
out['ymrs'] = d.ymrs_total
out['madrs'] = d.madrs_total_score
out['madrs_nosleep'] = d.madrs_total_score - d.madrs_reduced_sleep   # sensitivity: MADRS without the reduced-sleep item
out['bprs'] = d.bprs_total_recalc
out['fast'] = d.fast_total
out['fsiq'] = d.wasi_fsiq_2

# ---- R3STEP covariates ----------------------------------------------------------
out['age'] = d.demo_ages_18_76
out['male'] = (d.demo_sex_at_birth == 2).astype(float)
out['edu_years'] = d.edu_years
hisp = d.demo_ethnicity == 1
races = {'black': 'demo_race_1_1', 'white': 'demo_race_1_2', 'latino_race': 'demo_race_1_3', 'asian': 'demo_race_1_4',
         'nhpi': 'demo_race_1_5', 'aian': 'demo_race_1_6'}
nrace = d[[*races.values()]].sum(1)
re = np.select(
    [hisp | (d.demo_race_1_3 == 1),
     (nrace == 1) & (d.demo_race_1_2 == 1),
     (nrace == 1) & (d.demo_race_1_1 == 1),
     (nrace == 1) & (d.demo_race_1_4 == 1)],
    ['Hispanic/Latino', 'Non-Hispanic White', 'Non-Hispanic Black', 'Non-Hispanic Asian'],
    'Non-Hispanic other/multiracial')
out['race_ethnicity'] = re
for c in ['current_any_psych_med', 'current_med_ap', 'current_med_ad', 'current_med_ms', 'current_lithium']:
    out[c] = d[c]
out['aud_lifetime'] = (d.p48 == 3).astype(float).where(d.p48.notna())
out['cud_lifetime'] = (d.p52 == 3).astype(float).where(d.p52.notna())
out['stim_ud_lifetime'] = (d.p54 == 3).astype(float).where(d.p54.notna())
out['current_smoker'] = (d.smok1 > 0).astype(float).where(d.smok1.notna())
out['site'] = d.site_code_demo

out.to_csv(OUT, index=False)
if __name__ == '__main__':
    print(f'wrote {OUT} ({out.shape[0]} rows, {out.shape[1]} cols)')
    print('indicator N:', out[INDICATORS].notna().sum().to_dict())
    print('any indicator observed:', out[INDICATORS].notna().any(axis=1).sum())
    print(out.race_ethnicity.value_counts().to_dict())
