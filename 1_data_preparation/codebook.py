"""Build Codebook, Descriptives and Cleaning_log sheets and write the analytic workbook."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
INTER = ROOT / 'outputs' / '_intermediate'
ANALYTIC = str(ROOT / 'outputs' / 'BD2_Paper1_analytic.xlsx')

import re, glob
import numpy as np, pandas as pd

df = pd.read_pickle(INTER / 'clean.pkl')
log = pd.read_pickle(INTER / 'log.pkl')

# ---------------------------------------------------------------- dictionary lookup
dicts = []
for f in glob.glob(str(ROOT / 'data' / 'BD2_*DICT*.csv')):
    d = pd.read_csv(f, dtype=str)
    d['nm'] = d.iloc[:, 0].str.strip()
    dicts.append(d)
D = pd.concat(dicts, ignore_index=True)
D = D.rename(columns={'Choices, Calculations, OR Slider Labels': 'ch', 'Field Label': 'lab', 'Field Type': 'ft'})
D['key'] = D.nm.str.replace(r'_{2,}', '_', regex=True)
D = D.drop_duplicates('key').set_index('key')

def clean(s, n=300):
    if pd.isna(s): return ''
    s = re.sub(r'\s+', ' ', str(s)).replace('Â', '').replace('â€¢', '').strip()
    return s if len(s) <= n else s[:n - 1].rstrip() + '…'

def dict_label(v):
    if v in D.index: return clean(D.at[v, 'lab'], 250)
    m = re.match(r'(.+?)_(\d+|333|555|777)$', v)   # checkbox options
    if m and m.group(1) in D.index:
        return clean(D.at[m.group(1), 'lab'], 120)
    return ''

def dict_choices(v):
    if v in D.index:
        ft = str(D.at[v, 'ft'])
        if ft == 'yesno': return '1 = Yes; 0 = No'
        if ft == 'calc': return 'Calculated: ' + clean(D.at[v, 'ch'], 200)
        c = D.at[v, 'ch']
        if pd.notna(c): return clean(str(c).replace(' | ', '; '), 600)
    m = re.match(r'(.+?)_(\d+|333|555|777)$', v)
    if m:
        base = m.group(1); opt = m.group(2)
        cands = D[D.nm.str.replace(r'_{2,}', '_', regex=True) == v]
        if len(cands):
            return f"Checkbox: 1 = selected ({clean(cands.iloc[0]['ch'], 200)}); 0 = not selected"
    return ''

# ---------------------------------------------------------------- manual descriptions
LABS = pd.read_csv(ROOT / 'data' / 'BD2_InauguralRelease_Biosample_LABS_METADATA_20260202.csv')
labmap = {'apolipoprotein_b_s': 'Apolipoprotein B, S', 'c_reactive_protein_high_sens_s': 'C-Reactive Protein, High Sens, S',
          'cholesterol_total_cdc_s': 'Cholesterol, Total, CDC, S', 'hdl_cholesterol_cdc_s': 'HDL Cholesterol, CDC, S',
          'insulin_s': 'Insulin, S', 'ldl_cholesterol': 'LDL Cholesterol', 'ldl_triglycerides': 'LDL Triglycerides',
          'lp_a_cholesterol': 'Lp(a) Cholesterol', 't3_triiodothyronine_total_s': 'T3 (Triiodothyronine), Total, S',
          't4_thyroxine_free_s': 'T4 (Thyroxine), Free, S', 'triglycerides_cdc_s': 'Triglycerides, CDC, S',
          'tsh_sensitive_s': 'TSH, Sensitive, S', 'vldl_cholesterol': 'VLDL cholesterol', 'vldl_triglycerides': 'VLDL triglycerides'}
transf = {'apolipoprotein_b_s': 'NOT transformed (identical to raw)', 'cholesterol_total_cdc_s': 'NOT transformed (identical to raw)',
          'ldl_cholesterol': 'NOT transformed (identical to raw)', 't4_thyroxine_free_s': 'NOT transformed (identical to raw)',
          'hdl_cholesterol_cdc_s': 'ln(x)', 'ldl_triglycerides': 'ln(x)', 'triglycerides_cdc_s': 'ln(x)',
          'vldl_cholesterol': 'ln(x)', 'vldl_triglycerides': 'ln(x)',
          'c_reactive_protein_high_sens_s': 'ln(x + 1); the 17 values of 19.0 were transformed as ln(18 + 1), suggesting a top code',
          'tsh_sensitive_s': 'ln(x + 1)', 'insulin_s': 'ln(x) with values below 1 set to 1 (i.e., ln = 0)',
          't3_triiodothyronine_total_s': 'ln(x) with values below 40 set to 40 (lowest reportable value)',
          'lp_a_cholesterol': 'DICHOTOMIZED: 0 = below reportable range (raw 1.5–2.5), 1 = detectable (raw ≥ 5)'}
M = {}
for k, name in labmap.items():
    r = LABS[LABS['Result Name'] == name].iloc[0]
    M[k] = ('Labs', f"{name} ({r['Unit']}); Mayo lowest reportable value = {r['Lowest Reportable Range from Mayo']}", 'Continuous', 'Raw value as released. Values below reportable range appear to be imputed at about half the lowest reportable value.')
    M[k + '_transf'] = ('Labs', f"{name}, transformed version as released", 'Continuous', 'Transform verified against raw: ' + transf[k] + '. Transforms are NOT uniform across analytes.')
M.update({
 'fast_less_than_8_hours': ('Labs', 'Fasting flag: blood draw less than 8 h after last meal (as released)', '1 = yes; 0 = no', 'Disagrees with diff_dy_hr for 27 participants; prefer fast_8_hr_plus'),
 'diff_dy_hr': ('Labs', 'Interval between last meal and blood draw, as released (text with d/H/M/S units)', 'Text', 'Original string kept'),
 'diff_dy_hr_hours': ('Labs', 'Interval between last meal and blood draw in hours (derived)', 'Continuous (hours)', 'Parsed from diff_dy_hr. 14 negative and 4 >48 h values left as is and flagged'),
 'fast_8_hr_plus': ('Labs', 'Fasting flag: blood draw 8 h or more after last meal (as released)', '1 = yes; 0 = no', 'Consistent with diff_dy_hr'),
 'subjects_identified_gender': ('Labs / biosample form', 'Gender identity as recorded on biosample form', 'Text', 'Capitalization standardized. Agrees with demo_current_gender_identity for all participants'),
 'gender_at_birth_what_was_o': ('Labs / biosample form', 'Sex at birth as recorded on biosample form', 'Text', 'Capitalization standardized. Agrees with demo_sex_at_birth'),
 'bmi_comb': ('Physical health', 'Body mass index (kg/m²), combining metric (hw_bmi) and imperial (hw_bmi_2) calculations', 'Continuous', 'Verified identical to whichever source BMI was recorded'),
 'vital_bodytemp_f': ('Physical health', 'Body temperature harmonized to °F (derived)', 'Continuous (°F)', 'Values <45 treated as °C and converted; the units field (vital_unitstemp) disagreed with the recorded value for 46 records, so value range was used'),
 'pss_totalscore': ('Mood / stress', 'Perceived Stress Scale, 14-item version (PSS-14) total; range 0–56, higher = more perceived stress', 'Continuous', 'Sum of 14 items with positively worded items (4, 5, 6, 7, 9, 10, 13) reverse-coded in REDCap. Verified: equals the item sum for all 599 completers. Observed range 2–51'),
 'n_cog_domains': ('Cognition', 'Number of the six cognitive domains with a valid composite', 'Count 0–6', 'From dispersion workbook'),
 'cog_dispersion_isd': ('Cognition', 'PRIMARY LPA INDICATOR. Cognitive dispersion: within-person SD across the six domain composites', 'Continuous', 'Computed when ≥5 of 6 domains present (n = 607); SD with n − 1 denominator'),
 'cog_dispersion_isd_restd': ('Cognition', 'Cognitive dispersion after re-standardizing each domain composite to M = 0, SD = 1 (robustness check)', 'Continuous', 'r = .98 with cog_dispersion_isd'),
 'global_comp_min5': ('Cognition', 'SENSITIVITY LPA INDICATOR. Global cognitive composite (mean of six domains), restricted to ≥5 domains', 'Continuous (z)', 'Use instead of global_comp, which retains 2 participants with only 2–3 domains'),
 'global_comp': ('Cognition', 'Global cognitive composite: mean of available domain composites (no minimum)', 'Continuous (z)', 'Superseded by global_comp_min5 for analysis'),
 'scid_type': ('SCID', 'SCID interview version', 'Numeric code', 'Suicide attempt item asked only for version 6/7; 614 of 615 participants had version 6'),
})
cog_desc = {
 'wrat5_raw': 'WRAT-5 Word Reading raw score', 'wrat_standard': 'WRAT-5 Word Reading standard score (M = 100, SD = 15)',
 'fluency_raw': 'Category fluency (animals) raw', 'fluency_tscore': 'Category fluency T-score',
 'traila_trails_a_raw': 'Trail Making Test A time (s)', 'traila_trails_a_tscore': 'Trail Making Test A T-score',
 'trailb_trails_b_raw': 'Trail Making Test B time (s; max 300)', 'trailb_trails_b_t_score': 'Trail Making Test B T-score (57 values of 0, likely discontinuation)',
 'bvmt1_raw': 'BVMT-R Trial 1 raw', 'bvmt2_raw': 'BVMT-R Trial 2 raw', 'bvmt3_raw': 'BVMT-R Trial 3 raw',
 'bvmt_total_raw': 'BVMT-R Trials 1–3 total raw', 'bvmt_total_tscore': 'BVMT-R Trials 1–3 total T-score',
 'wms_ss_raw': 'WMS-III Spatial Span raw', 'wms_ss_tscore': 'WMS-III Spatial Span T-score',
 'wasi_vocab_raw': 'WASI-II Vocabulary raw', 'wasi_matrix_raw': 'WASI-II Matrix Reasoning raw',
 'wasi_vocab_tscore': 'WASI-II Vocabulary T-score', 'wasi_matrix_tscore': 'WASI-II Matrix Reasoning T-score',
 'wasi_fsiq_2': 'WASI-II two-subtest Full Scale IQ',
 'lns_raw': 'Letter-Number Sequencing raw', 'lns_tscore': 'Letter-Number Sequencing T-score',
 'stroop_word_raw': 'Stroop Word raw', 'stroop_color_raw': 'Stroop Color raw', 'stroop_cw_raw': 'Stroop Color-Word raw',
 'stroop_int_raw': 'Stroop interference raw', 'stroop_word_tscore': 'Stroop Word T-score', 'stroop_color_tscore': 'Stroop Color T-score',
 'stroop_cw_tscore': 'Stroop Color-Word T-score', 'stroop_int_tscore': 'Stroop interference T-score',
 'bacs_raw': 'BACS Symbol Coding raw', 'bacs_tscore': 'BACS Symbol Coding T-score',
 'cpt_2d': "CPT-IP d′, 2-digit", 'cpt_3d': "CPT-IP d′, 3-digit", 'cpt_4d': "CPT-IP d′, 4-digit", 'cpt_mean': "CPT-IP mean d′", 'cpt_tscore': 'CPT-IP T-score',
 'speed_process_comp': 'Processing speed domain composite (mean z of fluency, Trails A, BACS)',
 'attent_vigilance_comp': 'Attention/vigilance domain composite (CPT-IP z)', 'work_memory_comp': 'Working memory composite (mean z of LNS, Spatial Span)',
 'verbal_learn_comp': 'Verbal learning composite (CVLT-3 Trials 1–5 z)', 'visual_learn_comp': 'Visual learning composite (BVMT-R Trials 1–3 z)',
 'execut_fun_comp': 'Executive functioning composite (mean z of Trails B, Stroop interference)',
}
cvlt = {'trial1': 'Trial 1', 'trial5': 'Trial 5', 'total': 'Trials 1–5 Total', 'trialb': 'List B', 'sdfr': 'Short-delay free recall',
        'sdcr': 'Short-delay cued recall', 'ldfr': 'Long-delay free recall', 'ldcr': 'Long-delay cued recall', 'sem': 'Semantic clustering',
        'ser': 'Serial clustering', 'prim': 'Primacy %', 'mid': 'Middle region %', 'rec': 'Recency %', 'slope': 'Learning slope', 'cons': 'Across-trial consistency %'}
for k, v in cvlt.items():
    cog_desc[f'cvlt_{k}_raw'] = f'CVLT-3 {v} raw'
    cog_desc[f'cvlt_{k}_tscore'] = (f'CVLT-3 {v} normed score (despite the name, values are scaled scores 1–19' +
                                    ('; Trials 1–5 Total is a standard score' if k == 'total' else '') + ')')
for c in [c for c in df.columns if c.endswith('_zscore')]:
    cog_desc[c] = f'{c.replace("_zscore", "")} standardized to full baseline BD² cognitive sample, higher = better'
for c in [c for c in df.columns if c.startswith('gcs_')]:
    cog_desc[c] = f'Site-calculated T-score ({c.replace("gcs_", "").replace("_", " ")}); -99 set to missing'
for k, v in cog_desc.items():
    M.setdefault(k, ('Cognition', v, 'Continuous', ''))

meds = {'ap': 'antipsychotic', 'ad': 'antidepressant', 'ms': 'mood stabilizer', 'stim': 'stimulant', 'sed_hypn': 'sedative/hypnotic',
        'antichol': 'anticholinergic', 'other_psych': 'other psychotropic', 'nonpsych': 'non-psychiatric medication'}
for t in ['current', 'past']:
    for k, v in meds.items():
        M[f'{t}_med_{k}'] = ('Medications', f'{t.capitalize()} {v} use (derived indicator)', '1 = yes; 0 = no', 'CNMD-coded concomitant medication records, supplemented by free-text medication fields (meds, med_amount); see Combined_BD2_v10 Medication_corrections_log')
    M[f'{t}_any_psych_med'] = ('Medications', f'{t.capitalize()} any psychotropic medication', '1 = yes; 0 = no', '')
    M[f'{t}_lithium'] = ('Medications', f'{t.capitalize()} lithium', '1 = yes; 0 = no', '')

M.update({
 'participant_id': ('Study', 'Participant ID', 'Text', ''),
 'site_code_demo': ('Study', 'Recruitment site', '1 = UCLA; 2 = Johns Hopkins; 3 = UMichigan; 4 = McLean/Brigham; 5 = Mayo Minnesota/Arizona; 6 = UT Houston', ''),
 'psqi_10e1': ('PSQI', 'Bed partner report: other restlessness during sleep, frequency (not scored)', '0 = Not during past month; 1 = <1/week; 2 = 1–2/week; 3 = ≥3/week', 'Not part of PSQI global score'),
 'suicide_pastwk_check_3_2': ('SCID suicide', 'Not in data dictionary', '', 'All values 0; likely an empty export column'),
})
M.update({
 'edu_years': ('Demographics', 'Years of education (ANALYSIS VARIABLE): self-reported years reconciled with interviewer-recorded attainment', 'Continuous (years; 20 = 20+)', 'Self-report kept when consistent with either demo_school or own reported degree; otherwise assigned from demo_school (HS = 12, part college = 14, 2-yr = 14, 4-yr = 16, part grad = 17, grad degree = 18). See edu_years_source'),
 'edu_years_selfreport': ('Demographics', 'Self-reported highest grade/year of regular school completed (socio-demographic Q3), combined across its four branching fields', 'Continuous (years; 20 = 20+)', 'About 5% contradict own degree and interviewer category'),
 'edu_years_source': ('Demographics', 'Source of edu_years value', 'Text', ''),
})
# derived scores
D_ = {
 'ymrs_total': ('YMRS', 'Young Mania Rating Scale total (sum of 11 items; range 0–60)', 'Continuous', 'Items 5, 6, 8, 9 already double-weighted (0–8). Prorated if ≥9 of 11 items present'),
 'pmq9_total_recalc': ('PMQ-9', 'Patient Mania Questionnaire-9 total, recomputed (range 0–27)', 'Continuous', 'Prorated if ≥8 of 9 items; replaces stored pmq9_total_score, which counted missing items as 0'),
 'bprs_total_recalc': ('BPRS', 'BPRS 18-item total, recomputed (range 18–126)', 'Continuous', 'X (not assessed) set to missing; prorated if ≥15 of 18 items. Matches stored total for all complete cases. Not-assessed items are the observation-based ones (emotional withdrawal, tension, mannerisms, motor retardation, blunted affect)'),
 'bprs_anxdep': ('BPRS', 'BPRS Anxiety/Depression: somatic concern + anxiety + guilt + depressive mood (range 4–28)', 'Continuous', 'All items required'),
 'bprs_anergia': ('BPRS', 'BPRS Anergia: emotional withdrawal + motor retardation + blunted affect + disorientation (range 4–28)', 'Continuous', 'All items required'),
 'bprs_thought': ('BPRS', 'BPRS Thought Disturbance: conceptual disorganization + grandiosity + hallucinations + unusual thought content (range 4–28)', 'Continuous', 'All items required'),
 'bprs_activation': ('BPRS', 'BPRS Activation: tension + mannerisms/posturing + excitement (range 3–21)', 'Continuous', 'All items required'),
 'bprs_hostility': ('BPRS', 'BPRS Hostility: hostility + suspiciousness + uncooperativeness (range 3–21)', 'Continuous', 'All items required'),
 'cssrs_si_sum': ('C-SSRS', 'C-SSRS lifetime suicidal ideation: number of ideation items endorsed (0–5)', 'Count', 'Items recoded yes = 1, no = 0; items 3–5 set to 0 when item 2 = no (skip logic). Higher = more ideation'),
 'cssrs_si_maxlevel': ('C-SSRS', 'C-SSRS lifetime ideation severity: highest item endorsed (0 = none, 1 = wish to be dead … 5 = active ideation with plan and intent)', 'Ordinal 0–5', 'Standard C-SSRS severity scoring'),
 'fast_total': ('FAST', 'Functioning Assessment Short Test total (range 0–72; higher = worse functioning)', 'Continuous', 'Prorated if ≥20 of 24 items'),
 'fast_autonomy': ('FAST', 'FAST Autonomy, items 1–4 (0–12)', 'Continuous', 'All items required'),
 'fast_occupational': ('FAST', 'FAST Occupational functioning, items 5–9 (0–15)', 'Continuous', 'Prorated if ≥4 of 5 items'),
 'fast_cognitive': ('FAST', 'FAST Cognitive functioning, items 10–14 (0–15)', 'Continuous', 'Prorated if ≥4 of 5 items'),
 'fast_financial': ('FAST', 'FAST Financial issues, items 15–16 (0–6)', 'Continuous', 'All items required'),
 'fast_interpersonal': ('FAST', 'FAST Interpersonal relationships, items 17–22 (0–18)', 'Continuous', 'Prorated if ≥5 of 6 items'),
 'fast_leisure': ('FAST', 'FAST Leisure time, items 23–24 (0–6)', 'Continuous', 'All items required'),
 'psqi_hours_in_bed': ('PSQI', 'Hours in bed, from bedtime (item 1) to rise time (item 3)', 'Continuous', '242 entries corrected for 12-hour clock entry (e.g., bedtime 11:00 = 23:00)'),
 'psqi_sleep_efficiency': ('PSQI', 'Habitual sleep efficiency (%) = item 4 / hours in bed × 100', 'Continuous', '27 values >100% (reported sleep exceeds time in bed), scored C4 = 0 as per convention'),
 'psqi_c1_quality': ('PSQI', 'Component 1: subjective sleep quality (item 6)', '0–3', 'Buysse et al. (1989)'),
 'psqi_c2_latency': ('PSQI', 'Component 2: sleep latency (item 2 minutes recoded 0–3, plus item 5a, rescored 0–3)', '0–3', 'Buysse et al. (1989)'),
 'psqi_c3_duration': ('PSQI', 'Component 3: sleep duration (item 4: ≥7 h = 0, 6–7 = 1, 5–6 = 2, <5 = 3)', '0–3', 'Buysse et al. (1989)'),
 'psqi_c4_efficiency': ('PSQI', 'Component 4: habitual sleep efficiency (≥85% = 0, 75–84 = 1, 65–74 = 2, <65 = 3)', '0–3', 'Buysse et al. (1989)'),
 'psqi_c5_disturbance': ('PSQI', 'Component 5: sleep disturbances (sum of 5b–5j: 0 = 0, 1–9 = 1, 10–18 = 2, 19–27 = 3)', '0–3', 'Item 5j treated as 0 when blank'),
 'psqi_c6_medication': ('PSQI', 'Component 6: use of sleep medication (item 7)', '0–3', 'Buysse et al. (1989)'),
 'psqi_c7_daytime': ('PSQI', 'Component 7: daytime dysfunction (items 8 + 9 rescored 0–3)', '0–3', 'Buysse et al. (1989)'),
 'psqi_total': ('PSQI', 'PSQI global score (sum of 7 components; range 0–21; >5 = poor sleep)', 'Continuous', 'All 7 components required (standard; not prorated)'),
 'pas_v2_30_score': ('PAS', 'Adult social-sexual item V.2 (never married, over 30), converted to PAS score 2–6', '2–6', 'Stored codes 1/4/5/8/9 = scores 2/3/4/5/6'),
 'pas_adult3_combined': ('PAS', 'Adult social-sexual item: whichever version applies (V.1 ever married, V.3 never married 19–29, V.2 never married 30+)', '0–6', 'Versions are mutually exclusive. Note: V.1 offers only 0–3 in this REDCap build'),
 'pas_childhood': ('PAS', 'PAS Childhood (≤11) score: sum of rated items / (6 × number rated); range 0–1, higher = poorer adjustment', 'Continuous 0–1', 'Scored only if period marked administered (pas_age_1 = 1) and ≥ half of items rated'),
 'pas_early_adol': ('PAS', 'PAS Early adolescence (12–15) score; range 0–1', 'Continuous 0–1', 'Scored only if pas_age_2 = 1 and ≥3 of 5 items rated'),
 'pas_late_adol': ('PAS', 'PAS Late adolescence (16–18) score; range 0–1', 'Continuous 0–1', 'Scored only if pas_age_3 = 1 and ≥3 of 5 items rated'),
 'pas_adulthood': ('PAS', 'PAS Adulthood (19+) score (sociability, peer relationships, social-sexual item); range 0–1', 'Continuous 0–1', 'Scored only if pas_age_4 = 1 and ≥2 of 3 items rated'),
 'pas_general': ('PAS', 'PAS General section score (9 items); range 0–1', 'Continuous 0–1', 'Uses *_score versions of general items; ≥5 of 9 items rated'),
}
M.update(D_)
gen_lab = {'pas_education_1': 'Education', 'pas_employ_answ_2': 'Employment/school before onset', 'pas_worschool_3a': 'Speed of change in work/school performance',
           'pas_job_or_school_4': 'Job/school change before onset', 'pas_estindepence_choices1': 'Establishment of independence',
           'pas_galevel1': 'Highest level of functioning', 'pas_social_adjustment_12': 'Social-personal adjustment', 'pas_doi_1': 'Degree of interest in life',
           'pas_energy_ans_1': 'Energy level'}
for k, v in gen_lab.items():
    M[k + '_score'] = ('PAS', f'PAS General: {v}, converted to PAS score 0–6 (higher = poorer)', '0–6', f'Converted from stored REDCap code in {k}')
    M[k] = ('PAS', f'PAS General: {v} (stored REDCap CODE, not the PAS score; use {k}_score)', 'REDCap code -> PAS score: ' + dict_choices(k), '')

# SCID p-item labels with parent disorder for "current" items
parent_label = {}
last = None
for i in range(8, 123):
    v = f'p{i}'
    if v in D.index:
        lab = clean(D.at[v, 'lab'])
        if 'Current in Past' in lab or 'Current or most recent' in lab:
            parent_label[v] = f'{lab.strip("* ")} — {last}'
        else:
            last = lab.replace(' (Lifetime Prevalence)', '').replace('Disorder Disorder', 'Disorder')
            parent_label[v] = lab
SCID_CODING = '1 = absent; 2 = subthreshold; 3 = threshold (4 = ? and 5 = not assessed set to missing)'

def domain(v):
    for p, d_ in [('demo_', 'Demographics'), ('socdemo_', 'Socio-demographics'), ('site_', 'Study'), ('participant', 'Study'),
                  ('vital_', 'Physical health'), ('phq9', 'PHQ-9'), ('pmq9', 'PMQ-9'), ('ymrs', 'YMRS'), ('madrs', 'MADRS'),
                  ('bprs', 'BPRS'), ('cssrs', 'C-SSRS'), ('fast', 'FAST'), ('psqi', 'PSQI'), ('pas_', 'PAS'),
                  ('suicide', 'SCID suicide'), ('psych_inpt', 'SCID'), ('med_treatment', 'SCID'), ('med_hx', 'Medical history'),
                  ('smok', 'Smoking'), ('bipolarcare', 'Bipolar care')]:
        if v.startswith(p): return d_
    if re.fullmatch(r's\d+_yn', v): return 'SCID screening'
    if re.fullmatch(r'[ap]\d+', v): return 'SCID'
    return ''

rows = []
for i, v in enumerate(df.columns, 1):
    s = df[v]
    if v in M:
        dom, desc, coding, note = M[v]
    else:
        dom, desc, coding, note = domain(v), dict_label(v), dict_choices(v), ''
    if v in D.index and str(D.at[v, 'ft']) == 'checkbox':
        desc = clean(D.at[v, 'lab'], 120).rstrip(':') + ' — ' + re.sub(r'^\d+,\s*', '', clean(D.at[v, 'ch'], 200))
        coding = '1 = selected; 0 = not selected'
    if v.startswith('pas_age_'):
        desc = 'PAS life period marked as administered (period ends ≥1 year before onset) — ' + re.sub(r'^\d+,\s*', '', clean(D.at[v, 'ch'], 120)).rstrip('_ :')
    if v == 'ymrs_were_you_annoyed_about_thi_v2':
        coding = '0 = absent; 2 = subjectively increased; 4 = irritable at times; 6 = frequently irritable; 8 = hostile (data use standard 0/2/4/6/8; dictionary lists "1" for the second option)'
    if v in parent_label:
        desc = parent_label[v]; coding = SCID_CODING if v != 'p10' else '1 = Manic; 2 = Hypomanic; 3 = Depressed; 4 = Unspecified'
        dom = 'SCID diagnosis (DSM-5)'
        if v in ['p49', 'p53', 'p55', 'p75', 'p118']:
            note = 'Set to 1 (absent) when the lifetime diagnosis is absent (item only asked if lifetime positive)'
        if v in ['p102', 'p104', 'p106', 'p109']:
            note = 'Eating disorder module "not assessed" for ~582 participants; mostly missing'
    if v in ['a1', 'a2', 'a54']:
        dom = 'SCID mood items'; coding = '1 = absent/false; 2 = subthreshold; 3 = threshold/true (4 = ? set to missing)'
    if v.startswith('cssrs_chrcssrsb_si'):
        coding = '1 = Yes; 0 = No (RECODED from 1 = Yes, 2 = No)'
        if v[-2] in '345': note = 'Set to 0 when item 2 = No (not asked)'
    if v.startswith('bprs_chrbprs_'):
        coding = '1 = not present … 7 = extremely severe (X = not assessed set to missing)'
    if v.startswith('pas_chrpas_pmod_'):
        note = (note + '; ' if note else '') + '9 = N/A set to missing'
        if not coding: coding = '0–6, higher = poorer adjustment'
    if v == 's12_yn': note = 'Eating screen; asked of only 104 participants (branching)'
    if v == 'p8': note = 'All 615 participants = 3 (threshold): BD-I confirmed for full sample'
    if v.startswith('suicide_pastwk_check_') and v.split('_')[-1] in ('7', '5') or v == 'suicide_pastwk_check_3_2':
        note = 'All values 0; not in data dictionary. Likely an empty export column'
    if v == 'suicide_pastwk_check_1': desc, coding = 'Past-week suicidal ideation: with suicide intent', '1 = checked; 0 = not'
    if v == 'suicide_pastwk_check_2': desc, coding = 'Past-week suicidal ideation: with suicide plan', '1 = checked; 0 = not'
    if v == 'suicide_pastwk_check_3': desc, coding = 'Past-week suicidal ideation: with access to chosen method', '1 = checked; 0 = not'
    if v in ('socdemo_earn', 'socdemo_compensation'): note = "10 (Don't know) and 11 (No response) set to missing"
    if v in ('socdemo_communities', 'socdemo_question_2_think_of_this_l'): coding = '0 (lowest) to 10 (highest standing)'
    if v == 'socdemo_household': note = '0 set to missing (n = 4)'
    if v == 'pmq9_total_score': note = 'Stored REDCap total; counts missing items as 0. Use pmq9_total_recalc'
    if v == 'bprs_total_score': note = 'Stored REDCap total; blank if any item missing. Use bprs_total_recalc'
    if v == 'vital_bodytemp': note = 'Mixed °C and °F as recorded. Use vital_bodytemp_f'
    if v == 'vital_unitstemp': note = 'Unreliable: disagrees with recorded value for 46 records'
    if v == 'demo_ages_18_76': note = 'Observed range 18–81'
    for flag in ['cvlt_cons_raw', 'cvlt_ldfr_tscore', 'cvlt_cons_tscore']:
        if v == flag: note = (note + '; ' if note else '') + 'One out-of-range value set to missing (see Cleaning_log)'
    if v in ('ymrs_total', 'pmq9_total_recalc', 'bprs_total_recalc', 'cssrs_si_sum', 'cssrs_si_maxlevel', 'fast_total', 'psqi_total') or v.startswith(('bprs_a', 'bprs_t', 'bprs_h', 'fast_a', 'fast_o', 'fast_c', 'fast_f', 'fast_i', 'fast_l', 'pas_childhood', 'pas_early', 'pas_late', 'pas_adulthood', 'pas_general', 'psqi_c', 'psqi_hours', 'psqi_sleep', 'pas_adult3', 'pas_v2_30_score', 'diff_dy_hr_hours', 'vital_bodytemp_f', 'edu_years')) or v.endswith('_score') and v.startswith('pas_'):
        origin = 'Derived'
    elif v in ('madrs_reduced_sleep', 'scid_type', 'demo_current_gender_identity', 'socdemo_question_2_think_of_this_l', 'socdemo_compensation', 'vital_unitstemp', 'pas_v2_30') or (v.startswith('pmq9_') and v not in ('pmq9_total_score', 'pmq9_total_recalc')):
        origin = 'Added (not on original list)'
    else:
        origin = 'Original'
    rows.append(dict(Order=i, Variable=v, Origin=origin, Domain=dom, Description=desc, Coding=coding,
                     Scoring_or_cleaning_notes=note, N_valid=int(s.notna().sum()), N_missing=int(s.isna().sum())))
CB = pd.DataFrame(rows)

# ---------------------------------------------------------------- descriptives
def value_labels(v, coding):
    lab = {}
    for part in re.split(r';\s*', coding or ''):
        m = re.match(r'^\s*(-?\d+)\s*[,=]\s*(.+)$', part)
        if m: lab[float(m.group(1))] = m.group(2).strip()
    return lab

cont, cat = [], []
for _, r in CB.iterrows():
    v = r.Variable; s = df[v]
    if v == 'participant_id' or s.dtype == object and v not in ('bprs_chrbprs_emot',):
        if v in ('subjects_identified_gender', 'gender_at_birth_what_was_o'):
            vc = s.value_counts()
            for k, n in vc.items():
                cat.append(dict(Variable=v, Domain=r.Domain, Value=k, Label=k, n=int(n), pct_of_valid=round(100 * n / s.notna().sum(), 1), N_valid=r.N_valid, N_missing=r.N_missing))
        continue
    s = pd.to_numeric(s, errors='coerce')
    nun = s.nunique()
    is_cat = (nun <= 12 and not r.Variable.startswith(('psqi_hours', 'psqi_sleep', 'pas_child', 'pas_early', 'pas_late', 'pas_adulthood', 'pas_general'))
              and r.Domain not in ('Labs', 'Cognition') and v not in ('ymrs_total', 'bprs_anergia', 'bprs_thought', 'bprs_activation', 'bprs_hostility', 'fast_financial', 'fast_leisure')) \
             or v in ('site_code_demo', 'demo_school', 'demo_current_employment', 'socdemo_earn', 'socdemo_compensation', 'lp_a_cholesterol_transf',
                      'fast_less_than_8_hours', 'fast_8_hr_plus', 'p10')
    if is_cat and nun > 0:
        labs = value_labels(v, r.Coding)
        if v == 'site_code_demo':
            labs = {1: 'UCLA', 2: 'Johns Hopkins', 3: 'UMichigan', 4: 'McLean/Brigham', 5: 'Mayo (MN/AZ)', 6: 'UT Houston'}
        for k, n in s.value_counts().sort_index().items():
            cat.append(dict(Variable=v, Domain=r.Domain, Value=k, Label=labs.get(float(k), ''), n=int(n),
                            pct_of_valid=round(100 * n / s.notna().sum(), 1), N_valid=r.N_valid, N_missing=r.N_missing))
    elif nun > 0:
        cont.append(dict(Variable=v, Domain=r.Domain, Description=r.Description, N_valid=r.N_valid, N_missing=r.N_missing,
                         Mean=s.mean(), SD=s.std(), Median=s.median(), Min=s.min(), Max=s.max()))
CONT = pd.DataFrame(cont); CAT = pd.DataFrame(cat)
for c in ['Mean', 'SD', 'Median', 'Min', 'Max']: CONT[c] = CONT[c].round(3)

# ---------------------------------------------------------------- write
LOG = log.rename(columns=str.capitalize)
README = pd.DataFrame({'BD2 Paper 1 analytic dataset': [
 'Source: Combined_BD2_v10_Wolff_Paper1.xlsx (615 participants, baseline; v9 with medication indicators corrected against free-text medication fields, 13 Oct 2026). All 615 retained; all meet SCID lifetime BD-I (p8 = 3).',
 'Data: retained and derived variables, one row per participant. Derived scores sit next to their source items.',
 'Codebook: every variable with description, coding, scoring/cleaning notes, and N valid/missing. Origin column marks Original / Added / Derived.',
 'Descriptives_continuous and Descriptives_categorical: N, mean, SD, median, range, or frequencies, computed on the cleaned data.',
 'Cleaning_log: every value changed, every structural fill, and every flag left unchanged, with counts.',
 'Proration rule for summed scales: prorated sum (item mean × number of items) when ≥80% of items present; otherwise missing. PSQI requires all 7 components. PAS period scores use the proportion-of-maximum method.',
 'Primary LPA cognitive indicator: cog_dispersion_isd. Sensitivity indicator: global_comp_min5.',
 'Reproducible with build_dataset.py then codebook.py.']})

with pd.ExcelWriter(ANALYTIC, engine='openpyxl') as xw:
    README.to_excel(xw, sheet_name='README', index=False)
    df.to_excel(xw, sheet_name='Data', index=False)
    CB.to_excel(xw, sheet_name='Codebook', index=False)
    CONT.to_excel(xw, sheet_name='Descriptives_continuous', index=False)
    CAT.to_excel(xw, sheet_name='Descriptives_categorical', index=False)
    LOG.to_excel(xw, sheet_name='Cleaning_log', index=False)

# formatting
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
wb = load_workbook(ANALYTIC)
hdr = PatternFill('solid', fgColor='DDE4EE')
widths = {'README': {'A': 150}, 'Codebook': {'A': 7, 'B': 34, 'C': 14, 'D': 20, 'E': 60, 'F': 50, 'G': 60, 'H': 9, 'I': 10},
          'Descriptives_continuous': {'A': 34, 'B': 18, 'C': 60}, 'Descriptives_categorical': {'A': 34, 'B': 18, 'D': 45},
          'Cleaning_log': {'A': 34, 'B': 40, 'C': 11, 'D': 110}}
for ws in wb.worksheets:
    for c in ws[1]: c.font = Font(bold=True); c.fill = hdr
    ws.freeze_panes = 'B2' if ws.title in ('Data', 'Codebook') else 'A2'
    for col, w in widths.get(ws.title, {}).items(): ws.column_dimensions[col].width = w
    if ws.title in ('Codebook', 'Cleaning_log', 'README'):
        for row in ws.iter_rows(min_row=2):
            for c in row: c.alignment = Alignment(wrap_text=True, vertical='top')
    if ws.title != 'Data': ws.auto_filter.ref = ws.dimensions
wb.save(ANALYTIC)
print(CB.Origin.value_counts(), len(CONT), CAT.Variable.nunique())
print('no description:', CB[CB.Description == ''].Variable.tolist())
