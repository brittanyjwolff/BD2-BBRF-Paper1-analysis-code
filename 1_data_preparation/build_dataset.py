"""
BD2 Paper 1 (BD-I sample): subset, clean, and score the analytic dataset.

Input : data/Combined_BD2_v10_Wolff_Paper1.xlsx (615 participants, wide, baseline)
Output: BD2_Paper1_analytic.xlsx  (Data, Codebook, Descriptives_continuous,
        Descriptives_categorical, Cleaning_log)

All participants are retained. Item-level missing codes are set to missing,
structural skips are filled where the instrument logic defines the answer,
and summary scores use the rules documented in the Codebook sheet.
"""
import re, sys, math
import numpy as np, pandas as pd

from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from vars import REQ

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data' / 'Combined_BD2_v10_Wolff_Paper1.xlsx'
OUT = ROOT / 'outputs' / 'BD2_Paper1_analytic.xlsx'
INTER = ROOT / 'outputs' / '_intermediate'
INTER.mkdir(parents=True, exist_ok=True)

df0 = pd.read_excel(RAW, sheet_name=0)
assert len(df0) == 615 and df0.participant_id.is_unique

# Medication variables. If the medication pipeline output is present (bd2_medication_pipeline.py,
# run with STATUS_METHOD = "dates"), its participant-level variables replace those in the merged
# file, so that current treatment is defined at the baseline visit as in the manuscript.
MEDS = ROOT / 'data' / 'BD2_medication_variables.xlsx'
if MEDS.exists():
    mv = pd.read_excel(MEDS, sheet_name='medication_variables').set_index('participant_id')
    shared = [c for c in mv.columns if c in df0.columns and c not in ('meds', 'med_amount')]
    assert set(df0.participant_id) <= set(mv.index), 'medication file does not cover all participants'
    df0[shared] = mv.loc[df0.participant_id, shared].values
    print(f'Medication variables replaced from {MEDS.name}: {len(shared)} columns')
else:
    print('NOTE: data/BD2_medication_variables.xlsx not found; using the medication variables in the merged file')

ADDED = ['scid_type', 'demo_current_gender_identity', 'socdemo_question_2_think_of_this_l',
         'socdemo_compensation', 'vital_unitstemp', 'pas_v2_30',
         'pmq9_energized', 'pmq9_irritated', 'pmq9_overactive', 'pmq9_consequences',
         'pmq9_restless', 'pmq9_easily_distracted', 'pmq9_talkative',
         'pmq9_argumentative', 'pmq9_racing', 'madrs_reduced_sleep']
KEEP = REQ + [c for c in ADDED if c not in REQ]
missing = [c for c in KEEP if c not in df0.columns]
assert not missing, missing
df = df0[KEEP].copy()

log = []  # (variable, action, n affected, detail)
def L(var, action, n, detail=''):
    log.append(dict(variable=var, action=action, n_affected=int(n), detail=detail))

def to_nan(cols, codes, why):
    for c in cols:
        s = df[c]
        mask = s.isin(codes) | s.astype(str).isin([str(x) for x in codes])
        if mask.sum():
            df.loc[mask, c] = np.nan
            L(c, f'set {sorted(set(s[mask].astype(str)))} to missing', mask.sum(), why)
        df[c] = pd.to_numeric(df[c], errors='coerce') if c not in TEXT else df[c]

TEXT = {'participant_id', 'diff_dy_hr', 'subjects_identified_gender',
        'gender_at_birth_what_was_o', 'psqi_1', 'psqi_3'}

# ------------------------------------------------------------------ generic missing codes
generic = [c for c in KEEP if c not in TEXT]
to_nan(generic, [-777, -333, -555, -3, -99], 'REDCap missing/not-applicable code')

# ------------------------------------------------------------------ demographics
to_nan(['socdemo_earn', 'socdemo_compensation'], [10, 11],
       "10 = Don't know, 11 = No response; not ordinal income bands")
m = df.socdemo_household == 0
df.loc[m, 'socdemo_household'] = np.nan
L('socdemo_household', 'set 0 to missing', m.sum(), 'Item counts household members including self; 0 is invalid')
for c in ['subjects_identified_gender', 'gender_at_birth_what_was_o']:
    before = df[c].copy()
    df[c] = df[c].str.strip().str.capitalize().replace({'Gender non-binary or genderqueer': 'Gender Non-binary or Genderqueer',
                                                       'Transgender man': 'Transgender Man', 'Transgender woman': 'Transgender Woman'})
    n = (before.fillna('') != df[c].fillna('')).sum()
    if n: L(c, 'standardized capitalization', n, 'e.g., "woman" -> "Woman", "female" -> "Female"')

# ------------------------------------------------------------------ education (years)
# Self-report Q3 "highest grade (or year) of regular school completed" is split across 4 branching fields.
raw_ed = df0[['socdemo_highest_grade', 'socdemo_high_school', 'socdemo_college', 'socdemo_graduate_school']].apply(pd.to_numeric, errors='coerce')
raw_ed = raw_ed.where(raw_ed > 0)
yrs_sr = raw_ed.socdemo_highest_grade.combine_first(raw_ed.socdemo_high_school).combine_first(raw_ed.socdemo_college).combine_first(raw_ed.socdemo_graduate_school)
df['edu_years_selfreport'] = yrs_sr
# Interviewer-recorded attainment (demo_school): plausible range and assigned years if needed
# Ranges are deliberately permissive: they catch only clear contradictions (e.g., a 4-year degree with 13 years)
ED = {1: (0, 8, 6), 2: (7, 12, 10), 3: (12, 13, 12), 4: (12, 16, 14), 5: (14, 16, 14), 6: (16, 18, 16), 7: (16, 20, 17), 8: (17, 20, 18)}
lo = df.demo_school.map(lambda k: ED[k][0]); hi = df.demo_school.map(lambda k: ED[k][1]); fb = df.demo_school.map(lambda k: ED[k][2])
ok_interviewer = yrs_sr.between(lo, hi)
# Also accept self-reported years that agree with the participant's own reported degree (socdemo_highest_degree)
DEG = {1: (12, 16), 2: (14, 17), 3: (16, 20), 4: (17, 20), 5: (18, 20), 6: (18, 20), 8: (6, 12)}
deg = pd.to_numeric(df0.socdemo_highest_degree, errors='coerce')
dlo = deg.map(lambda k: DEG.get(k, (np.nan, np.nan))[0]); dhi = deg.map(lambda k: DEG.get(k, (np.nan, np.nan))[1])
ok_degree = yrs_sr.between(dlo, dhi)
ok = ok_interviewer | ok_degree
df['edu_years'] = yrs_sr.where(ok, fb)
df['edu_years_source'] = np.where(ok, 'self-report', np.where(yrs_sr.isna(), 'assigned: self-report missing', 'assigned: self-report inconsistent'))
L('edu_years_selfreport', 'created', yrs_sr.notna().sum(), 'Combined from socdemo_highest_grade / high_school / college / graduate_school (20 = 20+)')
L('edu_years', 'created', df.edu_years.notna().sum(),
  f'Self-reported years kept when consistent with EITHER interviewer-recorded attainment (demo_school) OR own reported degree; otherwise assigned from demo_school '
  f'({(~ok & yrs_sr.notna()).sum()} inconsistent, {yrs_sr.isna().sum()} missing). Assigned values: grade 6 or less = 6, '
  f'grade 7-12 no diploma = 10, HS = 12, part college = 14, 2-yr degree = 14, 4-yr degree = 16, part graduate = 17, graduate degree = 18')

# ------------------------------------------------------------------ labs
def hours(s):
    if pd.isna(s): return np.nan
    m_ = re.match(r'^\s*(-?\d+(?:\.\d+)?)\s*([dHMS])\s*$', str(s))
    if not m_: return np.nan
    return float(m_.group(1)) * {'d': 24, 'H': 1, 'M': 1/60, 'S': 1/3600}[m_.group(2)]
df.insert(df.columns.get_loc('diff_dy_hr') + 1, 'diff_dy_hr_hours', df.diff_dy_hr.map(hours))
L('diff_dy_hr_hours', 'created', df.diff_dy_hr_hours.notna().sum(),
  'Numeric hours parsed from diff_dy_hr (d/H/M/S suffixes). Original string kept.')
n_neg = (df.diff_dy_hr_hours < 0).sum(); n_long = (df.diff_dy_hr_hours > 48).sum()
L('diff_dy_hr_hours', 'FLAG (not changed)', n_neg + n_long,
  f'{n_neg} negative and {n_long} >48 h values; implausible as fasting intervals')
inc = ((df.diff_dy_hr_hours >= 8) & (df.fast_less_than_8_hours == 1)) | ((df.diff_dy_hr_hours < 8) & (df.fast_less_than_8_hours == 0))
L('fast_less_than_8_hours', 'FLAG (not changed)', inc.sum(),
  'Disagrees with diff_dy_hr; fast_8_hr_plus agrees with diff_dy_hr in all cases')
n19 = (df.c_reactive_protein_high_sens_s == 19).sum()
L('c_reactive_protein_high_sens_s', 'FLAG (not changed)', n19, 'Value 19.0 appears to be a top code (identical value; transf = ln(18+1))')

# ------------------------------------------------------------------ vitals
t = df.vital_bodytemp
df.insert(df.columns.get_loc('vital_bodytemp') + 1, 'vital_bodytemp_f',
          np.where(t < 45, t * 9 / 5 + 32, t))
mis = ((df.vital_unitstemp == 1) & (t >= 45)) | ((df.vital_unitstemp == 2) & (t < 45))
L('vital_bodytemp_f', 'created', df.vital_bodytemp_f.notna().sum(),
  f'Values <45 treated as Celsius and converted to F; unit field disagreed with the value for {mis.sum()} records, so value range was used instead')

# ------------------------------------------------------------------ cognition
for c, lim in [('cvlt_cons_raw', 100), ('cvlt_ldfr_tscore', 19), ('cvlt_cons_tscore', 20)]:
    m = df[c] > lim
    if m.sum():
        L(c, f'set {df.loc[m, c].tolist()} to missing', m.sum(), f'Outside possible range (max {lim})')
        df.loc[m, c] = np.nan
L('trailb_trails_b_t_score', 'FLAG (not changed)', (df.trailb_trails_b_t_score == 0).sum(),
  'T = 0; likely discontinuation/floor. Raw time (max 300 s) and z-score unaffected')

# ------------------------------------------------------------------ scoring helpers
def prorated_sum(cols, prop=0.8):
    X = df[cols].apply(pd.to_numeric, errors='coerce')
    k = len(cols); need = math.ceil(prop * k)
    n = X.notna().sum(1)
    s = X.mean(1) * k
    return s.where(n >= need), n

# ------------------------------------------------------------------ YMRS
Y = [c for c in KEEP if c.startswith('ymrs_') and c.endswith('_v2')]
assert len(Y) == 11
df['ymrs_total'], _ = prorated_sum(Y)

# ------------------------------------------------------------------ PMQ-9
P = [c for c in ADDED if c.startswith('pmq9_')]
df['pmq9_total_recalc'], npm = prorated_sum(P)
d = (df.pmq9_total_recalc - df.pmq9_total_score).abs()
L('pmq9_total_recalc', 'created', df.pmq9_total_recalc.notna().sum(),
  f'Prorated sum of 9 items; differs from stored REDCap total for {(d > 1e-9).sum()} participants (stored calc counted missing items as 0)')

# ------------------------------------------------------------------ BPRS
B = {k: 'bprs_chrbprs_' + k for k in
     ['somc', 'anxi', 'emot', 'conc', 'guil', 'tens', 'mann', 'gran', 'depr',
      'host', 'susp', 'hall', 'motr', 'unco', 'unus', 'blun', 'exci', 'diso']}
to_nan(list(B.values()), ['X', -7], 'X / -7 = not assessed')
df['bprs_total_recalc'], _ = prorated_sum(list(B.values()))
d = (df.bprs_total_recalc - df.bprs_total_score).abs()
L('bprs_total_recalc', 'created', df.bprs_total_recalc.notna().sum(),
  f'Prorated (>=15/18 items). Matches stored total for all complete cases: max diff = {d[df[list(B.values())].notna().all(1)].max():.0f}')
sub = {'bprs_anxdep': ['somc', 'anxi', 'guil', 'depr'],
       'bprs_anergia': ['emot', 'motr', 'blun', 'diso'],
       'bprs_thought': ['conc', 'gran', 'hall', 'unus'],
       'bprs_activation': ['tens', 'mann', 'exci'],
       'bprs_hostility': ['host', 'susp', 'unco']}
for k, v in sub.items():
    df[k], _ = prorated_sum([B[i] for i in v])

# ------------------------------------------------------------------ C-SSRS
C = ['cssrs_chrcssrsb_si%dl' % i for i in range(1, 6)]
for c in C:
    df[c] = df[c].map({1: 1, 2: 0})
L('cssrs_chrcssrsb_si1l..si5l', 'recoded yes=1/no=2 -> yes=1/no=0', df[C[0]].notna().sum(), 'Higher = more ideation')
skip = (df[C[1]] == 0)
for c in C[2:]:
    n = (skip & df[c].isna()).sum()
    df.loc[skip & df[c].isna(), c] = 0
L('cssrs_chrcssrsb_si3l..si5l', 'filled 0 where si2 = no', skip.sum(), 'Items 3-5 not asked when item 2 = no (branching logic)')
df['cssrs_si_sum'] = df[C].sum(1, min_count=5)
lvl = df[C].mul([1, 2, 3, 4, 5])
df['cssrs_si_maxlevel'] = lvl.max(1).where(df[C].notna().all(1))

# ------------------------------------------------------------------ FAST
F = ['fast%d' % i for i in range(1, 25)]
df['fast_total'], _ = prorated_sum(F)
fd = {'fast_autonomy': range(1, 5), 'fast_occupational': range(5, 10), 'fast_cognitive': range(10, 15),
      'fast_financial': range(15, 17), 'fast_interpersonal': range(17, 23), 'fast_leisure': range(23, 25)}
for k, r in fd.items():
    df[k], _ = prorated_sum(['fast%d' % i for i in r])

# ------------------------------------------------------------------ PSQI (Buysse et al., 1989)
def tmin(x):
    if pd.isna(x): return np.nan
    if hasattr(x, 'hour'): return x.hour * 60 + x.minute
    m_ = re.match(r'(\d{1,2}):(\d{2})', str(x));  return int(m_.group(1)) * 60 + int(m_.group(2)) if m_ else np.nan
bed = df.psqi_1.map(tmin); rise = df.psqi_3.map(tmin)
tib = ((rise - bed) % 1440) / 60  # hours in bed
tib_raw = tib.copy()
# Bed/rise times were often entered on a 12-hour clock (e.g., bedtime 11:00 meaning 23:00).
tib = tib.where(tib <= 16, tib - 12)   # bedtime entered as AM
tib = tib.where(tib >= 3, tib + 12)    # bedtime entered as AM with late-morning rise
n_fix = ((tib_raw > 16) | (tib_raw < 3)).sum()
still = (tib < 3) | (tib > 16)
tib = tib.where(~still)
q = lambda c: pd.to_numeric(df[c], errors='coerce')
c1 = q('psqi_6')
lat = pd.cut(q('psqi_2'), [-1, 15, 30, 60, np.inf], labels=[0, 1, 2, 3]).astype(float)
c2 = pd.cut(lat + q('psqi_5a'), [-1, 0, 2, 4, 6], labels=[0, 1, 2, 3]).astype(float)
h = q('psqi_4')
c3 = np.select([h >= 7, h >= 6, h >= 5, h < 5], [0, 1, 2, 3], np.nan); c3 = pd.Series(c3, index=df.index).where(h.notna())
eff = 100 * h / tib
c4 = np.select([eff >= 85, eff >= 75, eff >= 65, eff < 65], [0, 1, 2, 3], np.nan); c4 = pd.Series(c4, index=df.index).where(eff.notna())
dist_items = ['psqi_5%s' % l for l in 'bcdefghi']
dist = df[dist_items].apply(pd.to_numeric, errors='coerce')
dsum = dist.sum(1, min_count=8) + q('psqi_5othera').fillna(0)
c5 = pd.cut(dsum, [-1, 0, 9, 18, 27], labels=[0, 1, 2, 3]).astype(float)
c6 = q('psqi_7')
c7 = pd.cut(q('psqi_8') + q('psqi_9'), [-1, 0, 2, 4, 6], labels=[0, 1, 2, 3]).astype(float)
comps = pd.concat([c1, c2, c3, c4, c5, c6, c7], axis=1)
comps.columns = ['psqi_c1_quality', 'psqi_c2_latency', 'psqi_c3_duration', 'psqi_c4_efficiency',
                 'psqi_c5_disturbance', 'psqi_c6_medication', 'psqi_c7_daytime']
for c in comps: df[c] = comps[c]
df['psqi_hours_in_bed'] = tib
df['psqi_sleep_efficiency'] = eff
df['psqi_total'] = comps.sum(1, min_count=7)
L('psqi_hours_in_bed', 'corrected 12-hour clock entries', n_fix,
  'Raw time in bed >16 h had 12 h subtracted, <3 h had 12 h added (bed or rise time entered on 12-hour clock). Affects C4 (efficiency) only')
L('psqi_hours_in_bed', 'set to missing', still.sum(), 'Still <3 h or >16 h after correction; C4 and psqi_total left missing')
L('psqi_c5_disturbance', 'rule', dsum.notna().sum(), 'Item 5j (psqi_5othera) treated as 0 when blank, per Buysse scoring')
nb = (eff > 100).sum()
L('psqi_sleep_efficiency', 'FLAG (not changed)', nb, 'Efficiency >100% (reported sleep exceeds time in bed); scored as C4 = 0')

# ------------------------------------------------------------------ PAS (Cannon-Spoor et al., 1982)
gen_map = {  # REDCap code -> PAS score, from CHLD dictionary
    'pas_education_1': {1: 0, 4: 1, 5: 2, 6: 4, 7: 6},
    'pas_employ_answ_2': {1: 0, 2: 2, 3: 4, 4: 6},
    'pas_worschool_3a': {1: 0, 2: 2, 3: 4, 4: 6},
    'pas_job_or_school_4': {1: 0, 2: 2, 3: 4, 5: 6},
    'pas_estindepence_choices1': {1: 0, 2: 2, 4: 4, 6: 6},
    'pas_galevel1': {1: 0, 3: 2, 5: 4, 7: 6},
    'pas_social_adjustment_12': {1: 0, 3: 1, 5: 2, 6: 3, 7: 4, 9: 5, 10: 6},
    'pas_doi_1': {1: 0, 2: 2, 3: 4, 4: 6},
    'pas_energy_ans_1': {1: 0, 3: 2, 4: 4, 6: 6},
}
for c, mp in gen_map.items():
    new = c + '_score'
    df[new] = df[c].map(mp)
    bad = df[c].notna() & df[new].isna()
    assert bad.sum() == 0, (c, df.loc[bad, c].unique())
L('pas general items', 'created *_score versions', 9, 'Stored REDCap codes converted to 0-6 PAS scores using dictionary labels')
df['pas_v2_30_score'] = df.pas_v2_30.map({1: 2, 4: 3, 5: 4, 8: 5, 9: 6})
period_items = [c for c in KEEP if c.startswith('pas_chrpas_pmod_')]
to_nan(period_items, [9], '9 = N/A')
a3 = df.pas_chrpas_pmod_adult3v1.combine_first(df.pas_chrpas_pmod_adult3v3).combine_first(df.pas_v2_30_score)
df['pas_adult3_combined'] = a3
L('pas_adult3_combined', 'created', a3.notna().sum(), 'Adult social-sexual item: V.1 (ever married), else V.3 (never married 19-29), else V.2 (never married 30+). Versions are mutually exclusive in these data')

periods = {
    'pas_childhood': (1, ['child1', 'child2', 'child3', 'child4']),
    'pas_early_adol': (2, ['adol_early%d' % i for i in range(1, 6)]),
    'pas_late_adol': (3, ['adol_late%d' % i for i in range(1, 6)]),
    'pas_adulthood': (4, ['adult1', 'adult2']),
}
for name, (k, items) in periods.items():
    cols = ['pas_chrpas_pmod_' + i for i in items]
    X = df[cols].copy()
    if name == 'pas_adulthood':
        X['a3'] = df.pas_adult3_combined
    n = X.notna().sum(1)
    score = X.sum(1) / (6 * n)
    admin = df['pas_age_%d' % k] == 1
    rated_not_admin = (~admin) & (df[cols].notna().sum(1) > 0)
    L(name, 'FLAG', rated_not_admin.sum(),
      f'Items rated although period not checked as administered (pas_age_{k} = 0); period score left missing'
      + ('. Separately, the adult social-sexual item (V.1/V.2/V.3) was rated for nearly everyone regardless of whether adulthood was administered' if k == 4 else ''))
    df[name] = score.where(admin & (n >= math.ceil(X.shape[1] / 2)))
G = [c + '_score' for c in gen_map]
nG = df[G].notna().sum(1)
df['pas_general'] = (df[G].sum(1) / (6 * nG)).where(nG >= 5)

# ------------------------------------------------------------------ SCID summary items
scid_p = [c for c in KEEP if re.fullmatch(r'p\d+', c)]
to_nan([c for c in scid_p if c != 'p10'], [4, 5], '4 = ? inadequate information, 5 = not assessed')
to_nan(['a1', 'a2', 'a54'], [4], '4 = ? inadequate information')
current_of = {'p9': 'p8', 'p49': 'p48', 'p53': 'p52', 'p55': 'p54', 'p75': 'p74', 'p118': 'p117'}
for cur, life in current_of.items():
    m = df[cur].isna() & (df[life] == 1)
    df.loc[m, cur] = 1
    L(cur, 'filled 1 (absent) where lifetime = absent', m.sum(), f'Current item only asked when {life} positive')

# ------------------------------------------------------------------ order columns: derived next to sources
def move_after(cols, anchor):
    global df
    rest = [c for c in df.columns if c not in cols]
    i = rest.index(anchor) + 1
    df = df[rest[:i] + cols + rest[i:]]
move_after(['pmq9_energized', 'pmq9_irritated', 'pmq9_overactive', 'pmq9_consequences', 'pmq9_restless',
            'pmq9_easily_distracted', 'pmq9_talkative', 'pmq9_argumentative', 'pmq9_racing', 'pmq9_total_recalc'], 'pmq9_total_score')
move_after(['ymrs_total'], 'ymrs_as_you_look_back_were_ther_v2')
move_after(['bprs_total_recalc'] + list(sub), 'bprs_total_score')
move_after(['cssrs_si_sum', 'cssrs_si_maxlevel'], 'cssrs_chrcssrsb_si5l')
move_after(['fast_total'] + list(fd), 'fast24')
move_after(['psqi_hours_in_bed', 'psqi_sleep_efficiency'] + list(comps.columns) + ['psqi_total'], 'psqi_10e1')
move_after(['pas_v2_30', 'pas_v2_30_score', 'pas_adult3_combined'], 'pas_chrpas_pmod_adult3v3')
move_after(G + list(periods) + ['pas_general'], 'pas_patient')
move_after(['scid_type'], 'med_treatment')
move_after(['madrs_reduced_sleep'], 'madrs_total_score')
move_after(['demo_current_gender_identity'], 'demo_sex_at_birth')
move_after(['socdemo_question_2_think_of_this_l'], 'socdemo_communities')
move_after(['socdemo_compensation'], 'socdemo_earn')
move_after(['edu_years', 'edu_years_selfreport', 'edu_years_source'], 'demo_school')
move_after(['vital_unitstemp'], 'vital_bodytemp_f')

df.to_pickle(INTER / 'clean.pkl')
pd.DataFrame(log).to_pickle(INTER / 'log.pkl')
print(df.shape)
print(pd.DataFrame(log).to_string(max_colwidth=90))
