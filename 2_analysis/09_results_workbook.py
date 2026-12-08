"""
Step 9. Collect every results table into BD2_Paper1_results.xlsx (one sheet per table).
"""
import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

HERE = Path(__file__).resolve().parent
OUT = HERE / 'BD2_Paper1_results.xlsx'

RSA_COLS = ['analysis', 'label', 'n', 'R2', 'R2_linear', 'p_quadratic',
            'b_B', 'b_B_p', 'b_P', 'b_P_p', 'b_B2', 'b_BP', 'b_P2',
            'a1', 'a1_se', 'a1_ci_low', 'a1_ci_high', 'a1_p', 'a1_q',
            'a2', 'a2_se', 'a2_ci_low', 'a2_ci_high', 'a2_p', 'a2_q',
            'a3', 'a3_se', 'a3_ci_low', 'a3_ci_high', 'a3_p', 'a3_q',
            'a4', 'a4_se', 'a4_ci_low', 'a4_ci_high', 'a4_p', 'a4_q']


def rsa(df):
    return df[[c for c in RSA_COLS if c in df.columns]]


S1 = pd.DataFrame([
    ('Inflammation', 'hs-CRP (ln)', 'Systemic inflammation', 'Profile-defining (biological)'),
    ('Metabolic regulation', 'Fasting insulin (ln)', 'Insulin/metabolic regulation', 'Profile-defining (biological)'),
    ('Adiposity', 'BMI (ln)', 'Adiposity/metabolic burden', 'Profile-defining (biological)'),
    ('Lipid regulation', 'ApoB', 'Atherogenic lipid burden', 'Profile-defining (biological)'),
    ('Thyroid regulation', 'TSH (ln)', 'Thyroid-axis regulation', 'Profile-defining (biological)'),
    ('Cognitive organization', 'Cognitive dispersion', 'Across-domain intra-individual variability', 'Profile-defining (psychological-cognitive)'),
    ('Stress', 'PSS-14', 'Perceived stress', 'Profile-defining (psychological-cognitive)'),
    ('Sleep', 'PSQI global', 'Sleep quality/disturbance', 'Profile-defining (psychological-cognitive)'),
    ('Overall cognition', 'Global cognitive composite', 'Overall cognitive performance', 'Sensitivity'),
    ('Thyroid regulation', 'Free T4', 'Thyroid hormone level', 'Not retained (see Methods)'),
    ('Premorbid development', 'PAS childhood', 'Premorbid psychosocial adjustment', 'Characterization (primary outcome)'),
    ('Affective symptoms', 'YMRS', 'Current manic symptom severity', 'Characterization'),
    ('Affective symptoms', 'MADRS', 'Current depressive symptom severity', 'Characterization'),
    ('General psychopathology', 'BPRS', 'Broader psychiatric symptom severity', 'Characterization'),
    ('Functioning', 'FAST', 'Functional impairment', 'Characterization'),
    ('Intellectual functioning', 'WASI-II FSIQ', 'Current intellectual functioning', 'Characterization'),
    ('Demographics', 'Age, sex at birth, race/ethnicity, education', 'Demographic characteristics', 'Covariate analysis'),
    ('Treatment', 'Antipsychotic, antidepressant, mood stabilizer, lithium', 'Treatment characteristics', 'Covariate and sensitivity analysis'),
    ('Substance use', 'Lifetime alcohol, cannabis, stimulant use disorder; current smoking', 'Substance-use characteristics', 'Covariate analysis'),
], columns=['Domain', 'Measure', 'Construct represented', 'Analytic role'])

sheets = {
    'S1_measures': (S1, 'Supplementary Table S1. Measures and analytic roles.'),
    'A1_enumeration': (pd.read_csv(HERE / 'enumeration_fits.csv'),
                       'Supplementary Table S2. All 18 latent profile models (1-6 profiles x 3 parameterizations). EEI = equal variances, zero covariances; VVI = free variances, zero covariances; EEE = equal full covariance.'),
    'A1_BLRT': (pd.read_csv(HERE / 'blrt_EEE.csv'), 'Bootstrap likelihood ratio tests (100 draws), shared-covariance (EEE) models. Assumes normal indicators.'),
    'A1_profiles_EEE2': (pd.read_csv(HERE / 'profile_means_EEE_2.csv'), 'Standardized indicator means, 2-profile solution (best BIC).'),
    'A1_profiles_EEE3': (pd.read_csv(HERE / 'profile_means_EEE_3.csv'), 'Standardized indicator means, 3-profile solution.'),
    'A1_profiles_EEE4': (pd.read_csv(HERE / 'profile_means_EEE_4.csv'), 'Standardized indicator means, 4-profile solution.'),
    'A1_H1a': (pd.read_csv(HERE / 'aim1_h1a.csv'), 'H1a: 1-3 profiles on original vs rank-normalized indicators (EEE).'),
    'A1_skew': (pd.read_csv(HERE / 'sensitivity_skew.csv'), 'Profiles (1-3, EEE) after rank-normalizing all indicators and PSQI alone.'),
    'A1_H1b': (pd.read_csv(HERE / 'aim1_h1b.csv'), 'H1b: cross-system coupling vs within-system correlations; bootstrap 95% CIs (2,000).'),
    'A1_correlations': (pd.read_csv(HERE / 'aim1_correlations.csv'), 'Pairwise correlations among the eight indicators (pairwise-complete).'),
    'A1_sens_H1a': (pd.read_csv(HERE / 'aim1_sensitivity_h1a.csv'), 'Sensitivity: H1a with global cognition replacing dispersion, and excluding hs-CRP > 10 mg/L.'),
    'A1_sens_H1b': (pd.read_csv(HERE / 'aim1_sensitivity_h1b.csv'), 'Sensitivity: H1b coupling under the same variants.'),
    'A2_primary_RSA': (rsa(pd.read_csv(HERE / 'aim2_rsa_primary.csv')),
                       'Primary response surface models. Outcomes z-scored; adjusted for age, sex at birth, site. a1/a2 = slope/curvature along concordance; a3/a4 = slope/curvature along discordance (a3 < 0: outcome higher where psychological-cognitive burden exceeds biological). CIs: bootstrap (5,000). q = BH-FDR across six outcomes.'),
    'A2_secondary_RSA': (rsa(pd.read_csv(HERE / 'secondary_rsa.csv')), 'Secondary: psychological-cognitive burden replaced by stress-sleep (S1a) and by cognitive dispersion (S1b).'),
    'A2_secondary_markers': (pd.read_csv(HERE / 'secondary_markers.csv'), 'Supplementary Table S3. Secondary: each biological marker (z) x each outcome (z), adjusted for age, sex, site, antipsychotic, lithium. q = BH-FDR across 30 tests.'),
    'A2_sensitivity_RSA': (rsa(pd.read_csv(HERE / 'sensitivity_rsa.csv')), 'Supplementary Table S4. Sensitivity: E1 medication-adjusted; E2 hs-CRP > 10 excluded; E3 multiple imputation (M = 50, Rubin pooling); E4 MADRS without sleep item.'),
    'Exploratory_resilience': (pd.read_csv(HERE / 'exploratory_resilience.csv'), 'Exploratory addendum (specified 11 Oct 2026, post hoc): Resilience score = functioning better than expected from biological burden, MADRS, YMRS, age, sex, site (negative FAST residual, z units). b_adjustment_on_resilience > 0 = better childhood premorbid adjustment (reversed PAS, z) predicts better-than-expected functioning. CI: bootstrap (5,000).'),
    'Covariates': (pd.read_csv(HERE / 'covariate_analyses.csv'), 'Each burden composite (z) regressed on demographic, treatment, and substance-use variables. Reference race/ethnicity: Non-Hispanic White.'),
}
readme = pd.DataFrame({'sheet': list(sheets), 'contents': [v[1] for v in sheets.values()]})
with pd.ExcelWriter(OUT, engine='openpyxl') as xw:
    readme.to_excel(xw, sheet_name='README', index=False)
    for name, (df, _) in sheets.items():
        df.round(4).to_excel(xw, sheet_name=name, index=False)
wb = load_workbook(OUT)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = PatternFill('solid', fgColor='DDE4EE')
    ws.freeze_panes = 'A2'
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 14
wb['README'].column_dimensions['A'].width = 24
wb['README'].column_dimensions['B'].width = 140
wb.save(OUT)
print('wrote', OUT)
