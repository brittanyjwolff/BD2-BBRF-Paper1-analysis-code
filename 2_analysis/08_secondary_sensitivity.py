"""
Step 8. Prespecified secondary, sensitivity, and covariate analyses.

Secondary
  S1  Response surface models with psychological-cognitive burden replaced by
      (a) a stress-sleep composite (PSS, PSQI) and (b) cognitive dispersion.
  S2  Individual biological markers x outcomes, adjusted for age, sex, site, current
      antipsychotic and lithium use; FDR across all 30 marker-outcome tests.
Sensitivity (primary response surface models)
  E1  + current antipsychotic and lithium use
  E2  excluding hs-CRP > 10 mg/L
  E3  multiple imputation (50 imputations; chained equations), pooled with Rubin's rules
  E4  MADRS without the reduced-sleep item
Covariate analyses
  C1  Each burden composite regressed on demographic, treatment and substance-use variables

Outputs: secondary_rsa.csv, secondary_markers.csv, sensitivity_rsa.csv, covariate_analyses.csv
"""
import importlib
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from rsa import fit_rsa, design, SURFACE
from stats_utils import BIO, PSY, composite, zscore, ols, lincom, bh_fdr

HERE = Path(__file__).resolve().parent
m7 = importlib.import_module('07_aim2_rsa')
OUTCOMES = m7.OUTCOMES
a = pd.read_csv(HERE / 'analysis_data.csv')
BASE = ('age', 'male', 'site')

# ---------------------------------------------------------------- S1: decomposed psychological-cognitive burden
a['stress_sleep'] = zscore(composite(a, ['pss', 'psqi']))
a['dispersion_z'] = zscore(a['dispersion'])
s1 = pd.concat([m7.run_set(a, Pcol='stress_sleep', label='S1a: biological vs stress-sleep'),
                m7.run_set(a, Pcol='dispersion_z', label='S1b: biological vs cognitive dispersion')])
s1.to_csv(HERE / 'secondary_rsa.csv', index=False)

# ---------------------------------------------------------------- S2: individual markers
rows = []
covs = list(BASE) + ['current_med_ap', 'current_lithium']
for o in OUTCOMES:
    for mk in BIO:
        sub = a[[o, mk] + covs].dropna()
        y = zscore(sub[o])
        full_design = design(sub.assign(_none=0.0), mk, '_none', covs)            # B = the marker
        X = full_design.drop(columns=['P', 'B2', 'BP', 'P2'])
        X = X.loc[:, (X != 0).any()]
        f = ols(y.values, X.values, list(X.columns))
        est, se, t, p = lincom(f, {'B': 1})
        rows.append(dict(outcome=OUTCOMES[o], marker=mk, n=len(sub), beta=est, se=se,
                         ci_low=est - stats.t.ppf(.975, f['df']) * se, ci_high=est + stats.t.ppf(.975, f['df']) * se, p=p))
s2 = pd.DataFrame(rows)
s2['q'] = bh_fdr(s2.p.values)
s2.to_csv(HERE / 'secondary_markers.csv', index=False)

# ---------------------------------------------------------------- sensitivity
sens = [m7.run_set(a, covs=BASE + ('current_med_ap', 'current_lithium'), label='E1: + antipsychotic, lithium')]
lpa = pd.read_csv(HERE / 'lpa_data.csv')
m5 = importlib.import_module('05_aim1_tests')
no_crp = m5.build_composites(lpa[lpa.crp_gt10 != 1].reset_index(drop=True))
sens.append(m7.run_set(no_crp, label='E2: hs-CRP > 10 excluded'))
sens.append(m7.run_set(a, outcomes={'madrs_nosleep': 'MADRS without reduced-sleep item'}, label='E4: MADRS no sleep item'))

# E3: multiple imputation
M = 50
site_d = pd.get_dummies(a.site.astype(int), prefix='site', drop_first=True, dtype=float)
imp_cols = BIO + PSY + list(OUTCOMES) + ['age', 'male']
Z = pd.concat([a[imp_cols], site_d], axis=1)
pooled_rows = []
per_imp = {o: [] for o in OUTCOMES}
for m in range(M):
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=15, random_state=m)
    D = pd.DataFrame(imp.fit_transform(Z), columns=Z.columns)
    D['site'] = a.site.values
    D['bio_burden'] = zscore(D[BIO].mean(1)); D['psy_burden'] = zscore(D[PSY].mean(1))
    for o in OUTCOMES:
        r = fit_rsa(D, o, n_boot=0)
        per_imp[o].append({k: (r[k], r[f'{k}_se']) for k in SURFACE})
for o in OUTCOMES:
    row = dict(analysis='E3: multiple imputation (M = 50)', outcome=o, label=OUTCOMES[o], n=len(a))
    for k in SURFACE:
        q = np.array([e[k][0] for e in per_imp[o]]); u = np.array([e[k][1] ** 2 for e in per_imp[o]])
        qbar, W, B = q.mean(), u.mean(), q.var(ddof=1)
        T = W + (1 + 1 / M) * B
        r_ = (1 + 1 / M) * B / W
        dfm = (M - 1) * (1 + 1 / r_) ** 2
        tval = qbar / np.sqrt(T)
        row.update({k: qbar, f'{k}_se': np.sqrt(T), f'{k}_p': 2 * stats.t.sf(abs(tval), dfm)})
    pooled_rows.append(row)
mi = pd.DataFrame(pooled_rows)
for k in SURFACE:
    mi[f'{k}_q'] = bh_fdr(mi[f'{k}_p'].values)
sens.append(mi)
sens = pd.concat(sens, ignore_index=True)
sens.to_csv(HERE / 'sensitivity_rsa.csv', index=False)

# ---------------------------------------------------------------- C1: covariate analyses
re_d = pd.get_dummies(a.race_ethnicity, prefix='re', dtype=float).drop(columns='re_Non-Hispanic White')
cov_df = pd.concat([a, re_d], axis=1)
preds = ['age', 'male'] + list(re_d.columns) + ['edu_years', 'current_med_ap', 'current_med_ad', 'current_med_ms',
         'current_lithium', 'aud_lifetime', 'cud_lifetime', 'stim_ud_lifetime', 'current_smoker']
crow = []
for dv in ('bio_burden', 'psy_burden'):
    sub = cov_df[[dv] + preds].dropna()
    X = pd.concat([pd.Series(1.0, index=sub.index, name='const'), sub[preds]], axis=1)
    f = ols(sub[dv].values, X.values, list(X.columns))
    for pr in preds:
        est, se, t, p = lincom(f, {pr: 1})
        tc = stats.t.ppf(.975, f['df'])
        crow.append(dict(outcome=dv, predictor=pr, n=len(sub), beta=est, ci_low=est - tc * se, ci_high=est + tc * se, p=p, R2=f['r2']))
cov = pd.DataFrame(crow)
cov.to_csv(HERE / 'covariate_analyses.csv', index=False)

if __name__ == '__main__':
    k = ['analysis', 'label', 'n', 'a1', 'a1_p', 'a3', 'a3_p', 'a3_q', 'a4_p', 'p_quadratic']
    print(s1[k].round(3).to_string())
    print(s2.round(3).sort_values('p').head(12).to_string())
    print(sens[[c for c in k if c in sens]].round(3).to_string())
    print(cov.round(3).to_string())
