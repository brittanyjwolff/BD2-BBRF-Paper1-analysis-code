"""
Step 12. Supplementary Table S6: full coefficients for the exploratory outcome-based resilience analysis.
Step 1 (expected-functioning model): FAST (z) on biological burden, MADRS, YMRS, age (continuous predictors z),
sex at birth, site. Step 2: premorbid adjustment quality (reversed PAS childhood, z) added.
Standardizing predictors rescales their coefficients only; R2 and the adjustment coefficient match step 11.
Outputs: supp_table_S6_resilience.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from stats_utils import ols, lincom
HERE = Path(__file__).resolve().parent
z = lambda s: (s - s.mean()) / s.std()
a = pd.read_csv(HERE / 'analysis_data.csv')
d = a[['fast', 'pas_childhood', 'site', 'bio_burden', 'madrs', 'ymrs', 'age', 'male']].dropna().copy()
X = pd.DataFrame({'const': 1.0}, index=d.index)
X['Biological burden'] = d['bio_burden']; X['MADRS'] = z(d['madrs']); X['YMRS'] = z(d['ymrs'])
X['Age'] = z(d['age']); X['Male sex at birth'] = d['male'].astype(float)
S = pd.get_dummies(d['site'].astype(int), prefix='site', drop_first=True, dtype=float)
X = pd.concat([X, S], axis=1)
y = z(d['fast']).values
def fit(Xm):
    m = ols(y, Xm.values, list(Xm.columns)); return m
def joint_F(m, names):
    b = m['b'][names].values; V = m['V'].loc[names, names].values
    F = b @ np.linalg.inv(V) @ b / len(names); return F, stats.f.sf(F, len(names), m['df'])
rows = []
for step, Xm in [(1, X), (2, X.assign(**{'Premorbid adjustment (reversed PAS)': -z(d['pas_childhood'])}))]:
    m = fit(Xm)
    for nm in [c for c in Xm.columns if c != 'const' and not c.startswith('site_')]:
        est, se, t, p = lincom(m, {nm: 1})
        rows.append(dict(step=step, predictor=nm, b=est, se=se, t=t, p=p, r2=m['r2'], n=m['n'], df=m['df']))
    F, pF = joint_F(m, list(S.columns))
    rows.append(dict(step=step, predictor=f'Site (joint test, {S.shape[1]} indicators)', b=np.nan, se=np.nan, t=F, p=pF, r2=m['r2'], n=m['n'], df=m['df']))
    if step == 1: m1 = m
    else:
        dR2 = m['r2'] - m1['r2']; Fch = dR2 / ((1 - m['r2']) / m['df']); pch = stats.f.sf(Fch, 1, m['df'])
        rows.append(dict(step=2, predictor='R2 change', b=dR2, se=np.nan, t=Fch, p=pch, r2=m['r2'], n=m['n'], df=m['df']))
out = pd.DataFrame(rows)
boot = pd.read_csv(HERE / 'exploratory_resilience.csv').iloc[0]
out['boot_ci_low'] = np.where(out.predictor.str.startswith('Premorbid'), boot.boot_ci_low, np.nan)
out['boot_ci_high'] = np.where(out.predictor.str.startswith('Premorbid'), boot.boot_ci_high, np.nan)
out.to_csv(HERE / 'supp_table_S6_resilience.csv', index=False)
print(out.round(4).to_string())
