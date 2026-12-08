"""
Step 11. Exploratory addendum (specified 11 October 2026, after the plan was frozen):
outcome-based resilience.

Resilience index: FAST (z) regressed on biological burden, MADRS, YMRS, age, sex at birth, site;
resilience score = negative residual (positive = better functioning than expected).
Test: coefficient for PAS childhood (z) added to that model (equivalent, by Frisch-Waugh-Lovell,
to regressing the resilience score on PAS residualized for the same covariates).
Prediction: positive PAS coefficient on FAST (poorer childhood adjustment -> poorer functioning
than expected). Two-sided alpha = .05; 95% bootstrap CI (5,000 resamples); complete cases.
Reported in the positive orientation: premorbid adjustment quality (-PAS, z) predicting the
resilience score (better-than-expected functioning). This is algebraically identical (sign flip).

Outputs: exploratory_resilience.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path
from stats_utils import ols, lincom

HERE = Path(__file__).resolve().parent
COVS = ['bio_burden', 'madrs', 'ymrs', 'age', 'male']


def z(s):
    return (s - s.mean()) / s.std()


def design(d, with_pas):
    X = pd.DataFrame({'const': 1.0}, index=d.index)
    for c in COVS:
        X[c] = d[c].astype(float)
    X = pd.concat([X, pd.get_dummies(d['site'].astype(int), prefix='site', drop_first=True, dtype=float)], axis=1)
    if with_pas:
        X['pas'] = d['pas_z']
    return X.loc[:, (X != 0).any()]


a = pd.read_csv(HERE / 'analysis_data.csv')
d = a[['fast', 'pas_childhood', 'site'] + COVS].dropna().copy()
d['fast_z'] = z(d['fast'])
d['pas_z'] = z(d['pas_childhood'])

# resilience index (descriptive)
X0 = design(d, False)
m0 = ols(d['fast_z'].values, X0.values, list(X0.columns))
d['resilience'] = -(d['fast_z'].values - X0.values @ m0['b'].values)

# primary exploratory test
X1 = design(d, True)
m1 = ols(d['fast_z'].values, X1.values, list(X1.columns))
est, se, t, p = lincom(m1, {'pas': 1})

rng = np.random.default_rng(11)
Xv, yv, j = X1.values, d['fast_z'].values, list(X1.columns).index('pas')
boots = np.empty(5000)
for i in range(5000):
    idx = rng.integers(0, len(yv), len(yv))
    boots[i] = np.linalg.lstsq(Xv[idx], yv[idx], rcond=None)[0][j]
lo, hi = np.percentile(boots, [2.5, 97.5])

# check: residual-on-residualized-PAS equals the full-model coefficient
Xc = design(d, False).drop(columns=['bio_burden', 'madrs', 'ymrs'])
Xr = design(d, False)
pas_resid = d['pas_z'].values - Xr.values @ np.linalg.lstsq(Xr.values, d['pas_z'].values, rcond=None)[0]
fwl = np.linalg.lstsq(np.c_[np.ones(len(d)), pas_resid], -d['resilience'].values, rcond=None)[0][1]

r_simple = np.corrcoef(d['resilience'], -d['pas_z'])[0, 1]
out = pd.DataFrame([dict(
    n=len(d), R2_without_pas=m0['r2'], R2_with_pas=m1['r2'], delta_R2=m1['r2'] - m0['r2'],
    b_adjustment_on_resilience=est, se=se, t=t, p=p, boot_ci_low=lo, boot_ci_high=hi,
    fwl_check=fwl, r_resilience_adjustment=r_simple,
    b_bio=m0['b']['bio_burden'], b_madrs=m0['b']['madrs'], b_ymrs=m0['b']['ymrs'])])
out.to_csv(HERE / 'exploratory_resilience.csv', index=False)
print(out.T.round(4).to_string())
print(f"\nPrediction (positive PAS coefficient): {'SUPPORTED' if (est > 0 and p < .05) else 'not supported'}")
