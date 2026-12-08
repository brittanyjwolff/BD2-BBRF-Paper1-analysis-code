"""
rsa.py
Polynomial regression with response surface analysis (Edwards & Parry, 1993;
Shanock et al., 2010; Humberg et al., 2019).

Model:  Z = b0 + b1*B + b2*P + b3*B^2 + b4*B*P + b5*P^2 + covariates
Surface parameters (B and P on a common standardized metric):
  a1 = b1 + b2        slope along the line of congruence (B = P): both high vs both low
  a2 = b3 + b4 + b5   curvature along the line of congruence
  a3 = b1 - b2        slope along the line of incongruence (B = -P): B > P vs P > B
  a4 = b3 - b4 + b5   curvature along the line of incongruence
Sign convention used here: a3 < 0 means the outcome is higher where P exceeds B.
"""
import numpy as np
import pandas as pd
from stats_utils import ols, lincom, f_test_nested

SURFACE = {'a1': {'B': 1, 'P': 1}, 'a2': {'B2': 1, 'BP': 1, 'P2': 1},
           'a3': {'B': 1, 'P': -1}, 'a4': {'B2': 1, 'BP': -1, 'P2': 1}}


def design(df, Bcol, Pcol, covs):
    """Design matrix: intercept, polynomial terms, covariates (site expanded to dummies)."""
    X = pd.DataFrame({'const': 1.0, 'B': df[Bcol], 'P': df[Pcol]}, index=df.index)
    X['B2'] = X.B ** 2; X['BP'] = X.B * X.P; X['P2'] = X.P ** 2
    for c in covs:
        if c == 'site':
            dummies = pd.get_dummies(df['site'].astype(int), prefix='site', drop_first=True, dtype=float)
            X = pd.concat([X, dummies], axis=1)
        else:
            X[c] = df[c].astype(float)
    return X


def fit_rsa(df, outcome, Bcol='bio_burden', Pcol='psy_burden', covs=('age', 'male', 'site'),
            standardize_outcome=True, n_boot=5000, seed=1):
    cols = [outcome, Bcol, Pcol] + [c for c in covs]
    sub = df[cols].dropna().copy()
    y = sub[outcome]
    if standardize_outcome:
        y = (y - y.mean()) / y.std()
    X = design(sub, Bcol, Pcol, covs)
    X = X.loc[:, (X != 0).any()]                        # drop empty site dummies
    full = ols(y.values, X.values, list(X.columns))
    lin_cols = [c for c in X.columns if c not in ('B2', 'BP', 'P2')]
    lin = ols(y.values, X[lin_cols].values, lin_cols)
    F, pF = f_test_nested(full, lin, 3)
    res = dict(outcome=outcome, n=len(sub), R2=full['r2'], R2_linear=lin['r2'], F_quadratic=F, p_quadratic=pF)
    for k in ('B', 'P', 'B2', 'BP', 'P2'):
        est, se, t, p = lincom(full, {k: 1})
        res.update({f'b_{k}': est, f'b_{k}_se': se, f'b_{k}_p': p})
    for name, w in SURFACE.items():
        est, se, t, p = lincom(full, w)
        res.update({name: est, f'{name}_se': se, f'{name}_p': p})
    if n_boot:
        rng = np.random.default_rng(seed)
        Xv, yv, names = X.values, y.values, list(X.columns)
        W = np.array([[w.get(n_, 0) for n_ in names] for w in SURFACE.values()])
        boots = np.empty((n_boot, 4))
        for i in range(n_boot):
            idx = rng.integers(0, len(yv), len(yv))
            keep = Xv[idx].any(0); keep[0] = True          # a site dummy can be empty in a resample
            b, *_ = np.linalg.lstsq(Xv[idx][:, keep], yv[idx], rcond=None)
            bfull = np.zeros(len(names)); bfull[keep] = b
            boots[i] = W @ bfull
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        for j, name in enumerate(SURFACE):
            res[f'{name}_ci_low'] = lo[j]; res[f'{name}_ci_high'] = hi[j]
    return res
