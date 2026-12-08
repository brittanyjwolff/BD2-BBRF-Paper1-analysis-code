"""
stats_utils.py
Small, dependency-light statistics helpers (NumPy/SciPy only): OLS with
conventional standard errors, linear-combination tests, Benjamini-Hochberg FDR,
burden composites, and rank-based inverse normal transformation.
"""
import numpy as np
import pandas as pd
from scipy import stats

BIO = ['crp', 'insulin', 'bmi', 'apob', 'tsh']
PSY = ['dispersion', 'pss', 'psqi']
INDICATORS = BIO + PSY


def composite(df, cols, min_prop=0.6):
    """Mean of standardized indicators; missing unless >= min_prop of them observed."""
    need = int(np.ceil(min_prop * len(cols)))
    m = df[cols].mean(axis=1)
    return m.where(df[cols].notna().sum(axis=1) >= need)


def zscore(s):
    return (s - s.mean()) / s.std()


def rin(s):
    """Rank-based inverse normal transformation (Blom-type, (r - 0.5)/n)."""
    out = s.copy().astype(float)
    m = s.notna()
    out[m] = stats.norm.ppf((stats.rankdata(s[m]) - 0.5) / m.sum())
    return out


def ols(y, X, names):
    """OLS with an intercept already in X. Returns dict with coefficients, covariance, df, R2."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    resid = y - X @ b
    df = n - k
    s2 = resid @ resid / df
    V = s2 * XtX_inv
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return dict(b=pd.Series(b, names), V=pd.DataFrame(V, names, names), df=df, n=n, r2=r2, rss=resid @ resid)


def lincom(fit, weights):
    """Estimate, SE, t, p for a linear combination {name: weight} of coefficients."""
    w = pd.Series(0.0, index=fit['b'].index)
    for k, v in weights.items():
        w[k] = v
    est = float(w @ fit['b'])
    se = float(np.sqrt(w @ fit['V'] @ w))
    t = est / se
    p = 2 * stats.t.sf(abs(t), fit['df'])
    return est, se, t, p


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (q-values); NaN preserved."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    m = ~np.isnan(p)
    pv = p[m]; n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n); res[order] = np.minimum(q, 1)
    out[m] = res
    return out


def f_test_nested(full, reduced, q):
    """F test comparing nested OLS fits (q = number of restrictions)."""
    F = ((reduced['rss'] - full['rss']) / q) / (full['rss'] / full['df'])
    return F, stats.f.sf(F, q, full['df'])
