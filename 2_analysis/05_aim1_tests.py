"""
Step 5. Aim 1 hypothesis tests.
  H1a: best profile solution vs the single-population model (all variances and covariances
       free), on original and on rank-normalized indicators.
  H1b: cross-system coupling: correlation between burden composites vs mean within-system
       indicator correlations, bootstrap 95% CIs (2,000 resamples).
Also builds the burden composites used in Aim 2 (analysis_data.csv).

Inputs : lpa_data.csv, enumeration_models.pkl, sensitivity_skew.csv
Outputs: analysis_data.csv, aim1_h1a.csv, aim1_h1b.csv, aim1_correlations.csv
Run    : python 05_aim1_tests.py
"""
import pickle
import numpy as np, pandas as pd
from pathlib import Path
from stats_utils import BIO, PSY, INDICATORS, composite, zscore, rin
from lpa_engine import fit_lpa

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / 'lpa_data.csv')
fits = pickle.load(open(HERE / 'enumeration_models.pkl', 'rb'))


def build_composites(df, psy=PSY, bio=BIO):
    out = df.copy()
    out['bio_burden_raw'] = composite(out, bio)
    out['psy_burden_raw'] = composite(out, psy)
    out['bio_burden'] = zscore(out.bio_burden_raw)
    out['psy_burden'] = zscore(out.psy_burden_raw)
    return out


def coupling(df, bio=BIO, psy=PSY, B=2000, seed=11):
    """Cross-system composite correlation vs mean within-system indicator correlations."""
    def stats_(x):
        c = x[bio + psy].corr()
        wb = c.loc[bio, bio].values[np.triu_indices(len(bio), 1)].mean()
        wp = c.loc[psy, psy].values[np.triu_indices(len(psy), 1)].mean()
        cross_ind = c.loc[bio, psy].values.mean()
        r = x[['bio_burden_raw', 'psy_burden_raw']].corr().iloc[0, 1]
        return np.array([r, cross_ind, wb, wp, wb - r, wp - r])
    obs = stats_(df)
    rng = np.random.default_rng(seed)
    boots = np.array([stats_(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ['r(bio burden, psy burden)', 'mean cross-system indicator r', 'mean within-biological r',
             'mean within-psychological-cognitive r', 'within-bio minus cross (composites)',
             'within-psy minus cross (composites)']
    return pd.DataFrame({'statistic': names, 'estimate': obs, 'ci_low': lo, 'ci_high': hi})


def h1a(df, indicators, label, seed=0):
    """BIC for 1 vs 2 vs 3 profiles (shared covariance) on original and normalized indicators."""
    rows = []
    for variant, X in [('original', df[indicators].values),
                       ('rank-normalized', pd.concat([rin(df[c]) for c in indicators], axis=1).values)]:
        for K in (1, 2, 3):
            r = fit_lpa(X, K, 'EEE', n_starts=100, n_final=20, seed=seed + 10 * K)
            rows.append(dict(analysis=label, indicators=variant, K=K, LL=r.loglik, BIC=r.bic, aBIC=r.abic,
                             entropy=r.entropy, smallest_pct=100 * r.sizes_post.min(),
                             replicated=f'{r.replicated}/{r.n_final_converged}'))
    t = pd.DataFrame(rows)
    t['best_by_BIC'] = t.groupby('indicators').BIC.transform(lambda s: s == s.min())
    return t


if __name__ == '__main__':
    a = build_composites(d)
    a.to_csv(HERE / 'analysis_data.csv', index=False)
    print('composite N:', a[['bio_burden', 'psy_burden']].notna().sum().to_dict())

    # H1a: primary enumeration already run (02); normalized check run here for the same model family
    t = h1a(d, INDICATORS, 'primary', seed=300)
    t.to_csv(HERE / 'aim1_h1a.csv', index=False)
    print(t.round(2).to_string())

    c = coupling(a)
    c.to_csv(HERE / 'aim1_h1b.csv', index=False)
    print(c.round(3).to_string())
    d[INDICATORS].corr().round(3).to_csv(HERE / 'aim1_correlations.csv')
