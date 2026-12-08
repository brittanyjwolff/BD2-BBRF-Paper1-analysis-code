"""
Step 6b. Sensitivity (added 11 Oct 2026 after reviewer-anticipation check; not in frozen plan):
does site account for Aim 1 results?
(1) Variance in each indicator explained by site (eta squared, one-way ANOVA).
(2) H1a: EEE models with 1-3 profiles on indicators centered within site, original and rank-normalized.
(3) H1b: correlation between burden composites after centering within site.
Outputs: sensitivity_site.csv, sensitivity_site_eta.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from scipy.stats import norm, rankdata
from lpa_engine import fit_lpa

HERE = Path(__file__).resolve().parent
I = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
d = pd.read_csv(HERE / 'lpa_data.csv')
a = pd.read_csv(HERE / 'analysis_data.csv')

def rin(s):
    out = s.copy(); m = s.notna()
    out[m] = norm.ppf((rankdata(s[m]) - 0.5) / m.sum())
    return out

center = lambda df, cols: df[cols] - df.groupby('site')[cols].transform('mean')

eta = []
for c in I:
    s = d[[c, 'site']].dropna(); g = [x[c].values for _, x in s.groupby('site')]
    F, p = stats.f_oneway(*g)
    e2 = sum(len(x) * (x.mean() - s[c].mean()) ** 2 for x in g) / ((s[c] - s[c].mean()) ** 2).sum()
    eta.append(dict(indicator=c, n=len(s), eta2=e2, F=F, p=p))
pd.DataFrame(eta).to_csv(HERE / 'sensitivity_site_eta.csv', index=False)

norm_df = pd.concat([rin(d[c]) for c in I], axis=1).assign(site=d.site)
variants = {'site-centered, original': center(d, I).values,
            'site-centered, rank-normalized': center(norm_df, I).values}
rows = []
for name, X in variants.items():
    for K in (1, 2, 3):
        r = fit_lpa(X, K, 'EEE', n_starts=100, n_final=20, seed=600 + K)
        rows.append(dict(variant=name, K=K, n=r.n, LL=r.loglik, BIC=r.bic, aBIC=r.abic, entropy=r.entropy,
                         sizes=np.round(100 * r.sizes_post, 1).tolist(), replicated=f'{r.replicated}/{r.n_final_converged}',
                         psqi_means=np.round(r.mu[:, 7], 2).tolist(), pss_means=np.round(r.mu[:, 6], 2).tolist()))
        print(rows[-1], flush=True)

s = a[['bio_burden', 'psy_burden', 'site']].dropna()
c = center(s, ['bio_burden', 'psy_burden'])
r_w = np.corrcoef(c.bio_burden, c.psy_burden)[0, 1]
rng = np.random.default_rng(62); bs = []
for _ in range(2000):
    i = rng.integers(0, len(c), len(c)); bs.append(np.corrcoef(c.bio_burden.values[i], c.psy_burden.values[i])[0, 1])
rows.append(dict(variant='coupling r, site-centered composites', n=len(s), LL=r_w,
                 BIC=np.percentile(bs, 2.5), aBIC=np.percentile(bs, 97.5)))
pd.DataFrame(rows).to_csv(HERE / 'sensitivity_site.csv', index=False)
print('coupling within site', r_w, np.percentile(bs, [2.5, 97.5]))
