"""
Step 4b (post hoc, added after co-author review). Does the single-population preference
depend on rank-based normalization, which compresses the upper tail?
Refit EEE with 1 and 2 profiles after milder transformations that preserve the ordering and
relative extremity of high scores:
  (a) PSQI only: square-root, log(1 + x), Yeo-Johnson (lambda by maximum likelihood);
  (b) all eight indicators: Yeo-Johnson.
Transformed indicators are re-standardized (z) before estimation.
delta_BIC = BIC(2 profiles) - BIC(1 profile); positive values favor one profile.
Output: sensitivity_skew_alt.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import yeojohnson, skew
from lpa_engine import fit_lpa

HERE = Path(__file__).resolve().parent
I = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
d = pd.read_csv(HERE / 'lpa_data.csv')

def z(s):
    return (s - s.mean()) / s.std()

def yj(s):
    out = s.copy(); m = s.notna()
    out[m], _ = yeojohnson(s[m].values)
    return out

psqi = d['psqi_raw']
print('PSQI skewness: %.2f' % skew(psqi.dropna()))
variants = {
    'PSQI square-root':       d[I].assign(psqi=z(np.sqrt(psqi))),
    'PSQI log(1 + x)':        d[I].assign(psqi=z(np.log1p(psqi))),
    'PSQI Yeo-Johnson':       d[I].assign(psqi=z(yj(psqi))),
    'All indicators Yeo-Johnson': pd.concat([z(yj(d[c + '_raw'])) for c in I], axis=1),
}
rows = []
for name, X in variants.items():
    fits = {K: fit_lpa(X.values, K, 'EEE', n_starts=100, n_final=20, seed=300 + K) for K in (1, 2)}
    rows.append(dict(variant=name, BIC_1=fits[1].bic, BIC_2=fits[2].bic,
                     delta_BIC=fits[2].bic - fits[1].bic,
                     replicated_2=f'{fits[2].replicated}/{fits[2].n_final_converged}',
                     sizes_2=np.round(100 * fits[2].sizes_post, 1).tolist()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / 'sensitivity_skew_alt.csv', index=False)
