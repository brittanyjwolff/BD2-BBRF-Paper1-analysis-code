"""
Step 4. Sensitivity: is the sleep-stress profile an artifact of PSQI skew?
Refit EEE with 1-3 profiles after a normalizing (rank-based inverse normal) transform of
(a) every indicator and (b) PSQI only. If the sleep-stress profile reflects skew alone, the mixture advantage
over one profile should disappear.
Output: sensitivity_skew.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm, rankdata
from lpa_engine import fit_lpa

HERE = Path(__file__).resolve().parent
I = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
d = pd.read_csv(HERE / 'lpa_data.csv')

def rin(s):
    out = s.copy(); m = s.notna()
    out[m] = norm.ppf((rankdata(s[m]) - 0.5) / m.sum())
    return out

variants = {'all indicators normalized': pd.concat([rin(d[c]) for c in I], axis=1).values,
            'PSQI only normalized': d[I].assign(psqi=rin(d.psqi)).values}
rows = []
for name, X in variants.items():
  for K in (1, 2, 3):
    r = fit_lpa(X, K, 'EEE', n_starts=100, n_final=20, seed=300 + K)
    rows.append(dict(variant=name, K=K, LL=r.loglik, BIC=r.bic, aBIC=r.abic, entropy=r.entropy,
                     sizes=np.round(100 * r.sizes_post, 1).tolist(), replicated=f'{r.replicated}/{r.n_final_converged}',
                     psqi_means=np.round(r.mu[:, 7], 2).tolist(), pss_means=np.round(r.mu[:, 6], 2).tolist(),
                     bmi_means=np.round(r.mu[:, 2], 2).tolist()))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / 'sensitivity_skew.csv', index=False)
