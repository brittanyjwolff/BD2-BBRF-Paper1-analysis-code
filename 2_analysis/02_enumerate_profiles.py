"""
Step 2. Profile enumeration: 1-6 profiles x 3 variance-covariance parameterizations.
Each model: 100 random starts, best 20 iterated to convergence; if the best log-likelihood
does not replicate, the model is re-fitted with 1000 starts (best 100 to convergence).

Outputs: enumeration_fits.csv, enumeration_models.pkl
Run    : python 02_enumerate_profiles.py
"""
import sys, pickle, time
import numpy as np, pandas as pd
from pathlib import Path
from lpa_engine import fit_lpa, MODELS

HERE = Path(__file__).resolve().parent
INDICATORS = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
KMAX = 6

d = pd.read_csv(HERE / 'lpa_data.csv')
X = d[INDICATORS].values

fits = {}
for model in MODELS:
    for K in range(1, KMAX + 1):
        t = time.time()
        r = fit_lpa(X, K, model, n_starts=100, n_final=20, seed=1000 + K)
        if K > 1 and r.replicated < 2:          # best LL not replicated: increase random starts
            r2 = fit_lpa(X, K, model, n_starts=1000, n_final=100, seed=5000 + K)
            if r2.loglik >= r.loglik - 1e-6:
                r = r2
            r.note = (r.note + ' ' if r.note else '') + 'refit with 1000/100 starts'
        fits[(model, K)] = r
        print(f'{model} K={K}: LL={r.loglik:.3f} BIC={r.bic:.1f} replicated {r.replicated}/{r.n_final_converged} '
              f'{"" if r.admissible else "INADMISSIBLE " + r.note} ({time.time() - t:.0f}s)', flush=True)
pickle.dump(fits, open(HERE / 'enumeration_models.pkl', 'wb'))

rows = [r.summary() for r in fits.values()]
tab = pd.DataFrame(rows)
tab.to_csv(HERE / 'enumeration_fits.csv', index=False)
print(tab.round(3).to_string())
# Bootstrap LRTs are run separately for the leading parameterization: 02b_blrt.py
