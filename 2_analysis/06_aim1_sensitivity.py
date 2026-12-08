"""
Step 6. Aim 1 sensitivity analyses (prespecified):
  (a) global cognitive composite replacing cognitive dispersion (sign reversed so that
      higher = greater burden, as for the other indicators);
  (b) excluding participants with hs-CRP > 10 mg/L.
Each repeats the H1a enumeration (original and rank-normalized, 1-3 profiles) and H1b coupling.
Output: aim1_sensitivity_h1a.csv, aim1_sensitivity_h1b.csv
"""
import importlib
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
m5 = importlib.import_module('05_aim1_tests')
from stats_utils import BIO

d = pd.read_csv(HERE / 'lpa_data.csv')
d['neg_global_cog'] = -d.global_cog
variants = {
    'global cognition replaces dispersion': (d, BIO + ['neg_global_cog', 'pss', 'psqi']),
    'hs-CRP > 10 mg/L excluded': (d[d.crp_gt10 != 1].reset_index(drop=True), BIO + ['dispersion', 'pss', 'psqi']),
}
h1a_rows, h1b_rows = [], []
for label, (df, inds) in variants.items():
    t = m5.h1a(df, inds, label, seed=700)
    h1a_rows.append(t)
    a = m5.build_composites(df, psy=inds[5:])
    c = m5.coupling(a, psy=inds[5:])
    c.insert(0, 'analysis', label)
    h1b_rows.append(c)
    print(label, f'(n = {len(df)})'); print(t.round(2).to_string()); print(c.round(3).to_string())
pd.concat(h1a_rows).to_csv(HERE / 'aim1_sensitivity_h1a.csv', index=False)
pd.concat(h1b_rows).to_csv(HERE / 'aim1_sensitivity_h1b.csv', index=False)
