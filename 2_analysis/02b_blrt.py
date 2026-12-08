"""
Step 2b. Bootstrap likelihood ratio tests (K-1 vs K) for the leading parameterization.
Run   : python 02b_blrt.py EEE 2 4 100     (model, first K, last K, bootstrap draws)
Output: blrt_<model>.csv
"""
import sys, pickle, time
import pandas as pd
from pathlib import Path
from lpa_engine import blrt

HERE = Path(__file__).resolve().parent
INDICATORS = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
model, k0, k1, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
X = pd.read_csv(HERE / 'lpa_data.csv')[INDICATORS].values
fits = pickle.load(open(HERE / 'enumeration_models.pkl', 'rb'))
rows = []
for K in range(k0, k1 + 1):
    t = time.time()
    lr, p, lrs = blrt(X, fits[(model, K)], fits[(model, K - 1)], B=B, seed=100 + K, verbose=True)
    rows.append(dict(model=model, comparison=f'{K - 1} vs {K}', LR=lr, p=p, draws=len(lrs)))
    print(rows[-1], f'({time.time() - t:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(HERE / f'blrt_{model}.csv', index=False)
