"""
05b  Pairwise correlations among the eight indicators (post hoc, added after co-author review).

Reports the full 8 x 8 Pearson correlation matrix (pairwise-complete), with pairwise n, and tests
the 15 correlations between biological and psychological-cognitive indicators with
Benjamini-Hochberg correction across the 15 tests.

Requires analysis_data.csv.
Outputs: indicator_correlations.csv (matrix), indicator_correlations_cross.csv (15 cross-system pairs)
"""
import pandas as pd
from pathlib import Path
from scipy import stats
from stats_utils import BIO, PSY, bh_fdr

HERE = Path(__file__).resolve().parent
a = pd.read_csv(HERE / 'analysis_data.csv')
IND = BIO + PSY

r = a[IND].corr()
n = a[IND].notna().astype(int).T @ a[IND].notna().astype(int)
r.round(3).to_csv(HERE / 'indicator_correlations.csv')

rows = []
for b in BIO:
    for p in PSY:
        s = a[[b, p]].dropna()
        est, pv = stats.pearsonr(s[b], s[p])
        rows.append(dict(biological=b, psychological_cognitive=p, n=len(s), r=est, p=pv))
cross = pd.DataFrame(rows)
cross['q'] = bh_fdr(cross.p.values)
cross.to_csv(HERE / 'indicator_correlations_cross.csv', index=False)

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    print(r.round(2).to_string())
    print(n.to_string())
    print(cross.round(3).to_string(index=False))
    print('range %.2f to %.2f | mean %.3f | p < .05: %d | q < .05: %d'
          % (cross.r.min(), cross.r.max(), cross.r.mean(), (cross.p < .05).sum(), (cross.q < .05).sum()))
