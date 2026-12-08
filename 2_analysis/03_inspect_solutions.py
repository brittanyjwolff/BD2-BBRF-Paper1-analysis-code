"""
Step 3. Inspect candidate solutions: standardized profile means, sizes, classification
quality, and a profile plot for each candidate model.

Run   : python 03_inspect_solutions.py EEE:2 EEE:3 ...    (model:K pairs)
Output: profile_means_<model>_<K>.csv, profile_plot_candidates.png
"""
import sys, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ['hs-CRP', 'Insulin', 'BMI', 'ApoB', 'TSH', 'Cognitive\ndispersion', 'Perceived\nstress', 'Sleep\ndisturbance']
fits = pickle.load(open(HERE / 'enumeration_models.pkl', 'rb'))
cands = [(c.split(':')[0], int(c.split(':')[1])) for c in sys.argv[1:]] or [('EEE', 2), ('EEE', 3)]

fig, axes = plt.subplots(1, len(cands), figsize=(6.2 * len(cands), 4.6), sharey=True, squeeze=False)
for ax, (model, K) in zip(axes[0], cands):
    r = fits[(model, K)]
    means = pd.DataFrame(r.mu, columns=LABELS, index=[f'Profile {k + 1}' for k in range(K)])
    means['size_pct'] = 100 * r.sizes_post
    means['n_modal'] = np.bincount(r.modal, minlength=K)
    means['APP'] = r.app
    means.round(3).to_csv(HERE / f'profile_means_{model}_{K}.csv')
    print(f'\n{model}, K = {K}  (BIC {r.bic:.1f}, entropy {r.entropy:.3f})')
    print(means.round(2).to_string())
    x = np.arange(len(LABELS))
    for k in range(K):
        ax.plot(x, r.mu[k], marker='o', lw=2, label=f'P{k + 1} ({100 * r.sizes_post[k]:.0f}%)')
    ax.axhline(0, color='0.6', lw=0.8)
    ax.axvline(4.5, color='0.8', lw=0.8, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_title(f'{model}, {K} profiles  (BIC {r.bic:.0f}, entropy {r.entropy:.2f})', fontsize=10)
    ax.legend(fontsize=8, frameon=False)
axes[0][0].set_ylabel('Profile mean (z)')
fig.text(0.5, 0.005, 'Biological indicators left of the dashed line; psychological-cognitive indicators right',
         ha='center', fontsize=8, color='0.35')
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(HERE / 'profile_plot_candidates.png', dpi=160)
