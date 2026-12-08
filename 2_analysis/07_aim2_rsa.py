"""
Step 7. Aim 2 primary analyses: response surface models of biological (B) and
psychological-cognitive (P) burden for six outcomes, adjusted for age, sex at birth, site.
Outcomes are standardized (z), so surface parameters are in outcome SD per predictor SD.
FDR (Benjamini-Hochberg) across the six outcomes, separately for each surface parameter.

H2a (primary): in the PAS childhood model, a3 < 0 (poorer adjustment where P exceeds B).
Direction of 'impairment': higher = worse for all outcomes except WASI-II FSIQ.

Outputs: aim2_rsa_primary.csv, rsa_surface_pas_childhood.png
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from rsa import fit_rsa
from stats_utils import bh_fdr

HERE = Path(__file__).resolve().parent
OUTCOMES = {'pas_childhood': 'PAS childhood', 'madrs': 'MADRS', 'ymrs': 'YMRS', 'bprs': 'BPRS',
            'fast': 'FAST', 'fsiq': 'WASI-II FSIQ'}


def run_set(df, Bcol='bio_burden', Pcol='psy_burden', covs=('age', 'male', 'site'), outcomes=OUTCOMES, label='primary'):
    rows = [fit_rsa(df, o, Bcol, Pcol, covs, seed=i + 1) for i, o in enumerate(outcomes)]
    t = pd.DataFrame(rows)
    t.insert(0, 'analysis', label)
    t.insert(2, 'label', [outcomes[o] for o in t.outcome])
    for a in ('a1', 'a2', 'a3', 'a4'):
        t[f'{a}_q'] = bh_fdr(t[f'{a}_p'].values)
    return t


def surface_plot(df, outcome, path, Bcol='bio_burden', Pcol='psy_burden'):
    r = fit_rsa(df, outcome, Bcol, Pcol, n_boot=0)
    g = np.linspace(-2, 2, 41)
    B, P = np.meshgrid(g, g)
    Z = r['b_B'] * B + r['b_P'] * P + r['b_B2'] * B ** 2 + r['b_BP'] * B * P + r['b_P2'] * P ** 2
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(B, P, Z, cmap='viridis', alpha=0.85, linewidth=0)
    ax.plot(g, g, r['b_B'] * g + r['b_P'] * g + (r['b_B2'] + r['b_BP'] + r['b_P2']) * g ** 2, color='k', lw=2,
            label='Concordance (B = P)')
    ax.plot(g, -g, r['b_B'] * g - r['b_P'] * g + (r['b_B2'] - r['b_BP'] + r['b_P2']) * g ** 2, color='crimson', lw=2,
            label='Discordance (B = -P)')
    ax.set_xlabel('Biological burden (z)'); ax.set_ylabel('Psychological-cognitive burden (z)')
    ax.set_zlabel(f'{OUTCOMES[outcome]} (z, higher = poorer)')
    ax.view_init(elev=22, azim=-128)
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)


if __name__ == '__main__':
    a = pd.read_csv(HERE / 'analysis_data.csv')
    t = run_set(a)
    t.to_csv(HERE / 'aim2_rsa_primary.csv', index=False)
    show = ['label', 'n', 'R2', 'p_quadratic', 'a1', 'a1_p', 'a1_q', 'a2', 'a2_p', 'a3', 'a3_p', 'a3_q',
            'a3_ci_low', 'a3_ci_high', 'a4', 'a4_p']
    print(t[show].round(3).to_string())
    pas = t.set_index('outcome').loc['pas_childhood']
    print(f"\nH2a: a3 = {pas.a3:.3f} [{pas.a3_ci_low:.3f}, {pas.a3_ci_high:.3f}], p = {pas.a3_p:.4f}, q = {pas.a3_q:.4f} "
          f"-> {'SUPPORTED' if (pas.a3 < 0 and pas.a3_q < .05) else 'not supported'}")
    surface_plot(a, 'pas_childhood', HERE / 'rsa_surface_pas_childhood.png')
