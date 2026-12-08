"""
Step 10. Manuscript figures and Table 1.
  Figure 1  Aim 1: (A) BIC change from one profile, original vs rank-normalized indicators;
            (B) standardized means of the best-BIC (2-profile) solution.
  Figure 2  Aim 2 overview: concordance (a1) and discordance (a3) slopes, six outcomes, 95% bootstrap CIs.
  Figure 3  PAS childhood response surface as a contour map with concordance/discordance
            lines, and predicted values along each line (95% CI).
  Table 1   Sample characteristics with N available per variable.
"""
import pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from rsa import design
from stats_utils import ols

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1f1f1e', '#6b6b66', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})

# ------------------------------------------------------------------ Figure 1
h = pd.read_csv(HERE / 'aim1_h1a.csv')
fits = pickle.load(open(HERE / 'enumeration_models.pkl', 'rb'))
HIRES = HERE / 'figures_hires'
HIRES.mkdir(exist_ok=True)


def save(fig, stem):
    """Working PNG (300 dpi) plus journal-ready versions: 600 dpi PNG and TIFF (LZW), vector PDF and EPS."""
    fig.savefig(HERE / f'{stem}.png', dpi=300)
    fig.savefig(HIRES / f'{stem}_600dpi.png', dpi=600)
    fig.savefig(HIRES / f'{stem}_600dpi.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(HIRES / f'{stem}.pdf')
    fig.savefig(HIRES / f'{stem}.eps')


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={'width_ratios': [1, 1.6]})
for var, col, lab in [('original', BLUE, 'Original indicators'), ('rank-normalized', ORANGE, 'Rank-normalized indicators')]:
    s = h[h.indicators == var].sort_values('K')
    d = s.BIC.values - s.BIC.values[0]
    ax1.plot(s.K, d, color=col, lw=2, marker='o', ms=7)
    ax1.annotate(lab, (s.K.values[-1], d[-1]), xytext=(6, 0), textcoords='offset points', color=INK, fontsize=8, va='center')
ax1.axhline(0, color=MUTED, lw=0.8)
ax1.set_xticks([1, 2, 3]); ax1.set_xlim(0.8, 4.3)
ax1.set_xlabel('Number of profiles'); ax1.set_ylabel('BIC relative to one profile\n(below 0 = profiles fit better)')
ax1.set_title('A  Profile structure does not survive normalization')
ax1.grid(axis='y', color=GRID, lw=0.6)
r = fits[('EEE', 2)]
labs = ['hs-CRP', 'Insulin', 'BMI', 'ApoB', 'TSH', 'Cognitive\ndispersion', 'Perceived\nstress', 'Sleep\ndisturbance']
x = np.arange(8)
for k, col in zip(range(2), [BLUE, ORANGE]):
    ax2.plot(x, r.mu[k], color=col, lw=2, marker='o', ms=7, label=f'Profile {k + 1} ({100 * r.sizes_post[k]:.0f}%)')
ax2.axhline(0, color=MUTED, lw=0.8); ax2.axvline(4.5, color=GRID, lw=1, ls='--')
ax2.text(2, 1.55, 'Biological', ha='center', color=MUTED, fontsize=8)
ax2.text(6, 1.55, 'Psychological-cognitive', ha='center', color=MUTED, fontsize=8)
ax2.set_xticks(x); ax2.set_xticklabels(labs, fontsize=8); ax2.set_ylim(-0.6, 1.7)
ax2.set_ylabel('Profile mean (z)'); ax2.legend(frameon=False, fontsize=8, loc='lower left')
ax2.set_title('B  Best-BIC solution: a sleep-stress tail profile')
ax2.grid(axis='y', color=GRID, lw=0.6)
fig.tight_layout(); save(fig, 'Figure1_aim1'); plt.close(fig)

# ------------------------------------------------------------------ Figure 2
t = pd.read_csv(HERE / 'aim2_rsa_primary.csv')
order = ['PAS childhood', 'MADRS', 'YMRS', 'BPRS', 'FAST', 'WASI-II FSIQ']
t = t.set_index('label').loc[order]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
ylab = ['PAS childhood (primary)', 'MADRS', 'YMRS', 'BPRS', 'FAST', 'WASI-II FSIQ\n(higher = better)']
y = np.arange(len(order))[::-1]
for ax, par, title, note in [(axes[0], 'a1', 'A  Concordant burden (a1)', ''),
                             (axes[1], 'a3', 'B  Discordance (a3)', '')]:
    est = t[par].values; lo = t[f'{par}_ci_low'].values; hi = t[f'{par}_ci_high'].values; q = t[f'{par}_q'].values
    for yi, e, l, h_, qq in zip(y, est, lo, hi, q):
        filled = qq < .05
        ax.plot([l, h_], [yi, yi], color=BLUE, lw=2, solid_capstyle='round')
        ax.plot(e, yi, 'o', ms=8, mfc=BLUE if filled else 'white', mec=BLUE, mew=2)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(title); ax.set_xlabel('Standardized slope (outcome SD)', fontsize=8)
    ax.grid(axis='x', color=GRID, lw=0.6)
axes[0].set_yticks(y); axes[0].set_yticklabels(ylab)
axes[1].text(-0.02, 5.75, '\u2190 higher where psychological\n    exceeds biological', fontsize=7, color=MUTED, ha='right', va='center')
axes[1].text(0.02, 5.75, 'higher where biological \u2192\nexceeds psychological', fontsize=7, color=MUTED, ha='left', va='center')
axes[0].text(0.02, 5.75, 'higher when both \u2192\nsystems are high', fontsize=7, color=MUTED, ha='left', va='center')
for ax_ in axes:
    ax_.set_ylim(-0.5, 6.3)
fig.text(0.01, 0.01, 'Filled markers: FDR q < .05 across six outcomes. Lines: 95% bootstrap CIs (5,000 resamples). '
         'Models adjusted for age, sex at birth, and site.', fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, 'Figure2_aim2_overview'); plt.close(fig)

# ------------------------------------------------------------------ Figure 3
a = pd.read_csv(HERE / 'analysis_data.csv')
covs = ('age', 'male', 'site')
sub = a[['pas_childhood', 'bio_burden', 'psy_burden', *covs]].dropna()
yv = (sub.pas_childhood - sub.pas_childhood.mean()) / sub.pas_childhood.std()
X = design(sub, 'bio_burden', 'psy_burden', covs)
f = ols(yv.values, X.values, list(X.columns))
b = f['b']; V = f['V']
cov_means = X.drop(columns=['const', 'B', 'P', 'B2', 'BP', 'P2']).mean()


def predict(Bv, Pv):
    """Predicted PAS (z) at covariate means, with 95% CI."""
    w = pd.Series(0.0, index=b.index)
    w['const'] = 1; w['B'] = Bv; w['P'] = Pv; w['B2'] = Bv ** 2; w['BP'] = Bv * Pv; w['P2'] = Pv ** 2
    for c, m in cov_means.items():
        w[c] = m
    est = w @ b; se = np.sqrt(w @ V @ w); tc = stats.t.ppf(.975, f['df'])
    return est, est - tc * se, est + tc * se


fig, (axc, axl) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={'width_ratios': [1.05, 1]})
g = np.linspace(-2, 2, 81)
BB, PP = np.meshgrid(g, g)
Z = np.vectorize(lambda u, v: predict(u, v)[0])(BB, PP)
cs = axc.contourf(BB, PP, Z, levels=12, cmap='Blues')
axc.scatter(sub.bio_burden, sub.psy_burden, s=4, color=INK, alpha=0.18, lw=0)
axc.plot(g, g, color=INK, lw=2); axc.plot(g, -g, color=ORANGE, lw=2)
axc.text(1.1, 1.82, 'Both high', fontsize=8, color='white', ha='center')
axc.text(-0.95, -1.85, 'Both low', fontsize=8, color=INK, ha='center')
axc.text(-1.45, 1.75, 'Psychological\n> biological', fontsize=8, color=INK, ha='center', va='top')
axc.text(1.45, -1.45, 'Biological\n> psychological', fontsize=8, color=INK, ha='center')
axc.set_xlabel('Biological burden (z)'); axc.set_ylabel('Psychological-cognitive burden (z)')
axc.set_xlim(-2, 2); axc.set_ylim(-2, 2); axc.set_aspect('equal')
cb = fig.colorbar(cs, ax=axc, fraction=0.046, pad=0.03); cb.set_label('Predicted PAS childhood (z)\nhigher = poorer adjustment', fontsize=8)
axc.set_title('A  Predicted childhood adjustment')
s = np.linspace(-1.5, 1.5, 61)
for line, col, lab, fn in [('concordance', INK, 'Concordance line (both low to both high)', lambda v: predict(v, v)),
                           ('discordance', ORANGE, 'Discordance line (psychological > biological\nto biological > psychological)', lambda v: predict(v, -v))]:
    pr = np.array([fn(v) for v in s])
    axl.fill_between(s, pr[:, 1], pr[:, 2], color=col, alpha=0.15, lw=0)
    axl.plot(s, pr[:, 0], color=col, lw=2, label=lab)
axl.axhline(0, color=MUTED, lw=0.8); axl.axvline(0, color=GRID, lw=0.8)
axl.set_xlabel('Position along each line (z)')
axl.text(-1.48, -0.8, 'Left end:\nboth low (black)\npsych > bio (orange)', fontsize=7, color=MUTED, ha='left', va='bottom')
axl.text(1.48, -0.8, 'Right end:\nboth high (black)\nbio > psych (orange)', fontsize=7, color=MUTED, ha='right', va='bottom')
axl.set_ylim(-0.85, 0.85)
axl.set_ylabel('Predicted PAS childhood (z)')
axl.legend(frameon=False, fontsize=7.5, loc='upper left')
axl.grid(axis='y', color=GRID, lw=0.6)
axl.set_title('B  Slopes along the two lines (95% CI)')
fig.tight_layout(); save(fig, 'Figure3_pas_surface'); plt.close(fig)

# ------------------------------------------------------------------ Table 1
an = pd.read_excel(HERE.parent / 'outputs' / 'BD2_Paper1_analytic.xlsx', sheet_name='Data') \
    if (HERE.parent / 'outputs' / 'BD2_Paper1_analytic.xlsx').exists() else None
L = pd.read_csv(HERE / 'lpa_data.csv')
rows = []


def cont(label, s, skew=False):
    s = s.dropna()
    v = f'{s.median():.2f} [{s.quantile(.25):.2f}, {s.quantile(.75):.2f}]' if skew else f'{s.mean():.2f} ({s.std():.2f})'
    rows.append(dict(Characteristic=label, Value=v, N=len(s)))


def cat(label, s, levels):
    n = s.notna().sum()
    for lv, nm in levels.items():
        k = int((s == lv).sum())
        rows.append(dict(Characteristic=f'{label}: {nm}', Value=f'{k} ({100 * k / n:.1f}%)', N=n))


cont('Age, years, mean (SD)', L.age)
cat('Sex at birth', L.male, {0.0: 'female', 1.0: 'male'})
for lv in ['Non-Hispanic White', 'Hispanic/Latino', 'Non-Hispanic Black', 'Non-Hispanic Asian', 'Non-Hispanic other/multiracial']:
    cat('Race/ethnicity', L.race_ethnicity, {lv: lv})
cont('Years of education, mean (SD)', L.edu_years)
if an is not None:
    cat('Current or most recent episode', an.p10, {1: 'manic', 2: 'hypomanic', 3: 'depressed', 4: 'unspecified'})
for c, nm in [('current_med_ap', 'antipsychotic'), ('current_med_ms', 'mood stabilizer'), ('current_lithium', 'lithium'),
              ('current_med_ad', 'antidepressant')]:
    cat('Current medication', L[c], {1.0: nm})
for c, nm in [('aud_lifetime', 'alcohol'), ('cud_lifetime', 'cannabis'), ('stim_ud_lifetime', 'stimulant')]:
    cat('Lifetime substance use disorder', L[c], {1.0: nm})
cat('Current smoker', L.current_smoker, {1.0: 'yes'})
cont('hs-CRP, mg/L, median [IQR]', np.exp(L.crp_raw), True)
cont('Fasting insulin, mcIU/mL, median [IQR]', np.exp(L.insulin_raw), True)
cont('BMI, kg/m2, mean (SD)', np.exp(L.bmi_raw))
cont('ApoB, mg/dL, mean (SD)', L.apob_raw)
cont('TSH, mIU/L, median [IQR]', np.exp(L.tsh_raw), True)
cont('Cognitive dispersion, mean (SD)', L.dispersion_raw)
cont('PSS-14, mean (SD)', L.pss_raw)
cont('PSQI global, mean (SD)', L.psqi_raw)
cont('PAS childhood, mean (SD)', L.pas_childhood)
cont('YMRS, median [IQR]', L.ymrs, True)
cont('MADRS, mean (SD)', L.madrs)
cont('BPRS, mean (SD)', L.bprs)
cont('FAST, mean (SD)', L.fast)
cont('WASI-II FSIQ, mean (SD)', L.fsiq)
T1 = pd.DataFrame(rows)
T1.to_csv(HERE / 'table1_sample.csv', index=False)
print(T1.to_string())
