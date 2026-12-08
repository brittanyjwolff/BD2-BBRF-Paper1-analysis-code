"""
Step 4c (post hoc, added after co-author review). Direct test on untransformed data:
is a single population with skewed scores a better description than two subgroups?

Steps 4 and 4b compare one and two profiles AFTER transforming the indicators. Here every model is
evaluated on the scale of the primary (untransformed) indicators, so that BIC values are directly
comparable:
  1. one normal population (EEE, 1 profile)
  2. two normal subgroups (EEE, 2 profiles; the solution favored by conventional criteria)
  3. two subgroups, with PSQI additionally allowed to be skewed
  4. one population with skewed PSQI
  5. one population with all eight indicators allowed to be skewed
"Skewed" = Yeo-Johnson transformed-normal distribution. The transformation parameter (lambda) is
estimated by maximum likelihood and counted as a free parameter, and the log-Jacobian of the
transformation is added to the log-likelihood so that the likelihood refers to the untransformed data.

Also tests unimodality (Hartigan's dip test; bimodality coefficient) of PSQI, PSS-14, their mean,
and the linear combination of indicators that best separates the two fitted subgroups.

Requires the 'diptest' package (pip install diptest).
Outputs: single_skewed_population.csv, unimodality_tests.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import yeojohnson, skew, kurtosis
import diptest
from lpa_engine import fit_lpa

HERE = Path(__file__).resolve().parent
I = ['crp', 'insulin', 'bmi', 'apob', 'tsh', 'dispersion', 'pss', 'psqi']
d = pd.read_csv(HERE / 'lpa_data.csv')
X0 = d[I]


def z(s):
    return (s - s.mean()) / s.std()


def yj(u, lam):
    u = np.asarray(u, float); out = np.empty_like(u); pos = u >= 0
    out[pos] = np.log1p(u[pos]) if abs(lam) < 1e-9 else ((u[pos] + 1) ** lam - 1) / lam
    out[~pos] = -np.log1p(-u[~pos]) if abs(lam - 2) < 1e-9 else -(((1 - u[~pos]) ** (2 - lam)) - 1) / (2 - lam)
    return out


def log_jacobian(u, lam):
    u = np.asarray(u, float)
    return np.where(u >= 0, (lam - 1) * np.log1p(np.abs(u)), (1 - lam) * np.log1p(np.abs(u)))


def transformed(col, lam, standardized=False):
    """z-scored Yeo-Johnson transform of an indicator, and the log-Jacobian total relative to the
    primary (z-scored) indicator. PSQI is transformed on its raw score scale, as in Step 4b; the other
    indicators, which are already log-transformed where skewed, are transformed on the primary scale."""
    if col == 'psqi' and not standardized:
        u = d['psqi_raw']; scale = np.log(u.std())
    else:
        u = d[col]; scale = 0.0
    m = u.notna()
    y = pd.Series(np.nan, index=d.index); y[m] = yj(u[m].values, lam)
    return z(y), (log_jacobian(u[m].values, lam) + scale - np.log(y.std())).sum()


normal = {K: fit_lpa(X0.values, K, 'EEE', n_starts=100, n_final=20, seed=300 + K) for K in (1, 2)}
n = normal[1].n
rows = []


def add(label, loglik, npar, sizes=None):
    rows.append(dict(model=label, loglik=loglik, npar=npar, BIC=-2 * loglik + npar * np.log(n),
                     profile_sizes_pct='' if sizes is None else np.round(100 * np.sort(sizes)[::-1], 1).tolist()))


add('One normal population', normal[1].loglik, normal[1].npar)
add('Two normal subgroups', normal[2].loglik, normal[2].npar, normal[2].sizes_post)

# one population, skewed PSQI: profile likelihood over lambda (lambda = 1 is the identity and
# reproduces the one-normal-population log-likelihood exactly)
grid = np.round(np.arange(-0.5, 1.501, 0.05), 2)
prof = []
for lam in grid:
    y, J = transformed('psqi', lam)
    prof.append(fit_lpa(X0.assign(psqi=y).values, 1, 'EEE').loglik + J)
lam_hat = grid[int(np.argmax(prof))]
add(f'One population, skewed PSQI (lambda = {lam_hat:.2f})', max(prof), normal[1].npar + 1)

# two subgroups with skewed PSQI: lambda searched around lam_hat
best = None
for lam in sorted({lam_hat, round(lam_hat - 0.2, 2), round(lam_hat - 0.1, 2), round(lam_hat + 0.1, 2), round(lam_hat + 0.2, 2)}):
    y, J = transformed('psqi', lam)
    f = fit_lpa(X0.assign(psqi=y).values, 2, 'EEE', n_starts=100, n_final=20, seed=302)
    if best is None or f.loglik + J > best[0]:
        best = (f.loglik + J, lam, f)
add(f'Two subgroups, skewed PSQI (lambda = {best[1]:.2f})', best[0], normal[2].npar + 1, best[2].sizes_post)

# one population, all eight indicators skewed (lambda for each by univariate maximum likelihood)
cols, Jtot = {}, 0.0
for c in I:
    lam = yeojohnson((d['psqi_raw'] if c == 'psqi' else d[c]).dropna().values)[1]
    cols[c], J = transformed(c, lam); Jtot += J
fa = fit_lpa(pd.DataFrame(cols)[I].values, 1, 'EEE')
add('One population, all eight indicators skewed', fa.loglik + Jtot, fa.npar + len(I))

# parameterization check: PSQI transformed on the standardized instead of the raw score scale
prof_z = []
for lam in grid:
    y, J = transformed('psqi', lam, standardized=True)
    prof_z.append(fit_lpa(X0.assign(psqi=y).values, 1, 'EEE').loglik + J)
add(f'One population, skewed PSQI, transform applied to standardized scores (lambda = {grid[int(np.argmax(prof_z))]:.2f})',
    max(prof_z), normal[1].npar + 1)

out = pd.DataFrame(rows)
ref = out.loc[out.model.str.startswith('One population, skewed PSQI (lambda'), 'BIC'].iloc[0]
out['dBIC_vs_one_population_skewed_PSQI'] = out.BIC - ref
out.to_csv(HERE / 'single_skewed_population.csv', index=False)
print(f'n = {n}'); print(out.round(1).to_string(index=False))

# ---- unimodality
rng = np.random.default_rng(1)


def bimodality_coefficient(x):
    k = len(x); g = skew(x, bias=False); kur = kurtosis(x, bias=False)
    return (g ** 2 + 1) / (kur + 3 * (k - 1) ** 2 / ((k - 2) * (k - 3)))


def dip_p(x, integer_valued):
    if not integer_valued:
        return diptest.diptest(x)[1]
    # integer scores: break ties with uniform jitter of half a scale point; median p over 200 replicates
    return float(np.median([diptest.diptest(x + rng.uniform(-.5, .5, len(x)))[1] for _ in range(200)]))


f2 = normal[2]
Xu = X0.values if f2.used is None else X0.values[f2.used]
w = np.linalg.solve(f2.Sigma[0], f2.mu[1] - f2.mu[0])
tests = {'PSQI': (d.psqi_raw.dropna().values, True), 'PSS-14': (d.pss_raw.dropna().values, True),
         'Mean of standardized PSS-14 and PSQI': (((d.pss + d.psqi) / 2).dropna().values, False),
         'Combination best separating the two fitted subgroups': (np.where(np.isnan(Xu), 0, Xu) @ w, False)}
uni = pd.DataFrame([dict(variable=k, n=len(x), dip_p=dip_p(x, i), bimodality_coefficient=bimodality_coefficient(x))
                    for k, (x, i) in tests.items()])
uni.to_csv(HERE / 'unimodality_tests.csv', index=False)
print(uni.round(3).to_string(index=False))
