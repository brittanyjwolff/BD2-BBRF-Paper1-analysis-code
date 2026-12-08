"""
Validation of lpa_engine against scikit-learn (complete data) and against
simulated data with known profiles and missing values.
Run: python tests_validate_engine.py
"""
import time
import numpy as np
from sklearn.mixture import GaussianMixture
from lpa_engine import fit_lpa, _EM, simulate, LPAResult

rng = np.random.default_rng(7)
ok = True

# ---- 1. Likelihood identical to sklearn at the same parameters (complete data) --------------
n, p, K = 600, 6, 3
true_mu = rng.normal(0, 1.5, (K, p))
z = rng.choice(K, n, p=[.5, .3, .2])
X = true_mu[z] + rng.normal(0, 1, (n, p))
for cov_type, model in [('diag', 'VVI'), ('tied', 'EEE')]:
    gm = GaussianMixture(K, covariance_type=cov_type, n_init=20, random_state=0, tol=1e-8, max_iter=2000, reg_covar=0).fit(X)
    if cov_type == 'diag':
        S = np.array([np.diag(v) for v in gm.covariances_])
    else:
        S = np.repeat(gm.covariances_[None], K, 0)
    em = _EM(X, K, model)
    ll_mine_at_sk, _ = em.e_step(gm.weights_, gm.means_, S)
    ll_sk = gm.score(X) * n
    mine = fit_lpa(X, K, model, n_starts=50, n_final=10)
    d1 = abs(ll_mine_at_sk - ll_sk); d2 = mine.loglik - ll_sk
    print(f'[{model}] LL at sklearn params: diff = {d1:.2e}; my best LL - sklearn best LL = {d2:+.4f}')
    ok &= d1 < 1e-6 and d2 > -1e-3

# ---- 2. Recovery with missing data (20% MCAR + MAR) ----------------------------------------
n, p, K = 800, 8, 3
true_pi = np.array([.5, .3, .2])
true_mu = np.array([[0] * p, [1.2, 1.2, 1.2, 0, 0, -1, -1, 0], [-1, 0, 0, 1.5, 1.5, 0, 1, 1]], float)
for model in ['EEI', 'VVI', 'EEE']:
    if model == 'EEE':
        A = rng.normal(0, .3, (p, p)); Sig = A @ A.T + np.eye(p) * .6
        Sigs = np.repeat(Sig[None], K, 0)
    elif model == 'VVI':
        Sigs = np.array([np.diag(rng.uniform(.4, 1.5, p)) for _ in range(K)])
    else:
        Sigs = np.repeat(np.diag(rng.uniform(.4, 1.5, p))[None], K, 0)
    truth = LPAResult(K, model, 0, true_pi, true_mu, Sigs, None, n, 0, True, 0)
    mask = rng.random((n, p)) > 0.2
    mask[:, 1] &= ~((rng.random(n) < .4) & (np.arange(n) % 2 == 0))          # extra missingness on one indicator
    Xs = simulate(truth, mask, rng)
    t = time.time()
    r = fit_lpa(Xs, K, model, n_starts=50, n_final=10)
    err_mu = np.abs(r.mu[np.argsort(-r.pi)] - true_mu[np.argsort(-true_pi)]).max()
    err_pi = np.abs(np.sort(r.pi) - np.sort(true_pi)).max()
    print(f'[{model}] missing={100 * (~mask).mean():.0f}%  max|mu err|={err_mu:.2f}  max|pi err|={err_pi:.3f}  '
          f'replicated={r.replicated}/{r.n_final_converged}  ({time.time() - t:.1f}s)')
    # optimizer check: best LL must be at least the LL reached when EM starts at the true parameters
    oracle = fit_lpa(Xs, K, model, n_starts=0, n_final=1, start=(true_pi, true_mu, Sigs))
    bics = {k: fit_lpa(Xs, k, model, n_starts=30, n_final=6).bic for k in (2, 3, 4)}
    print(f'      best LL {r.loglik:.3f} vs EM from true values {oracle.loglik:.3f}; BIC picks K={min(bics, key=bics.get)}')
    ok &= r.loglik >= oracle.loglik - 1e-3 and min(bics, key=bics.get) == 3

# ---- 3. One-profile EEE with missing data = multivariate normal FIML (closed-form check) ----
from scipy.stats import multivariate_normal
r1 = fit_lpa(Xs, 1, 'EEE')
ll_direct = sum(multivariate_normal(r1.mu[0][o], r1.Sigma[0][np.ix_(o, o)]).logpdf(x[o])
                for x, o in zip(Xs, ~np.isnan(Xs)) if o.any())
print(f'[K=1 EEE] engine LL {r1.loglik:.4f} vs direct FIML LL {ll_direct:.4f}')
ok &= abs(r1.loglik - ll_direct) < 1e-6

print('ALL CHECKS PASSED' if ok else 'CHECK FAILED')
