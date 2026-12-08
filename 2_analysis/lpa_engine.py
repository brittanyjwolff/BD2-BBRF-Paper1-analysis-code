"""
lpa_engine.py
Latent profile analysis (finite Gaussian mixture) with full-information maximum
likelihood for missing indicator data. NumPy/SciPy only, so it runs anywhere.

Variance-covariance parameterizations (Mplus / tidyLPA naming in brackets):
  'EEI'  variances equal across profiles, covariances fixed at 0      [tidyLPA model 1]
  'VVI'  variances free across profiles, covariances fixed at 0        [tidyLPA model 2]
  'EEE'  variances and covariances estimated, equal across profiles    [tidyLPA model 3]

Estimation: EM algorithm. Missing values are handled by FIML: the E-step uses each
person's observed indicators only (marginal Gaussian), and the M-step uses
conditional expectations of the missing values plus their conditional covariance.
This is exact ML under MAR, not imputation.

Random starts follow the Mplus two-stage logic: n_starts initial runs of
init_iter iterations, the best n_final are iterated to convergence, and the
best log-likelihood must replicate to be trusted.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from scipy.special import logsumexp

MODELS = ('EEI', 'VVI', 'EEE')
VAR_FLOOR = 1e-6


# ----------------------------------------------------------------------------- helpers
def _patterns(X):
    """Group rows by missing-data pattern. Returns list of (rows, obs_mask)."""
    obs = ~np.isnan(X)
    keys = np.packbits(obs, axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    out = []
    for g in range(inv.max() + 1):
        rows = np.where(inv.ravel() == g)[0]
        o = obs[rows[0]]
        if o.any():
            out.append((rows, o))
    return out


def _logpdf(Xo, mu, S):
    """Log density of rows Xo under N(mu, S) (all arrays already subset to observed)."""
    p = Xo.shape[1]
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (Xo - mu).T)
    return -0.5 * (p * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (z ** 2).sum(0))


def n_parameters(K, p, model):
    cov = {'EEI': p, 'VVI': K * p, 'EEE': p * (p + 1) // 2}[model]
    return (K - 1) + K * p + cov


@dataclass
class LPAResult:
    K: int
    model: str
    loglik: float
    pi: np.ndarray
    mu: np.ndarray
    Sigma: np.ndarray
    post: np.ndarray
    n: int
    npar: int
    converged: bool
    n_iter: int
    replicated: int = 0
    n_final_converged: int = 0
    final_logliks: list = field(default_factory=list)
    admissible: bool = True
    note: str = ''
    used: np.ndarray = None      # rows with >= 1 observed indicator (all-missing rows excluded)

    @property
    def P(self):
        """Posteriors for rows that contributed to estimation."""
        return self.post if self.used is None else self.post[self.used]

    # --- information criteria and classification diagnostics ---
    @property
    def aic(self):  return -2 * self.loglik + 2 * self.npar
    @property
    def bic(self):  return -2 * self.loglik + self.npar * np.log(self.n)
    @property
    def abic(self): return -2 * self.loglik + self.npar * np.log((self.n + 2) / 24)

    @property
    def entropy(self):
        if self.K == 1: return np.nan
        P = np.clip(self.P, 1e-300, 1)
        return 1 - (-(P * np.log(P)).sum()) / (self.n * np.log(self.K))

    @property
    def modal(self):  return self.P.argmax(1)

    @property
    def app(self):
        """Average posterior probability of the assigned profile, per profile."""
        m = self.modal
        return np.array([self.P[m == k, k].mean() if (m == k).any() else np.nan for k in range(self.K)])

    @property
    def sizes_post(self): return self.P.mean(0)

    @property
    def sizes_modal(self): return np.bincount(self.modal, minlength=self.K) / self.n

    def summary(self):
        return dict(K=self.K, model=self.model, LL=self.loglik, npar=self.npar, AIC=self.aic, BIC=self.bic,
                    aBIC=self.abic, entropy=self.entropy, min_APP=np.nanmin(self.app) if self.K > 1 else np.nan,
                    smallest_pct=100 * self.sizes_post.min(), smallest_n=int(np.bincount(self.modal, minlength=self.K).min()),
                    replicated=f'{self.replicated}/{self.n_final_converged}', admissible=self.admissible, note=self.note)


# ----------------------------------------------------------------------------- core EM
class _EM:
    """EM for one data set. Diagonal models are fully vectorized; the full-covariance
    model loops over missing-data patterns and caches conditional regressions."""

    def __init__(self, X, K, model):
        assert model in MODELS
        self.X, self.K, self.model = X, K, model
        self.n, self.p = X.shape
        self.obs = ~np.isnan(X)
        self.X0 = np.where(self.obs, X, 0.0)
        self.rows_used = np.where(self.obs.any(1))[0]
        self.diag = model in ('EEI', 'VVI')
        if not self.diag:
            self.pat = _patterns(X)

    # ---------------- E-step
    def _logw_diag(self, pi, mu, S):
        var = np.array([np.diag(s) for s in S])                         # (K, p)
        O = self.obs[:, None, :]                                         # (n,1,p)
        r2 = (self.X0[:, None, :] - mu[None]) ** 2 / var[None]           # (n,K,p)
        terms = (np.log(2 * np.pi * var)[None] + r2) * O
        return np.log(pi)[None] - 0.5 * terms.sum(2)

    def _logw_full(self, pi, mu, S):
        """Full covariance shared across profiles (EEE): one Cholesky and one conditional
        regression per missing-data pattern, reused for every profile."""
        n, K = self.n, self.K
        logw = np.full((n, K), np.nan)
        self._cache = {}
        Sig = S[0]
        for g, (rows, o) in enumerate(self.pat):
            Xo = self.X[np.ix_(rows, o)]
            m = ~o
            Soo = Sig[np.ix_(o, o)]
            L = np.linalg.cholesky(Soo)
            const = o.sum() * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum()
            D = Xo[:, None, :] - mu[None][:, :, o]                       # (rows,K,po)
            z = np.linalg.solve(L, D.reshape(-1, o.sum()).T).T.reshape(len(rows), K, -1)
            logw[rows] = np.log(pi)[None] - 0.5 * (const + (z ** 2).sum(2))
            if m.any():
                Smo = Sig[np.ix_(m, o)]
                B = np.linalg.solve(Soo, Smo.T).T
                self._cache[g] = (B, Sig[np.ix_(m, m)] - B @ Smo.T)
        return logw

    def e_step(self, pi, mu, S):
        logw = self._logw_diag(pi, mu, S) if self.diag else self._logw_full(pi, mu, S)
        used = self.rows_used
        lse = logsumexp(logw[used], axis=1)
        post = np.tile(pi, (self.n, 1))
        post[used] = np.exp(logw[used] - lse[:, None])
        return lse.sum(), post

    # ---------------- M-step
    def m_step(self, post, mu_old, S_old):
        n, p, K = self.n, self.p, self.K
        used = self.rows_used
        R = np.zeros_like(post); R[used] = post[used]
        Nk = R.sum(0)
        pi = Nk / Nk.sum()
        if self.diag:
            var_old = np.array([np.diag(s) for s in S_old])
            O = self.obs[:, None, :]
            Xh = np.where(O, self.X0[:, None, :], mu_old[None])          # (n,K,p) conditional expectations
            mu = (R[:, :, None] * Xh).sum(0) / Nk[:, None]
            ss = (R[:, :, None] * ((Xh - mu[None]) ** 2 + (~O) * var_old[None])).sum(0)   # (K,p)
            if self.model == 'VVI':
                var = np.maximum(ss / Nk[:, None], VAR_FLOOR)
            else:
                var = np.repeat(np.maximum(ss.sum(0) / Nk.sum(), VAR_FLOOR)[None], K, 0)
            S = np.array([np.diag(v) for v in var])
            return pi, mu, S
        mu = np.zeros((K, p)); M2 = np.zeros((K, p, p))
        for k in range(K):
            s1 = np.zeros(p); s2 = np.zeros((p, p))
            for g, (rows, o) in enumerate(self.pat):
                r = R[rows, k]
                m = ~o
                Xh = np.empty((len(rows), p))
                Xh[:, o] = self.X[np.ix_(rows, o)]
                if m.any():
                    B, C = self._cache[g]
                    Xh[:, m] = mu_old[k, m] + (Xh[:, o] - mu_old[k, o]) @ B.T
                    s2[np.ix_(m, m)] += r.sum() * C
                s1 += r @ Xh
                s2 += (Xh * r[:, None]).T @ Xh
            mu[k] = s1 / Nk[k]
            M2[k] = s2 / Nk[k] - np.outer(mu[k], mu[k])
        pooled = (M2 * Nk[:, None, None]).sum(0) / Nk.sum()
        pooled = (pooled + pooled.T) / 2 + VAR_FLOOR * np.eye(p)
        return pi, mu, np.repeat(pooled[None], K, 0)

    def run(self, pi, mu, S, max_iter, tol):
        ll_old = -np.inf
        for it in range(1, max_iter + 1):
            try:
                ll, post = self.e_step(pi, mu, S)
            except np.linalg.LinAlgError:
                return -np.inf, pi, mu, S, None, False, it
            if not np.isfinite(ll):
                return -np.inf, pi, mu, S, post, False, it
            if it > 1 and ll - ll_old < tol:
                return ll, pi, mu, S, post, True, it
            ll_old = ll
            pi, mu, S = self.m_step(post, mu, S)
            if pi.min() < 1e-8:
                return -np.inf, pi, mu, S, post, False, it
        ll, post = self.e_step(pi, mu, S)
        return ll, pi, mu, S, post, False, max_iter


def _random_start(X, K, model, rng):
    """k-means++-style seeding on mean-imputed data, then a hard partition -> initial parameters."""
    Xi = np.where(np.isnan(X), np.nanmean(X, 0), X)
    n, p = Xi.shape
    centers = [Xi[rng.integers(n)]]
    for _ in range(1, K):
        d2 = np.min([((Xi - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(Xi[rng.choice(n, p=d2 / d2.sum())])
    C = np.array(centers) + rng.normal(0, 0.1, (K, p))
    lab = np.argmin(((Xi[:, None, :] - C[None]) ** 2).sum(2), 1)
    for k in range(K):                    # guarantee no empty class
        if not (lab == k).any():
            lab[rng.integers(n)] = k
    pi = np.bincount(lab, minlength=K) / n
    mu = np.array([Xi[lab == k].mean(0) for k in range(K)])
    v = np.nanvar(X, 0)
    S = np.repeat(np.diag(v)[None], K, 0)
    return pi, mu, S


def fit_lpa(X, K, model='VVI', n_starts=100, n_final=20, init_iter=20, max_iter=5000, tol=1e-6,
            seed=20261010, start=None):
    """
    Fit a K-profile model. Returns LPAResult for the best solution.

    X        : (n, p) array with np.nan for missing values
    start    : optional (pi, mu, Sigma) used as an additional start (bootstrap warm start)
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    em = _EM(X, K, model)
    n_used = len(em.rows_used)
    npar = n_parameters(K, X.shape[1], model)

    if K == 1:
        pi = np.array([1.0]); mu = np.nanmean(X, 0)[None]
        S = np.repeat(np.diag(np.nanvar(X, 0))[None], 1, 0)
        ll, pi, mu, S, post, conv, it = em.run(pi, mu, S, max_iter, tol)
        return LPAResult(1, model, ll, pi, mu, S, post, n_used, npar, conv, it, 1, 1, [ll], used=em.rows_used)

    # stage 1: many short runs
    stage1 = []
    starts = [_random_start(X, K, model, rng) for _ in range(n_starts)]
    if start is not None:
        starts.append(start)
    for s in starts:
        ll, pi, mu, S, post, conv, it = em.run(*s, init_iter, tol)
        if np.isfinite(ll):
            stage1.append((ll, (pi, mu, S)))
    stage1.sort(key=lambda t: -t[0])

    # stage 2: best n_final to convergence
    finals = []
    for ll0, s in stage1[:n_final]:
        ll, pi, mu, S, post, conv, it = em.run(*s, max_iter, tol)
        if np.isfinite(ll) and conv:
            finals.append((ll, pi, mu, S, post, it))
    if not finals:
        return LPAResult(K, model, -np.inf, None, None, None, None, n_used, npar, False, 0,
                         admissible=False, note='no converged solution')
    finals.sort(key=lambda t: -t[0])
    ll, pi, mu, S, post, it = finals[0]
    lls = [f[0] for f in finals]
    rep = int(sum(abs(l - ll) < 1e-3 for l in lls))

    # order profiles by size (largest first) for stable labelling
    order = np.argsort(-pi)
    res = LPAResult(K, model, ll, pi[order], mu[order], S[order], post[:, order], n_used, npar, True, it,
                    rep, len(finals), lls, used=em.rows_used)
    var = np.array([np.diag(s) for s in res.Sigma])
    if (var <= VAR_FLOOR * 10).any():
        res.admissible = False; res.note = 'variance at boundary'
    elif (res.sizes_post * n_used < 2).any():
        res.admissible = False; res.note = 'profile with <2 cases'
    return res


# ----------------------------------------------------------------------------- simulation + BLRT
def simulate(res: LPAResult, mask, rng):
    """Draw data from a fitted model, then impose an observed-data mask (True = observed)."""
    n, p = mask.shape
    z = rng.choice(res.K, size=n, p=res.pi)
    X = np.empty((n, p))
    for k in range(res.K):
        idx = z == k
        X[idx] = rng.multivariate_normal(res.mu[k], res.Sigma[k], idx.sum())
    X[~mask] = np.nan
    return X


def blrt(X, res_k: LPAResult, res_km1: LPAResult, B=100, seed=1, starts_h1=(20, 5), verbose=False):
    """
    Parametric bootstrap likelihood ratio test of K-1 vs K profiles (McLachlan, 1987;
    Nylund et al., 2007). Data are generated from the (K-1)-profile solution with the
    observed missing-data pattern, and both models are re-fitted to each draw.
    Returns observed LR, bootstrap p-value, and the B bootstrap LRs.
    """
    rng = np.random.default_rng(seed)
    mask = ~np.isnan(np.asarray(X, float))
    keep = mask.any(1)
    mask = mask[keep]
    LR_obs = 2 * (res_k.loglik - res_km1.loglik)
    lrs = []
    for b in range(B):
        Xb = simulate(res_km1, mask, rng)
        s = int(rng.integers(1e9))
        h0 = fit_lpa(Xb, res_km1.K, res_km1.model, n_starts=10, n_final=3, seed=s,
                     start=(res_km1.pi, res_km1.mu, res_km1.Sigma) if res_km1.K > 1 else None)
        h1 = fit_lpa(Xb, res_k.K, res_k.model, n_starts=starts_h1[0], n_final=starts_h1[1], seed=s + 1)
        if np.isfinite(h0.loglik) and np.isfinite(h1.loglik):
            lrs.append(max(2 * (h1.loglik - h0.loglik), 0.0))
        if verbose and (b + 1) % 10 == 0:
            print(f'  BLRT {res_km1.K} vs {res_k.K}: {b + 1}/{B}', flush=True)
    lrs = np.array(lrs)
    p = (1 + (lrs >= LR_obs).sum()) / (1 + len(lrs))
    return LR_obs, p, lrs
