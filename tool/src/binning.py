"""Clustering core for the ContigCovar binner.

Original implementation: weighted PCA embedding of canonical tetranucleotide
composition, coverage-profile embedding, and a diagonal-covariance Gaussian
mixture fitted by expectation maximisation with automatic model selection.
"""

import numpy as np

EPS = 1e-12


# ------------------------------------------------------------------ helpers

def _logsumexp_rows(lp):
    mx = lp.max(axis=1, keepdims=True)
    out = mx + np.log(np.exp(lp - mx).sum(axis=1, keepdims=True))
    return out[:, 0]


def _weighted_kmeanspp(X, w, K, rng):
    """Weighted k-means++ seeding.  Returns (mu, var, pi)."""
    N, d = X.shape
    centers = np.empty((K, d), dtype=np.float64)
    first = rng.choice(N, p=w / w.sum()) if w.sum() > 0 else 0
    centers[0] = X[first]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for k in range(1, K):
        p = w * d2
        s = p.sum()
        if not np.isfinite(s) or s <= 0:
            centers[k] = X[rng.integers(N)]
        else:
            centers[k] = X[rng.choice(N, p=p / s)]
        nd = ((X - centers[k]) ** 2).sum(1)
        np.minimum(d2, nd, out=d2)
    mu = centers
    # initial variances from weighted assignment
    var = np.empty((K, d))
    pi = np.empty(K)
    dist = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(2) if N * K * d < 4e8 else None
    if dist is None:
        assign = np.empty(N, dtype=np.int64)
        for k in range(K):
            nd = ((X - mu[k]) ** 2).sum(1)
            better = nd < (dist if dist is not None else np.inf)
            assign[better] = k
            if dist is None:
                dist = nd
        dist = None
    else:
        assign = dist.argmin(1)
    for k in range(K):
        sel = assign == k
        ww = w[sel]
        if ww.sum() <= 0:
            var[k] = X.var(0) + 1e-6
            pi[k] = 1.0 / K
            continue
        mu[k] = (ww[:, None] * X[sel]).sum(0) / ww.sum()
        var[k] = (ww[:, None] * (X[sel] - mu[k]) ** 2).sum(0) / ww.sum() + 1e-6
        pi[k] = ww.sum()
    pi /= pi.sum()
    return mu, var, pi


def gmm_em(X, w, pi, mu, var, iters=30, block=None, min_var=1e-8):
    """Weighted EM for a diagonal-covariance Gaussian mixture.

    Returns (pi, mu, var, loglik).
    """
    N, d = X.shape
    K = mu.shape[0]
    if block is None:
        block = int(np.clip(3.0e7 / max(K, 1), 1000, 20000))
    X2 = X * X
    ll = -np.inf
    for _ in range(iters):
        nk = np.zeros(K)
        s1 = np.zeros((K, d))
        s2 = np.zeros((K, d))
        ll = 0.0
        for i0 in range(0, N, block):
            i1 = min(N, i0 + block)
            Xb = X[i0:i1]
            X2b = X2[i0:i1]
            wb = w[i0:i1]
            invvar = 1.0 / var
            quad = X2b @ invvar.T - 2.0 * (Xb @ (mu * invvar).T) + (mu * mu * invvar).sum(1)[None, :]
            lp = (np.log(pi)[None, :] - 0.5 * np.log(2.0 * np.pi * var).sum(1)[None, :]
                  - 0.5 * quad)
            lse = _logsumexp_rows(lp)
            ll += float((wb * lse).sum())
            resp = np.exp(lp - lse[:, None])
            rw = resp * wb[:, None]
            nk += rw.sum(0)
            s1 += resp.T @ (wb[:, None] * Xb)
            s2 += resp.T @ (wb[:, None] * X2b)
        good = nk > 0
        pi_new = np.where(good, nk, 0.0)
        pi_new = pi_new / max(pi_new.sum(), EPS)
        mu_new = mu.copy()
        var_new = var.copy()
        mu_new[good] = s1[good] / nk[good, None]
        v = s2[good] / nk[good, None] - mu_new[good] ** 2
        var_new[good] = np.maximum(v, min_var)
        pi, mu, var = pi_new, mu_new, var_new
    return pi, mu, var, ll


def _split_component(X, w, pi, mu, var, assign, resid):
    """Split the component with the largest weighted spread into two."""
    K = mu.shape[0]
    weight = pi * (var.mean(1) + EPS)
    order = np.argsort(weight)[::-1]
    for k in order:
        sel = assign == k
        if sel.sum() < 4:
            continue
        ww = w[sel]
        Xs = X[sel]
        m = (ww[:, None] * Xs).sum(0) / max(ww.sum(), EPS)
        Y = Xs - m
        cov = (Y * ww[:, None]).T @ Y / max(ww.sum(), EPS)
        evals, evecs = np.linalg.eigh(cov)
        d = evecs[:, -1]
        proj = Y @ d
        sd = math_sqrt(max((ww * proj ** 2).sum() / max(ww.sum(), EPS), EPS))
        new_mu = np.vstack([m - 0.5 * sd * d, m + 0.5 * sd * d])
        new_var = np.maximum(np.array([var[k], var[k]]), 1e-8)
        new_pi = np.array([pi[k] * 0.5, pi[k] * 0.5])
        mu = np.vstack([mu[:k], new_mu, mu[k + 1:]])
        var = np.vstack([var[:k], new_var, var[k + 1:]])
        pi = np.concatenate([pi[:k], new_pi, pi[k + 1:]])
        return pi, mu, var, k
    # fallback: duplicate the heaviest component
    k = int(np.argmax(pi))
    mu = np.vstack([mu, mu[k]])
    var = np.vstack([var, var[k]])
    pi = np.concatenate([pi, pi[k]])
    return pi, mu, var, k


def math_sqrt(x):
    return float(np.sqrt(max(x, 0.0)))


def fit_ladder(X, w, ks, iters=12, seed=0, verbose=False):
    """Fit a sequence of mixtures with increasing K (warm started)."""
    rng = np.random.default_rng(seed)
    K0 = max(2, min(ks[0], X.shape[0] // 3))
    mu, var, pi = _weighted_kmeanspp(X, w, K0, rng)
    pi, mu, var, _ = gmm_em(X, w, pi, mu, var, iters=iters)
    assign = hard_assign(X, pi, mu, var)
    results = {K0: (pi, mu, var)}
    for K in ks:
        if K <= K0:
            continue
        pi, mu, var, _ = gmm_em(X, w, pi, mu, var, iters=iters)
        assign = hard_assign(X, pi, mu, var)
        while mu.shape[0] < K:
            pi, mu, var, _ = _split_component(X, w, pi, mu, var, assign, None)
            pi, mu, var, _ = gmm_em(X, w, pi, mu, var, iters=iters)
            assign = hard_assign(X, pi, mu, var)
        results[K] = (pi, mu, var)
        if verbose:
            print("  fitted K=%d" % K, flush=True)
    return results


def gmm_em_tied(X, w, pi, mu, var, iters=30, block=20000, min_var=1e-10):
    """Weighted EM for a Gaussian mixture with a tied (shared) diagonal covariance.

    Only the component means and weights are free; the per-coordinate variance
    is pooled over components.  This stops the model from carving one genome
    into several sub-clusters along directions where contigs of the same
    genome naturally scatter.
    """
    N, d = X.shape
    K = mu.shape[0]
    X2 = X * X
    ll = -np.inf
    var = np.maximum(np.asarray(var, dtype=np.float64).ravel(), min_var)
    for _ in range(iters):
        nk = np.zeros(K)
        s1 = np.zeros((K, d))
        s2 = np.zeros((K, d))
        ll = 0.0
        invvar = 1.0 / var
        const = float(np.log(2.0 * np.pi * var).sum())
        for i0 in range(0, N, block):
            i1 = min(N, i0 + block)
            Xb = X[i0:i1]
            X2b = X2[i0:i1]
            wb = w[i0:i1]
            quad = (X2b @ invvar)[:, None] - 2.0 * (Xb @ (mu * invvar).T) + (mu * mu * invvar).sum(1)[None, :]
            lp = np.log(pi)[None, :] - 0.5 * const - 0.5 * quad
            lse = _logsumexp_rows(lp)
            ll += float((wb * lse).sum())
            resp = np.exp(lp - lse[:, None])
            rw = resp * wb[:, None]
            nk += rw.sum(0)
            s1 += resp.T @ (wb[:, None] * Xb)
            s2 += resp.T @ (wb[:, None] * X2b)
        good = nk > 0
        pi_new = np.where(good, nk, 0.0)
        pi_new = pi_new / max(pi_new.sum(), EPS)
        mu_new = mu.copy()
        mu_new[good] = s1[good] / nk[good, None]
        # pooled within-component variance
        num = s2.sum(0) - (s1 * mu_new).sum(0)
        den = nk.sum()
        var_new = np.maximum(num / max(den, EPS), min_var)
        pi, mu, var = pi_new, mu_new, var_new
    return pi, mu, var, ll


def bic_tied(pi, mu, var, ll, n_eff):
    K, d = mu.shape
    p = K * d + d
    return -2.0 * ll + p * np.log(max(n_eff, 2.0))


def entropy_term(X, pi, mu, var, w, block=20000):
    """Weighted mean per-point entropy of the responsibilities (ICL term)."""
    N = X.shape[0]
    var = np.asarray(var, dtype=np.float64)
    tied = (var.ndim == 1)
    invvar = 1.0 / var
    if tied:
        logdet = float(np.log(2.0 * np.pi * var).sum())
        muw = mu * invvar
        musq = (mu * mu * invvar).sum(1)
    else:
        logdet = np.log(2.0 * np.pi * var).sum(1)
        muw = mu * invvar
        musq = (mu * mu * invvar).sum(1)
    tot = 0.0
    wsum = max(w.sum(), EPS)
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        Xb = X[i0:i1]
        if tied:
            quad = (Xb * Xb) @ invvar[:, None] - 2.0 * (Xb @ muw.T) + musq[None, :]
            lp = np.log(pi)[None, :] - 0.5 * logdet - 0.5 * quad
        else:
            quad = (Xb * Xb) @ invvar.T - 2.0 * (Xb @ muw.T) + musq[None, :]
            lp = np.log(pi)[None, :] - 0.5 * logdet[None, :] - 0.5 * quad
        lse = _logsumexp_rows(lp)
        resp = np.exp(lp - lse[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -(resp * np.where(resp > 0, np.log(resp), 0.0)).sum(1)
        tot += float((w[i0:i1] * h).sum())
    return tot / wsum


def icl(pi, mu, var, ll, n_eff, ent):
    if np.asarray(var).ndim == 1:
        K, d = mu.shape
        p = K * d + d
    else:
        K, d = mu.shape
        p = K * (2 * d + 1) - 1
    return -2.0 * ll + p * np.log(max(n_eff, 2.0)) + 2.0 * ent


def hard_assign(X, pi, mu, var, block=20000):
    N = X.shape[0]
    K = mu.shape[0]
    out = np.empty(N, dtype=np.int32)
    var = np.asarray(var, dtype=np.float64)
    tied = (var.ndim == 1)
    invvar = 1.0 / var
    if tied:
        logdet = float(np.log(2.0 * np.pi * var).sum())
        muw = mu * invvar
        musq = (mu * mu * invvar).sum(1)
    else:
        logdet = np.log(2.0 * np.pi * var).sum(1)
        muw = mu * invvar
        musq = (mu * mu * invvar).sum(1)
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        Xb = X[i0:i1]
        if tied:
            quad = (Xb * Xb) @ invvar[:, None] - 2.0 * (Xb @ muw.T) + musq[None, :]
            lp = np.log(pi)[None, :] - 0.5 * logdet - 0.5 * quad
        else:
            quad = (Xb * Xb) @ invvar.T - 2.0 * (Xb @ muw.T) + musq[None, :]
            lp = np.log(pi)[None, :] - 0.5 * logdet[None, :] - 0.5 * quad
        out[i0:i1] = lp.argmax(1)
    return out


def bic(pi, mu, var, ll, n_eff):
    K, d = mu.shape
    p = K * (2 * d + 1) - 1
    return -2.0 * ll + p * np.log(max(n_eff, 2.0))
