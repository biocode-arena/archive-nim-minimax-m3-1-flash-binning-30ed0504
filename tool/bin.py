#!/usr/bin/env python3
"""ContigCovar - metagenome binner by tetranucleotide composition and
multi-sample coverage covariance.

    bin.py <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> [threads]

Pipeline
  1. stream the FASTA, count canonical tetranucleotides per contig
  2. read the MetaBAT2-style depth table and align it to the contigs
  3. embed: length-weighted PCA of the 4-mer composition + log coverage
  4. fit a diagonal-covariance Gaussian mixture, select K by BIC
  5. assign every contig with a per-contig noise-inflated Gaussian likelihood
  6. write contig<TAB>bin
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from features import read_fasta_features, read_depth  # noqa: E402
from binning import (  # noqa: E402
    gmm_em, hard_assign, bic, EPS, _weighted_kmeanspp,
)

LOG_START = time.time()


def log(msg):
    sys.stderr.write("[%7.1fs] %s\n" % (time.time() - LOG_START, msg))
    sys.stderr.flush()


# --------------------------------------------------------------- parameters
def _param(name, default, cast=float):
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return cast(v)
    except ValueError:
        return default


LMIN_CLUSTER = _param("CC_LMIN", 1500, int)       # min contig length used to fit the mixture
MIN_KMERS = _param("CC_MINKM", 400, int)           # min valid tetranucleotides for a clustering contig
NCOMP_MAX = _param("CC_DMAX", 12, int)             # maximum number of composition PCs
NCOMP_MIN = _param("CC_DMIN", 3, int)              # minimum number of composition PCs
EIG_FRAC = _param("CC_EIG", 0.01)                 # keep PCs with eig > EIG_FRAC * largest
PCA_ALPHA = _param("CC_ALPHA", 0.5)                # PCA whitening exponent
W_COV = _param("CC_WCOV", 1.0)                     # weight of the coverage block in the fit
COV_REF_LEN = _param("CC_COVREF", 2000.0)          # reference length for the coverage noise model
K_LADDER = [3, 4, 5, 6, 8, 10, 13, 17, 22, 29, 38, 50, 65, 85, 110, 145,
            190, 250, 330, 430, 560, 730, 950, 1240, 1600, 2100, 2700]
EM_ITERS_LADDER = _param("CC_EML", 10, int)
EM_ITERS_FINAL = _param("CC_EMF", 40, int)
BIC_PENALTY = _param("CC_BICP", 2.0)               # multiplier on the BIC parameter penalty
MIN_ASSIGN_KMERS = _param("CC_MAKM", 100, int)
SEL_MAX = _param("CC_SELMAX", 40000, int)      # contigs used for model selection     # min valid kmers for a contig to be assigned


def read_manifest(path):
    if path in ("-", "", None):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line == "-":
                continue
            out.append(line)
    return out


def _norm_name(s):
    s = os.path.basename(s.strip())
    for suf in (".bam", ".sam", ".cram"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def match_samples(manifest, dp):
    """Column indices (mean, var) ordered like the manifest."""
    mean_names = dp["samples"]
    if not manifest:
        return [(i, i) for i in range(len(mean_names))]
    pairs = []
    norm_mean = [_norm_name(x) for x in mean_names]
    for m in manifest:
        key = _norm_name(m)
        hit = None
        for i, nm in enumerate(norm_mean):
            if nm == key or nm.startswith(key) or key.startswith(nm):
                hit = i
                break
        if hit is None and len(mean_names) == 1:
            hit = 0
        if hit is None:
            continue
        vhit = None
        base = mean_names[hit]
        for j, vn in enumerate(dp.get("var_names", [])):
            if _norm_name(vn) == _norm_name(base):
                vhit = j
                break
        pairs.append((hit, vhit))
    if not pairs:
        return [(i, i) for i in range(len(mean_names))]
    return pairs


def build_matrix(fa, dp, manifest):
    names = fa["names"]
    N = len(names)
    idx = {}
    for i, n in enumerate(dp["names"]):
        idx.setdefault(n, i)
    pairs = match_samples(manifest, dp)
    S = len(pairs)
    means = np.zeros((N, S))
    dvars = np.zeros((N, S))
    total = np.zeros(N)
    dmap = np.full(N, -1, dtype=np.int64)
    for i, n in enumerate(names):
        j = idx.get(n)
        if j is None:
            continue
        dmap[i] = j
        total[i] = dp["total"][j]
        for c, (mi, vi) in enumerate(pairs):
            means[i, c] = dp["mean"][j, mi] if dp["mean"].ndim == 2 else 0.0
            if vi is not None and dp["var"].ndim == 2 and dp["var"].shape[1] > vi:
                dvars[i, c] = dp["var"][j, vi]
    return means, dvars, total, dmap


def embed(fa, means, total):
    """Composition and coverage embeddings for every contig."""
    N = len(fa["names"])
    L = fa["length"].astype(np.float64)
    nv = fa["nvalid"].astype(np.float64)
    clus = (L >= LMIN_CLUSTER) & (nv >= MIN_KMERS)
    if clus.sum() < 4:
        clus = (L >= 1000) & (nv >= 100)
    if clus.sum() < 4:
        clus = nv > 0
    log("clustering contigs: %d / %d" % (int(clus.sum()), N))

    w = np.minimum(L, 20000.0)
    w = np.where(clus, w, 0.0)
    wsum = w.sum()
    if wsum <= 0:
        w = np.ones(N)
    else:
        w = w * (N / wsum)

    rel = np.zeros((N, fa["kmers"].shape[1]), dtype=np.float32)
    ok = nv > 0
    rel[ok] = fa["kmers"][ok] / nv[ok, None]
    Rcl = rel[clus].astype(np.float64)
    wcl = w[clus]
    mu = (wcl[:, None] * Rcl).sum(0) / wcl.sum()
    Rc = Rcl - mu
    cov = (Rc * wcl[:, None]).T @ Rc / wcl.sum()
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    vals = np.maximum(vals, 1e-12)
    ncomp = int(np.sum(vals > EIG_FRAC * vals[0]))
    ncomp = int(np.clip(ncomp, NCOMP_MIN, min(NCOMP_MAX, len(vals))))
    vals = vals[:ncomp]
    vecs = vecs[:, :ncomp]
    scale = vals ** (-PCA_ALPHA)
    scores = (rel.astype(np.float64) - mu) @ (vecs * scale)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    log("composition PCA: %d components, eig %.3g .. %.3g" %
        (ncomp, vals[0], vals[-1]))

    # sampling-noise variance of each principal direction for a contig with
    # nvalid tetranucleotides:  var_d = a_d / nvalid
    rbar = mu
    a_d = (vecs ** 2).T @ (rbar * (1.0 - rbar))
    noise_comp_scale = (scale ** 2) * a_d

    # ------------------------------------------------------- coverage block
    S = means.shape[1]
    cov_scores = np.zeros((N, 0))
    if S > 0:
        eps = np.zeros(S)
        for s in range(S):
            pos = means[clus, s]
            pos = pos[pos > 0]
            eps[s] = max(0.01 * (np.median(pos) if pos.size else 1.0), 1e-3)
        logd = np.log(means + eps[None, :])
        for s in range(S):
            v = logd[clus, s]
            lo = np.percentile(v, 0.5) - 3.0
            hi = np.percentile(v, 99.5) + 3.0
            np.clip(logd[:, s], lo, hi, out=logd[:, s])
        cent = (wcl[:, None] * logd[clus]).sum(0) / wcl.sum()
        logd -= cent[None, :]
        sd = np.sqrt((wcl[:, None] * logd[clus] ** 2).sum(0) / wcl.sum())
        sd = np.where(sd > 1e-8, sd, 1.0)
        logd /= sd[None, :]
        cov_scores = logd
    elif total is not None and total.size:
        t = total.copy()
        med = np.median(t[clus]) if clus.any() else np.median(t)
        t = np.log(np.maximum(t, 1e-3 * max(med, 1e-3)))
        c = (wcl * t[clus]).sum() / wcl.sum()
        t -= c
        sdv = np.sqrt((wcl * t[clus] ** 2).sum() / wcl.sum()) or 1.0
        t /= sdv
        cov_scores = t[:, None]
    return {
        "clus": clus, "w": w, "scores": scores, "cov": cov_scores,
        "noise_comp_scale": noise_comp_scale, "nvalid": nv, "length": L,
    }


def fit_mixture(Z, w, clus, log=log):
    """Fit mixtures over a ladder of K and select K by BIC.

    Model selection runs on a length-weighted subsample so that the cost
    stays linear in the number of contigs; the selected model is refitted on
    all clustering contigs.
    """
    idx = np.flatnonzero(clus)
    n_eff = w[idx].sum()
    maxk = max(2, min(K_LADDER[-1], int(idx.size // 4), 4000))
    ks = [k for k in K_LADDER if k <= maxk]
    if not ks:
        ks = [max(2, min(4, int(idx.size)))]
    # subsample for model selection
    if idx.size > SEL_MAX:
        rng = np.random.default_rng(23)
        p = w[idx] / w[idx].sum()
        sub = rng.choice(idx.size, size=SEL_MAX, replace=False, p=p)
        sub.sort()
        sidx = idx[sub]
    else:
        sidx = idx
    Zs = Z[sidx]
    ws = w[sidx]
    K0 = ks[0]
    rng = np.random.default_rng(17)
    mu, var, pi = _weighted_kmeanspp(Zs, ws, K0, rng)
    pi, mu, var, _ = gmm_em(Zs, ws, pi, mu, var, iters=EM_ITERS_LADDER)
    assign = hard_assign(Zs, pi, mu, var)
    results = {K0: (pi, mu, var)}
    for K in ks[1:]:
        while mu.shape[0] < K:
            nsplit = min(K - mu.shape[0], max(1, K // 4))
            for _ in range(nsplit):
                pi, mu, var = split_component(Zs, ws, pi, mu, var, assign)
            pi, mu, var, _ = gmm_em(Zs, ws, pi, mu, var, iters=EM_ITERS_LADDER)
            assign = hard_assign(Zs, pi, mu, var)
        pi, mu, var, _ = gmm_em(Zs, ws, pi, mu, var, iters=EM_ITERS_LADDER)
        assign = hard_assign(Zs, pi, mu, var)
        results[K] = (pi, mu, var)
    bestK, bestBIC = None, np.inf
    nsub = ws.sum()
    for K in sorted(results):
        pi, mu, var = results[K]
        pi, mu, var, ll = gmm_em(Zs, ws, pi, mu, var, iters=2)
        Kd, d = mu.shape
        p = Kd * (2 * d + 1) - 1
        b = -2.0 * ll + BIC_PENALTY * p * np.log(max(nsub, 2.0))
        log("  K=%5d ll=%13.1f bic=%13.1f" % (K, ll, b))
        if b < bestBIC:
            bestBIC, bestK = b, K
    pi, mu, var = results[bestK]
    # refit on all clustering contigs, warm started from the subsample fit
    Zc = Z[idx]
    wc = w[idx]
    pi = np.maximum(pi, 1e-9)
    pi = pi / pi.sum()
    iters = EM_ITERS_FINAL if idx.size <= 200000 else max(15, EM_ITERS_FINAL // 2)
    pi, mu, var, ll = gmm_em(Zc, wc, pi, mu, var, iters=iters)
    return pi, mu, var, bestK


def split_component(X, w, pi, mu, var, assign):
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
        sd = float(np.sqrt(max((ww * proj ** 2).sum() / max(ww.sum(), EPS), EPS)))
        new_mu = np.vstack([m - 0.5 * sd * d, m + 0.5 * sd * d])
        new_var = np.maximum(np.array([var[k], var[k]]), 1e-8)
        new_pi = np.array([pi[k] * 0.5, pi[k] * 0.5])
        mu = np.vstack([mu[:k], new_mu, mu[k + 1:]])
        var = np.vstack([var[:k], new_var, var[k + 1:]])
        pi = np.concatenate([pi[:k], new_pi, pi[k + 1:]])
        return pi, mu, var
    k = int(np.argmax(pi))
    mu = np.vstack([mu, mu[k]])
    var = np.vstack([var, var[k]])
    pi = np.concatenate([pi, pi[k]])
    return pi, mu, var


def cov_noise_model(Z, pi, mu, var, assign, clus, w, ncov, dcomp):
    """Robust within-cluster scale of the coverage coordinates."""
    if ncov == 0:
        return np.zeros(ncov)
    ac = assign[clus]
    sc = np.zeros(ncov)
    for s in range(ncov):
        r = Z[clus, dcomp + s] - mu[ac, dcomp + s]
        med = np.median(r)
        sc[s] = 1.4826 * np.median(np.abs(r - med))
    return sc


def assign_contigs(Z, pi, mu, var, emb, fa, cov_scale):
    """Noise-aware assignment of every contig to a bin."""
    N, D = Z.shape
    K = mu.shape[0]
    dcomp = emb["scores"].shape[1]
    dcov = D - dcomp
    clus = emb["clus"]
    nv = emb["nvalid"]
    L = emb["length"]
    # reference composition noise of the clustering contigs
    nc_ref = np.zeros(dcomp)
    if clus.any():
        inv_n = 1.0 / np.maximum(nv[clus], 1.0)
        nc_ref = (emb["noise_comp_scale"][None, :] * inv_n[:, None]).mean(0)
    sig_c = np.maximum(var[:, :dcomp] - nc_ref[None, :], 1e-9)
    out = np.full(N, -1, dtype=np.int64)
    block = int(np.clip(2.0e7 / max(K * max(dcomp, 1), 1), 256, 20000))
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        Zi = Z[i0:i1]
        ncl = emb["noise_comp_scale"][None, :] / np.maximum(nv[i0:i1, None], 1.0)
        Tc = sig_c[None, :, :] + ncl[:, None, :]
        quad_c = ((Zi[:, None, :dcomp] - mu[None, :, :dcomp]) ** 2 / Tc).sum(2)
        ll = -0.5 * quad_c - 0.5 * np.log(Tc).sum(2)
        if dcov:
            scale = np.maximum(cov_scale, 1e-9)
            frac = np.minimum(COV_REF_LEN / np.maximum(L[i0:i1], 1.0), 1.0)
            nvl = (scale[None, :] ** 2) * frac[:, None]
            sig_v = np.maximum(var[:, dcomp:], 1e-9)
            Tv = sig_v[None, :, :] + nvl[:, None, :]
            quad_v = ((Zi[:, None, dcomp:] - mu[None, :, dcomp:]) ** 2 / Tv).sum(2)
            ll = ll - 0.5 * quad_v - 0.5 * np.log(Tv).sum(2)
        out[i0:i1] = ll.argmax(1)
    return out


def main(argv):
    if len(argv) < 5:
        sys.stderr.write(__doc__)
        return 2
    contigs, depth_path, manifest_path, out_path = argv[1:5]

    fa = read_fasta_features(contigs)
    log("read %d contigs, %d bp" % (len(fa["names"]), int(fa["length"].sum())))
    dp = read_depth(depth_path)
    log("depth table: %d rows, %d samples" % (len(dp["names"]), len(dp["samples"])))
    manifest = read_manifest(manifest_path)
    means, dvars, total, dmap = build_matrix(fa, dp, manifest)
    log("matched %d/%d contigs to depth rows" % (int((dmap >= 0).sum()), len(fa["names"])))

    emb = embed(fa, means, total)
    N = len(fa["names"])
    clus = emb["clus"]
    w = emb["w"]
    comp = emb["scores"]
    cov = emb["cov"]
    dcomp = comp.shape[1]
    dcov = cov.shape[1]
    Z = np.hstack([comp, cov * W_COV]) if dcov else comp.copy()
    log("feature space: %d composition + %d coverage dimensions" % (dcomp, dcov))

    pi, mu, var, bestK = fit_mixture(Z, w, clus)
    log("selected K=%d" % bestK)

    assign = hard_assign(Z, pi, mu, var)
    cov_scale = cov_noise_model(Z, pi, mu, var, assign, clus, w, dcov, dcomp)
    if dcov:
        log("coverage residual scale: %s" % np.round(cov_scale, 4))
    assign = assign_contigs(Z, pi, mu, var, emb, fa, cov_scale)

    # drop assignments for contigs without usable composition information
    nvalid = emb["nvalid"]
    for i in range(N):
        if nvalid[i] < MIN_ASSIGN_KMERS:
            assign[i] = -1

    nbins = 0
    with open(out_path, "w") as fh:
        for i, nm in enumerate(fa["names"]):
            a = assign[i]
            if a < 0:
                continue
            nbins = max(nbins, a + 1)
            fh.write("%s\tbin.%03d\n" % (nm, a + 1))
    log("wrote %d contigs in %d bins" % (int((assign >= 0).sum()), nbins))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
