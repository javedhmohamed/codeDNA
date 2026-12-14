#!/usr/bin/env python3
"""
Pipeline for "Enhancing DNA Sequence Classification Robustness via k-mer
Occurrence Statistics and Probabilistic Error Weighting".

Implements, in the order the paper describes them:
  1. read simulation with controlled base substitution error
  2. k-mer count and depth extraction (Bloom filter cascade + exact reference)
  3. mixture model on the k-mer count histogram fitted by differential evolution
  4. feature construction: baseline count vector vs. TF-IDF + error weighting

All statistics that touch the training set (IDF, count histogram, mixture model)
are fitted on training reads only and applied unchanged to test sequences.
"""
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import nbinom

# ---------------------------------------------------------------- encoding

_LUT = np.full(256, -1, dtype=np.int8)
for _i, _c in enumerate(b"ACGT"):
    _LUT[_c] = _i


def encode(seq: str) -> np.ndarray:
    """Map a DNA string to int8 codes; anything outside ACGT becomes -1."""
    return _LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]


def kmer_codes_1d(codes: np.ndarray, k: int) -> np.ndarray:
    """Integer code of every valid k-mer in a single encoded sequence."""
    if codes.size < k:
        return np.empty(0, dtype=np.int64)
    win = np.lib.stride_tricks.sliding_window_view(codes, k)
    valid = (win >= 0).all(axis=1)
    powers = (4 ** np.arange(k - 1, -1, -1)).astype(np.int64)
    vals = win.astype(np.int64) @ powers
    return vals[valid]


def kmer_codes_2d(reads: np.ndarray, k: int):
    """k-mer codes for a (n_reads, read_len) array.

    Returns (codes, read_index) flattened over valid positions.
    """
    n, rl = reads.shape
    if rl < k:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    win = np.lib.stride_tricks.sliding_window_view(reads, k, axis=1)
    valid = (win >= 0).all(axis=2)
    powers = (4 ** np.arange(k - 1, -1, -1)).astype(np.int64)
    vals = win.astype(np.int64) @ powers
    ridx = np.broadcast_to(np.arange(n)[:, None], vals.shape)
    return vals[valid], ridx[valid]


# ------------------------------------------------------------ simulation

def simulate_reads(seq_codes, read_len, coverage, err_rate, rng):
    """Sample reads from one sequence and apply independent base substitutions.

    Substitution picks one of the three other bases uniformly, so the realised
    per-base error rate equals err_rate exactly.
    """
    L = seq_codes.size
    rl = int(min(read_len, L))
    if rl < 1:
        return np.empty((0, 0), dtype=np.int8)
    n_reads = max(1, int(round(L * coverage / rl)))
    max_start = L - rl
    starts = rng.integers(0, max_start + 1, size=n_reads) if max_start > 0 else np.zeros(n_reads, int)
    idx = starts[:, None] + np.arange(rl)[None, :]
    reads = seq_codes[idx]

    if err_rate > 0:
        hit = (rng.random(reads.shape) < err_rate) & (reads >= 0)
        shift = rng.integers(1, 4, size=reads.shape).astype(np.int8)
        reads = np.where(hit, (reads + shift) % 4, reads).astype(np.int8)
    return reads


# ------------------------------------------- Bloom filter cascade (real)

class BloomFilter:
    """Classic Bloom filter over a fixed bit array with h hash functions."""

    def __init__(self, capacity, fpr=1e-3, seed=0):
        capacity = max(1, int(capacity))
        m = int(np.ceil(-capacity * np.log(fpr) / (np.log(2) ** 2)))
        self.m = max(8, m)
        self.h = max(1, int(round((self.m / capacity) * np.log(2))))
        self.bits = np.zeros(self.m, dtype=bool)
        rs = np.random.default_rng(seed)
        self._a = rs.integers(1, 2 ** 31 - 1, size=self.h).astype(np.int64)
        self._b = rs.integers(0, 2 ** 31 - 1, size=self.h).astype(np.int64)

    def _slots(self, keys):
        keys = np.asarray(keys, dtype=np.int64).reshape(-1, 1)
        return ((keys * self._a + self._b) % 2147483647) % self.m

    def contains(self, keys):
        return self.bits[self._slots(keys)].all(axis=1)

    def add(self, keys):
        self.bits[self._slots(keys).ravel()] = True

    def nbytes(self):
        return self.bits.nbytes


class CountingBloomFilter:
    """Counting Bloom filter; estimate is the minimum across its h counters."""

    def __init__(self, capacity, fpr=1e-3, seed=0, dtype=np.uint16):
        capacity = max(1, int(capacity))
        m = int(np.ceil(-capacity * np.log(fpr) / (np.log(2) ** 2)))
        self.m = max(8, m)
        self.h = max(1, int(round((self.m / capacity) * np.log(2))))
        self.counts = np.zeros(self.m, dtype=dtype)
        self.max = np.iinfo(dtype).max
        rs = np.random.default_rng(seed)
        self._a = rs.integers(1, 2 ** 31 - 1, size=self.h).astype(np.int64)
        self._b = rs.integers(0, 2 ** 31 - 1, size=self.h).astype(np.int64)

    def _slots(self, keys):
        keys = np.asarray(keys, dtype=np.int64).reshape(-1, 1)
        return ((keys * self._a + self._b) % 2147483647) % self.m

    def add(self, keys):
        flat = self._slots(keys).ravel()
        np.add.at(self.counts, flat, 1)
        np.minimum(self.counts, self.max, out=self.counts)

    def estimate(self, keys):
        return self.counts[self._slots(keys)].min(axis=1)

    def nbytes(self):
        return self.counts.nbytes


def extract_bloom(all_reads, k, n_distinct_hint, fpr=1e-3, seed=0):
    """Count and depth via the cascade described in Section III-B.

    A per-read Bloom filter gates the depth counter so each k-mer increments
    depth at most once per read. Returns (count_cbf, depth_cbf, bytes_used).
    """
    cap = max(16, int(n_distinct_hint))
    existence = BloomFilter(cap, fpr, seed)
    count_cbf = CountingBloomFilter(cap, fpr, seed + 1)
    depth_cbf = CountingBloomFilter(cap, fpr, seed + 2)

    for reads in all_reads:
        if reads.size == 0:
            continue
        for row in reads:
            codes = kmer_codes_1d(row, k)
            if codes.size == 0:
                continue
            count_cbf.add(codes)
            existence.add(codes)
            # read-level filter: small, rebuilt and discarded per read
            read_bf = BloomFilter(max(8, codes.size), 1e-4, seed + 3)
            seen = read_bf.contains(codes)
            fresh = codes[~seen]
            if fresh.size:
                # de-duplicate within the read before incrementing depth
                fresh_u = np.unique(fresh)
                depth_cbf.add(fresh_u)
                read_bf.add(fresh_u)

    used = existence.nbytes() + count_cbf.nbytes() + depth_cbf.nbytes()
    return count_cbf, depth_cbf, used


# ------------------------------------------------- exact extraction (fast)

def extract_corpus(seq_list, k, read_len, coverage, err_rate, rng):
    """Per-sequence k-mer count and per-sequence read-depth contribution.

    Returned as sparse matrices so that any subset of sequences (a CV training
    fold) can be summed to give that fold's global count and depth without
    re-simulating reads. This is what keeps fold statistics free of test data.

    tf_csr[j, x]  = occurrences of k-mer x across the reads of sequence j
    dfc_csr[j, x] = number of reads of sequence j that contain k-mer x
    nreads[j]     = reads generated for sequence j
    """
    from scipy import sparse

    V = 4 ** k
    n = len(seq_list)
    rows_t, cols_t, vals_t = [], [], []
    rows_d, cols_d, vals_d = [], [], []
    nreads = np.zeros(n, dtype=np.int64)

    for j, codes in enumerate(seq_list):
        reads = simulate_reads(codes, read_len, coverage, err_rate, rng)
        if reads.size == 0:
            continue
        nreads[j] = reads.shape[0]
        vals, ridx = kmer_codes_2d(reads, k)
        if vals.size == 0:
            continue

        u, cnt = np.unique(vals, return_counts=True)
        rows_t.append(np.full(u.size, j, dtype=np.int32))
        cols_t.append(u.astype(np.int32))
        vals_t.append(cnt.astype(np.float32))

        pair = ridx.astype(np.int64) * V + vals
        up = np.unique(pair)
        ud, dc = np.unique(up % V, return_counts=True)
        rows_d.append(np.full(ud.size, j, dtype=np.int32))
        cols_d.append(ud.astype(np.int32))
        vals_d.append(dc.astype(np.float32))

    def build(rows, cols, vals):
        if not rows:
            return sparse.csr_matrix((n, V), dtype=np.float32)
        return sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, V), dtype=np.float32)

    return build(rows_t, cols_t, vals_t), build(rows_d, cols_d, vals_d), nreads


def extract_exact(seq_list, k, read_len, coverage, err_rate, rng):
    """Exact per-sequence count and global depth from simulated reads.

    Returns
      tf    : (n_seq, 4**k) per-sequence k-mer counts over its own reads
      df    : (4**k,)       number of distinct reads containing each k-mer
      total : (4**k,)       global count of each k-mer across all reads
      n_reads : int         total reads generated
    """
    V = 4 ** k
    n = len(seq_list)
    tf = np.zeros((n, V), dtype=np.float32)
    df = np.zeros(V, dtype=np.int64)
    total = np.zeros(V, dtype=np.int64)
    n_reads = 0

    for j, codes in enumerate(seq_list):
        reads = simulate_reads(codes, read_len, coverage, err_rate, rng)
        if reads.size == 0:
            continue
        vals, ridx = kmer_codes_2d(reads, k)
        if vals.size == 0:
            n_reads += reads.shape[0]
            continue
        tf[j] = np.bincount(vals, minlength=V)
        total += np.bincount(vals, minlength=V)
        # one increment per (read, k-mer) pair
        pair = ridx.astype(np.int64) * V + vals
        uniq = np.unique(pair)
        df += np.bincount((uniq % V), minlength=V)
        n_reads += reads.shape[0]

    return tf, df, total, n_reads


# --------------------------------------------------- mixture model via DE

def _nb_pmf(c, mu, r):
    mu = max(mu, 1e-6)
    r = max(r, 1e-6)
    p = r / (r + mu)
    return nbinom.pmf(c, r, p)


def _coverage_hint(obs):
    """Central location of the genuine k-mer component.

    Corpus-level histograms do not show the tight coverage peak seen in
    single-genome spectra, so the weighted median of the count distribution is
    used instead of a peak search: it is dominated by genuine k-mers and is not
    pulled around by the low-count error spike.
    """
    if obs.size < 3:
        return max(2.0, obs.size / 2.0)
    cum = np.cumsum(obs)
    tot = cum[-1]
    if tot <= 0:
        return 2.0
    med = int(np.searchsorted(cum, 0.5 * tot)) + 1
    return max(2.0, float(med))


def fit_mixture(hist_counts, max_c=None, seed=0, maxiter=60):
    """Fit H(c) = pi_e f_e + pi_het f_het + pi_hom f_hom by differential evolution.

    hist_counts: array where index c holds the number of distinct k-mers with
    global count c. Objective is absolute deviation from the normalised
    histogram, as specified in the paper.

    Returns dict with the fitted parameters and P(error | c) for c = 0..max_c.
    """
    h = np.asarray(hist_counts, dtype=float)
    if max_c is None:
        max_c = len(h) - 1
    # cap the fitted range for speed; the tail carries almost no error mass
    max_c = int(min(max_c, len(h) - 1, 600))
    if max_c < 3:
        return None
    c = np.arange(1, max_c + 1)
    obs = h[1:max_c + 1]
    s = obs.sum()
    if s <= 0:
        return None
    obs = obs / s

    lam_hint = _coverage_hint(obs)

    # mu_e is parameterised as a fraction of mu_hom so the error component is
    # always the left-most one; this removes the label-swapping optimum.
    def model(params):
        pi_e, pi_het, frac, mu_hom, r_e, r_g = params
        pi_e = np.clip(pi_e, 0, 1)
        pi_het = np.clip(pi_het, 0, 1 - pi_e)
        pi_hom = max(0.0, 1.0 - pi_e - pi_het)
        mu_e = max(0.2, frac * mu_hom)
        fe = _nb_pmf(c, mu_e, r_e)
        fh = _nb_pmf(c, mu_hom / 2.0, r_g)
        fo = _nb_pmf(c, mu_hom, r_g)
        return pi_e * fe + pi_het * fh + pi_hom * fo, (pi_e, fe), (pi_het, fh), (pi_hom, fo)

    def obj(params):
        H, _, _, _ = model(params)
        return float(np.abs(H - obs).sum())

    # Anchor the genomic component to the bulk of the observed data. Without
    # this the optimiser can park mu_hom at its lower bound and leave the real
    # counts in a tail where only the error component has finite density.
    nz = np.nonzero(obs)[0]
    c_min = float(nz[0] + 1) if nz.size else 1.0
    lo_hom = max(2.0, lam_hint * 0.5, c_min * 0.8)
    hi_hom = max(lo_hom + 1.0, min(lam_hint * 2.5, max_c * 0.95))
    bounds = [
        (0.0, 0.99),      # pi_e
        (0.0, 0.99),      # pi_het
        (0.005, 0.30),    # mu_e / mu_hom
        (lo_hom, hi_hom), # mu_hom
        (0.05, 50.0),     # r_e
        (0.5, 300.0),     # r_g
    ]

    res = differential_evolution(
        obj, bounds, seed=seed, maxiter=maxiter, popsize=20,
        tol=1e-7, polish=True, init="sobol",
    )

    H, (pi_e, fe), (pi_het, fh), (pi_hom, fo) = model(res.x)

    # Posterior in log space. Computing pi_e*f_e/H directly underflows in the
    # high-count tail, where every component pmf rounds to zero; the resulting
    # 0/0 would otherwise be read as "certainly an error" and would zero out the
    # most frequent k-mers, which is the opposite of the intended behaviour.
    pi_e_f, pi_het_f, pi_hom_f = res.x[0], res.x[1], None
    pi_e_f = float(np.clip(pi_e_f, 0, 1))
    pi_het_f = float(np.clip(pi_het_f, 0, 1 - pi_e_f))
    pi_hom_f = max(0.0, 1.0 - pi_e_f - pi_het_f)
    mu_hom_f = float(res.x[3])
    mu_e_f = max(0.2, float(res.x[2]) * mu_hom_f)
    r_e_f, r_g_f = float(res.x[4]), float(res.x[5])

    def _log_nb(cc, mu, r):
        mu = max(mu, 1e-6)
        r = max(r, 1e-6)
        return nbinom.logpmf(cc, r, r / (r + mu))

    tiny = -1e300
    with np.errstate(divide="ignore", invalid="ignore"):
        le = (np.log(pi_e_f) if pi_e_f > 0 else tiny) + _log_nb(c, mu_e_f, r_e_f)
        lh = (np.log(pi_het_f) if pi_het_f > 0 else tiny) + _log_nb(c, mu_hom_f / 2.0, r_g_f)
        lo = (np.log(pi_hom_f) if pi_hom_f > 0 else tiny) + _log_nb(c, mu_hom_f, r_g_f)
    stack = np.nan_to_num(np.vstack([le, lh, lo]), nan=tiny, neginf=tiny)
    mx = stack.max(axis=0)
    denom = mx + np.log(np.exp(stack - mx).sum(axis=0))
    p_err = np.exp(np.clip(stack[0] - denom, -745, 0))
    p_err = np.clip(np.nan_to_num(p_err, nan=0.0), 0.0, 1.0)

    # Counts beyond the fitted range are far above the error component, so they
    # are treated as genuine rather than inheriting an undefined posterior.
    full = np.zeros(max_c + 1)
    full[1:max_c + 1] = p_err
    full[0] = 1.0

    # Identifiability guard. When the reads carry little or no error there is no
    # error component for the model to find, the three-component fit becomes
    # unidentifiable, and the posterior can label the bulk of the data as error.
    # A fit that calls the median k-mer an error is rejected, and the caller
    # then applies no error weighting at all.
    med_idx = int(np.clip(_coverage_hint(obs), 1, max_c))
    degenerate = bool(full[med_idx] > 0.5)

    return {
        "p_error": full,
        "pi_e": float(np.clip(res.x[0], 0, 1)),
        "mu_e": mu_e_f,
        "mu_hom": mu_hom_f,
        "objective": float(res.fun),
        "nit": int(res.nit),
        "degenerate": degenerate,
        "p_err_median": float(full[med_idx]),
    }


# ----------------------------------------------------- feature construction

def build_features(tf, df, total, n_reads, p_error=None, mode="proposed"):
    """Turn per-sequence counts into a feature matrix.

    mode="baseline": raw k-mer count vector (the standard representation).
    mode="tfidf"   : W = tf * log(N / df)            [eq. 1]
    mode="proposed": W scaled by (1 - P(error | c))  [eq. 1 + eq. 3]
    """
    if mode == "baseline":
        return tf.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        idf = np.log(np.maximum(n_reads, 1) / np.maximum(df, 1))
    idf = np.nan_to_num(idf, nan=0.0, posinf=0.0, neginf=0.0)
    idf = np.maximum(idf, 0.0).astype(np.float32)

    W = tf * idf[None, :]

    if mode == "proposed" and p_error is not None:
        cl = np.clip(total, 0, len(p_error) - 1)
        conf = (1.0 - p_error[cl]).astype(np.float32)
        W = W * conf[None, :]

    return W.astype(np.float32)
