"""Sequence and coverage feature extraction for the ContigCovar binner.

Original implementation.  Reads a co-assembled FASTA and a MetaBAT2-style
depth table and returns per-contig oligonucleotide composition counts and
per-sample coverage statistics.
"""

import numpy as np

# ---------------------------------------------------------------- k-mer maps

def _build_tables():
    lut = np.full(256, 4, dtype=np.uint8)
    for i, b in enumerate(b"ACGT"):
        lut[b] = i
        lut[b + 32] = i
    comp = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    canon = np.zeros(256, dtype=np.int32)
    classes = {}
    nxt = 0
    for code in range(256):
        b0 = (code >> 6) & 3
        b1 = (code >> 4) & 3
        b2 = (code >> 2) & 3
        b3 = code & 3
        rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
        key = code if code < rc else rc
        idx = classes.get(key)
        if idx is None:
            idx = nxt
            classes[key] = nxt
            nxt += 1
        canon[code] = idx
    return lut, comp, canon, nxt


LUT, COMP, CANON, N_CANON = _build_tables()
# number of G/C bases in each canonical class representative (for GC estimate)
_GC_PER_CLASS = None


def _gc_per_class():
    global _GC_PER_CLASS
    if _GC_PER_CLASS is None:
        g = np.zeros(N_CANON, dtype=np.int32)
        for code in range(256):
            b0 = (code >> 6) & 3
            b1 = (code >> 4) & 3
            b2 = (code >> 2) & 3
            b3 = code & 3
            rc = ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
            key = code if code < rc else rc
            # key is the canonical representative code
            g[CANON[key]] = sum(1 for x in ((key >> 6) & 3, (key >> 4) & 3,
                                           (key >> 2) & 3, key & 3) if x in (1, 2))
        _GC_PER_CLASS = g
    return _GC_PER_CLASS


def count_kmers(seq):
    """Canonical tetranucleotide counts for one sequence.

    Returns (counts int32[136], n_valid_kmers, gc_fraction, seq_length).
    """
    arr = np.frombuffer(seq, dtype=np.uint8)
    if arr.size:
        arr = arr[arr != 13]
        arr = arr[arr != 10]
    seqlen = int(arr.size)
    codes = LUT[arr]
    n = codes.size
    if n < 4:
        return np.zeros(N_CANON, dtype=np.int32), 0, 0.0, seqlen
    c = codes.astype(np.int32)
    fwd = (c[:-3] << 6) | (c[1:-2] << 4) | (c[2:-1] << 2) | c[3:]
    cm = COMP[c].astype(np.int32)
    rev = (cm[3:] << 6) | (cm[2:-1] << 4) | (cm[1:-2] << 2) | cm[:-3]
    good = (c[:-3] < 4) & (c[1:-2] < 4) & (c[2:-1] < 4) & (c[3:] < 4)
    sel = np.minimum(fwd, rev)[good]
    cnt = np.bincount(CANON[sel], minlength=N_CANON).astype(np.int32)
    nvalid = int(good.sum())
    # gc counts GC bases occurring inside valid kmers (each base counted 4x)
    gcbases = float(np.dot(cnt.astype(np.float64), _gc_per_class().astype(np.float64)))
    nbase_valid = 4.0 * nvalid
    gcfrac = (gcbases / nbase_valid) if nbase_valid > 0 else 0.0
    return cnt, nvalid, gcfrac, seqlen


# ---------------------------------------------------------------- FASTA scan

def read_fasta_features(path, chunk_size=1 << 24, log=None):
    """Stream a FASTA file and return per-contig composition features.

    Returns dict with names (list[str]), length (int64[N]), kmers (int32[N,136]),
    nvalid (int64[N]) and gc (float64[N]).
    """
    names = []
    lengths = []
    krows = []
    nvals = []
    gcs = []
    cur_name = None
    cur_parts = []
    cur_len = 0

    def flush(name, parts, length):
        seq = b"".join(parts)
        cnt, nval, gc, slen = count_kmers(seq)
        names.append(name)
        lengths.append(slen)
        krows.append(cnt)
        nvals.append(nval)
        gcs.append(gc)
    with open(path, "rb") as fh:
        carry = b""
        at_line_start = True
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            data = carry + block if carry else block
            cut = data.rfind(b"\n")
            if cut < 0:
                carry = data
                continue
            complete = data[:cut + 1]
            carry = data[cut + 1:]
            arr = np.frombuffer(complete, dtype=np.uint8)
            hits = np.flatnonzero(arr == 62)  # '>'
            if hits.size:
                ok = np.zeros(hits.size, dtype=bool)
                if hits.size > 1:
                    ok[1:] = arr[hits[1:] - 1] == 10
                if hits[0] == 0:
                    ok[0] = at_line_start
                else:
                    ok[0] = arr[hits[0] - 1] == 10
                hits = hits[ok]
            pos = 0
            for h in hits:
                nl = complete.find(b"\n", h)
                if nl < 0:
                    break
                if cur_name is not None:
                    cur_parts.append(complete[pos:h])
                    flush(cur_name, cur_parts, cur_len)
                    cur_parts = []
                head = complete[h + 1:nl].split()
                cur_name = head[0].decode() if head else ""
                cur_len = 0
                pos = nl + 1
            cur_parts.append(complete[pos:])
            cur_len += len(complete) - pos
            at_line_start = (len(carry) == 0)
        # tail
        if cur_name is not None:
            cur_parts.append(carry)
            cur_len += len(carry)
            flush(cur_name, cur_parts, cur_len)
            cur_parts = []
        elif carry.strip():
            pass
    if not names:
        return {
            "names": [], "length": np.zeros(0, np.int64),
            "kmers": np.zeros((0, N_CANON), np.int32),
            "nvalid": np.zeros(0, np.int64), "gc": np.zeros(0),
        }
    return {
        "names": names,
        "length": np.asarray(lengths, dtype=np.int64),
        "kmers": np.asarray(krows, dtype=np.int32),
        "nvalid": np.asarray(nvals, dtype=np.int64),
        "gc": np.asarray(gcs, dtype=np.float64),
    }


# ---------------------------------------------------------------- depth table

def read_depth(path):
    """Parse a MetaBAT2-style depth table.

    Returns dict with names, length, total, mean (N,S), var (N,S), samples.
    """
    with open(path, "r") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        low = [h.strip().lower() for h in header]
        ncol = len(low)
        name_col = 0
        len_col = 1
        total_col = 2
        for i, h in enumerate(low):
            if h == "contigname" or h == "contig":
                name_col = i
            elif h in ("contiglen", "length"):
                len_col = i
            elif h in ("totalavgdepth", "totavgdepth"):
                total_col = i
        rest = [i for i in range(ncol) if i not in (name_col, len_col, total_col)]
        var_cols = [i for i in rest if "var" in low[i]]
        mean_cols = [i for i in rest if i not in var_cols]
        if not var_cols and len(rest) >= 2 and len(rest) % 2 == 0:
            half = len(rest) // 2
            mean_cols = rest[:half]
            var_cols = rest[half:]
        # pair var columns with mean columns by name
        by_name = {}
        for i in mean_cols:
            by_name[low[i]] = i
        vmap = []
        for i in var_cols:
            base = low[i].replace("-var", "").replace("_var", "").replace("var", "").strip("_- ")
            j = by_name.get(base)
            if j is None:
                j = None
            vmap.append(j)
        if all(j is None for j in vmap) and len(vmap) == len(mean_cols):
            # positional fallback: pair in file order
            vmap = list(mean_cols)
        var_cols = vmap
        rows_name = []
        rows_len = []
        rows_total = []
        rows_mean = []
        rows_var = []
        for line in fh:
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < ncol:
                f = f + ["0"] * (ncol - len(f))
            rows_name.append(f[name_col])
            try:
                rows_len.append(float(f[len_col]))
            except ValueError:
                rows_len.append(0.0)
            try:
                rows_total.append(float(f[total_col]))
            except ValueError:
                rows_total.append(0.0)
            rows_mean.append([float(f[i]) if f[i] not in ("", "NA", "nan") else 0.0
                              for i in mean_cols])
            rows_var.append([float(f[i]) if f[i] not in ("", "NA", "nan") else 0.0
                             for i in var_cols])
    mean = np.asarray(rows_mean, dtype=np.float64)
    var = np.asarray(rows_var, dtype=np.float64)
    if mean.size == 0:
        mean = np.zeros((0, 0))
        var = np.zeros((0, 0))
    elif mean.ndim == 1:
        mean = mean.reshape(len(rows_name), -1)
        var = var.reshape(len(rows_name), -1)
    samples = [header[i] for i in mean_cols]
    return {
        "names": rows_name,
        "length": np.asarray(rows_len, dtype=np.float64),
        "total": np.asarray(rows_total, dtype=np.float64),
        "mean": mean,
        "var": var,
        "samples": samples,
    }
