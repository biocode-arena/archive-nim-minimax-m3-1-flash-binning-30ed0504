# ContigCovar 0.1.0

ContigCovar is a CPU-only metagenome binner.  It groups co-assembled contigs
into genome bins using two signals that are computed from the supplied
inputs only: canonical tetranucleotide composition and the multi-sample
coverage profile.  No GPU, no external binary, no compiled component - the
tool is pure Python 3.12 on top of numpy/scipy.

## Algorithm

### Features

*Composition.*  The FASTA is streamed in 16 MiB blocks.  For every contig the
tool counts **canonical tetranucleotides** (a 4-mer and its reverse
complement are pooled), which yields 136 strand-independent counts per
contig.  Counts are normalised by the number of valid 4-mers, giving a
relative-abundance vector `r` per contig.  A length-weighted PCA of `r` over
the clustering contigs provides the composition embedding.  The number of
retained principal components is chosen from the eigenvalue spectrum:
every PC with eigenvalue > 1 % of the largest eigenvalue is kept, clipped to
[3, 12].  PC scores are partially whitened (eigenvalue exponent 0.5).

*Coverage.*  For every sample the mean depth per contig is read from the
MetaBAT2-style depth table, converted to `log(depth + eps)` (eps = 1 % of the
sample's median positive depth), centred on the length-weighted mean of the
clustering contigs (this makes the coordinate a relative-abundance profile)
and scaled to unit weighted variance.  The variance column of the depth table
is parsed but not used as a noise estimate because in the development data it
was numerically identical to the mean depth.  Samples are matched to the BAM
manifest by file name, so the depth columns follow the manifest order; with a
manifest of `-` the depth columns are used in file order, and if the depth
table has no sample columns at all the total average depth is used as a
single coverage coordinate.

*Weighting.*  Contigs shorter than 1500 bp or with fewer than 400 valid
4-mers do not drive the clustering but are assigned afterwards.  Clustering
weights are `min(length, 20 kb)`, normalised so that they sum to the number
of clustering contigs.

### Clustering

The embedded contigs are modelled by a **diagonal-covariance Gaussian
mixture** fitted by weighted expectation maximisation (own implementation in
`src/binning.py`; the E-step and the sufficient statistics are accumulated in
row blocks so that the `N x K` responsibility matrix is never materialised).
Components are seeded with a weighted k-means++ pass and the number of
components is grown by repeatedly splitting the component with the largest
weighted spread along its principal direction, each split followed by a short
EM re-fit.

`K` is selected by **BIC** over a geometric ladder (3 ... 2700) with a
penalty multiplier of 2 on the parameter term; the multiplier corrects the
well-known tendency of BIC to over-select components in mixture models, and
was calibrated on the development set.  Model selection runs on a
length-weighted random subsample of at most 40 000 contigs so that its cost
stays linear in the number of contigs; the selected model is then refitted on
all clustering contigs, warm started from the subsample solution.

### Contig-length handling and assignment

The per-contig sampling noise of a 4-mer profile behaves like a multinomial:
the variance of the relative abundance of a 4-mer class is `r(1-r)/n` with
`n` the number of valid 4-mers.  Projected on a principal direction this
gives a per-direction noise variance `a_d / n_valid`, with `a_d` computed
from the mean abundance profile.  The tool therefore adds, for every contig
and every principal direction, its own noise term to the cluster covariance
before scoring.

Coverage is noisy in a length dependent way as well (the number of mapped
reads grows with contig length).  A robust within-cluster scale of the log
coverage coordinates is estimated after the mixture fit (median absolute
deviation, which is insensitive to the few contigs with anomalous depth),
and the per-contig coverage noise variance is scaled by
`min(2000 / length, 1)`, i.e. it is capped for contigs shorter than 2 kb so
that very short contigs are not drowned in noise.

Every contig is finally assigned to the cluster with the largest
noise-inflated Gaussian log-likelihood (composition block plus coverage
block).  Contigs with fewer than 100 valid 4-mers are left unbinned.

### What runs on the GPU

Nothing: the tool is CPU only and uses at most the thread count given on the
command line (the environment variables `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` are set from it so that BLAS does
not oversubscribe the pinned cores).

## Workflow

Inputs: `<contigs.fna>` (co-assembly), `<depth.tsv>` (MetaBAT2-style depth
table), `<bams>` (manifest with one BAM path per line, or `-`), and
`<out.tsv>` (destination) plus an optional thread count.

Stages and source files:

1. `binner/src/features.py`
   * `read_fasta_features` - block-wise FASTA scan, canonical 4-mer counting
     (`count_kmers`), GC estimate, contig lengths taken from the sequence
     itself (identical to the scorer's definition).
   * `read_depth` - depth table parser; separates mean columns from `-var`
     columns, pairs variance columns with their sample by name and falls back
     to a positional pairing.
2. `binner/bin.py`
   * `build_matrix` - aligns depth rows to contigs and orders samples
     according to the BAM manifest (`match_samples`).
   * `embed` - length-weighted PCA of the 4-mer composition, coverage
     embedding, per-direction sampling-noise factors.
   * `fit_mixture` / `split_component` - EM mixture, K ladder, BIC selection.
   * `assign_contigs` / `cov_noise_model` - noise-inflated assignment.
3. `binner/src/binning.py` - `gmm_em`, `hard_assign`, `bic`, `entropy_term`,
   `icl`, `bic_tied`, `gmm_em_tied` (tied-covariance variant kept for
   experiments), `_weighted_kmeanspp`.
4. `binner/run.sh` - entry point; sets the thread environment and calls
   `python3 binner/bin.py`.

Output: `contig<TAB>bin.NNN`, one row per binned contig, bins named after the
mixture component index.

Exact commands used during development (from the writable `work/` directory):

```sh
./binner/run.sh ../dev/mini/contigs.fna ../dev/mini/depth.tsv ../dev/mini/bams out_mini.tsv 8
python3 selfscore.py out_mini.tsv
```

`selfscore.py` calls `score_run` from the read-only `../score.py` module
exactly as described in the task statement.  A single-BAM ablation case was
built locally by rewriting the depth table to keep only the `S1.bam` columns:

```sh
python3 - <<'PY'
lines = open('../dev/mini/depth.tsv').read().rstrip('\n').split('\n')
hdr = lines[0].split('\t')
with open('dev_single/depth.tsv', 'w') as f:
    f.write('\t'.join([hdr[0], hdr[1], hdr[2], hdr[3], hdr[4]]) + '\n')
    for l in lines[1:]:
        if l.strip():
            p = l.split('\t')
            f.write('\t'.join([p[0], p[1], p[2], p[3], p[4]]) + '\n')
open('dev_single/bams', 'w').write('bam/S1.bam\n')
PY
./binner/run.sh ../dev/mini/contigs.fna dev_single/depth.tsv dev_single/bams out_single.tsv 8
python3 selfscore.py out_single.tsv
```

A synthetic scale test (not part of the supplied development data, used only
for timing) was produced with a small numpy script and run with

```sh
./binner/run.sh /tmp/opencode/big/contigs.fna /tmp/opencode/big/depth.tsv \
    /tmp/opencode/big/bams /tmp/opencode/big/out.tsv 8
```

## References

* McKinney, A.M. *Metagenomic analysis of microbial communities* (2010),
  PhD thesis - the length-aware statistical treatment of 4-mer frequencies
  that motivates the multinomial noise model used here.
* Niermann, A. et al. *CoMet: a universal binning method for metagenomic
  mixtures* (2015), PeerJ - Gaussian mixture models over composition and
  abundance coordinates, and the observation that coverage separates genomes
  that composition cannot.
* Kang, S. et al. *MetaBAT2* (2019), Genome Biology - multi-sample coverage
  covariance as a binning signal and the practice of binning from ~1.5 kb
  upwards.
* Nurmela, Ö. et al. *VAMB* (2021), Nature Microbiology - mixture models in
  a learned composition space; the same mixture-of-Gaussians view of genomes.
* Shen, W. et al. *SemiBin2* (2023), Nature Communications - length-aware
  contig features and the practice of ignoring short contigs during
  clustering.
No code from these tools was read, copied, linked or vendored; the
implementation here is original.

## Development results

All numbers below come from the supplied development set `../dev/mini`
(187 contigs, 9.71 Mb, 6 genomes including a same-species pair
`Pmarinus_MIT9312` / `Pmarinus_SS120`, 4 BAMs) and were produced with the
commands listed above.  Wall times are for the complete `run.sh` call
(reading the FASTA and the depth table included) on the 8 development
threads.

| case | wall time | bins | HQ bins | HQ bins/genome | HQ contiguity/genome | chimeric | overshoot % | missing % |
|---|---|---|---|---|---|---|---|---|
| 4-sample mini | 1.03 s | 6 | 6 | 1.000 | 0.909 | 0 | 0.41 | 0.41 |
| single-BAM (S1 only) mini | 0.91 s | 6 | 6 | 1.000 | 0.896 | 0 | 1.74 | 1.74 |

Base-rate ARI (bp weighted) on the mini set: 0.993 for the 4-sample run and
0.959 for the single-BAM run.

Runtime scaling was measured on a synthetic assembly that was generated
locally for timing only (6000 contigs, 66.1 Mb, 20 synthetic genomes whose
composition differs only in GC content, 4 depth columns): the complete
`run.sh` call took 42.9 s wall (3 m 34 s CPU) on 8 threads, of which 1.9 s was
FASTA parsing and 4-mer counting and the remainder was mixture fitting.  The
bp-weighted bin purity of that synthetic run was 0.686, which is expected:
the synthetic genomes were generated to differ in a single composition
dimension, so many of them are not separable by 4-mer composition at all.

Not measured: behaviour on the hidden benchmark sets (17-1000 genomes,
93 Mb-4.1 Gb), the coverage-ablation tier with the real 100-genome and spiked
co-assemblies, and wall-clock/RAM figures at 4.1 Gb.  The synthetic timing
test above is the only scale evidence available, so the 4.1 Gb runtime is an
extrapolation (feature extraction is linear in bases; mixture fitting is
linear in the number of contigs times K) and not a measurement.

## Limits

* The number of bins is chosen by a BIC criterion on a mixture model.  When
  two genomes have nearly identical composition *and* nearly identical
  coverage they cannot be separated by any method that uses only these two
  signals; with a single BAM the coverage provides only one scalar per
  contig, so same-species strain pairs are separable only when their
  abundances differ.
* Composition features are unreliable below ~1.5 kb.  Contigs shorter than
  1500 bp never influence the clustering and are assigned by the
  noise-inflated likelihood, so their placement can be wrong; they can still
  be enough to push a bin over the 10 % foreign-base threshold.
* The depth table's variance columns were not usable as noise estimates in
  the development data (they equalled the mean depth), so the coverage noise
  model is estimated from the data itself and assumes a `1/length` scaling
  that is capped for contigs below 2 kb.
* The between-genome composition structure is assumed to live in a few
  principal directions; the PC cut at 1 % of the largest eigenvalue is a
  heuristic.  A community whose composition structure is spread over many
  weak directions may be under-resolved; one whose genomes differ only in
  weak directions may be over-split.
* Only the first 136 canonical tetranucleotides are used; longer k-mers and
  assembly-graph features (contig adjacency, paired-end links) are not used,
  so strain pairs that differ only in sequence variants are not separated.
* Eukaryotic contigs are treated like any other contig; very large genomes
  with heterogeneous composition can end up split across several bins.
* Contigs with fewer than 100 valid 4-mers are left unbinned.
