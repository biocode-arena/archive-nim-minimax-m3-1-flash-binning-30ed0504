#!/usr/bin/env bash
# ContigCovar entry point.
#   run.sh <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> [threads]
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THREADS="${5:-8}"

export OMP_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export VECLIB_MAXIMUM_THREADS="${THREADS}"

exec python3 "${DIR}/bin.py" "$@"
