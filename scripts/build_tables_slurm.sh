#!/usr/bin/env bash
# Build one table bundle across the CPU ranks of an existing Slurm allocation.
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:?Submit from the release root}"
driver=$(realpath scripts/run.sh)
ranks=${SLURM_NTASKS:?Specify the number of Slurm tasks for this table build}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

bash "$driver" build-tables "$@" --shards "$ranks" --stage prepare
srun --ntasks="$ranks" --kill-on-bad-exit=1 bash -c '
    exec bash "$@" --stage worker --rank "$SLURM_PROCID"
' table-worker "$driver" build-tables "$@" --shards "$ranks"
bash "$driver" build-tables "$@" --shards "$ranks" --stage merge
