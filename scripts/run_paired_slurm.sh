#!/usr/bin/env bash
# Run one preparation, event, counterterm or analysis stage on Slurm.
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
stage=$1
campaign=$(realpath -m -- "$2")
shift 2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$campaign/.matplotlib"
generate() { bash "$source_dir/scripts/run.sh" "$@"; }

case "$stage" in
    prepare)
        width=$1
        tables=$2
        shift 2
        generate prepare "$source_dir/configs/confirmed_native_pp5360.json" \
            --q0-sq "$width" --tables "$tables/Q0sq$width" --output "$campaign/Q0sq$width" "$@"
        ;;
    events)
        generate events "$campaign/Q0sq$1" --task "$SLURM_ARRAY_TASK_ID"
        ;;
    counterterms)
        generate counterterms "$campaign/Q0sq$1" --replicate "$SLURM_ARRAY_TASK_ID"
        ;;
    analyze)
        for width in 1 3.2; do generate analyze "$campaign/Q0sq$width"; done
        generate compare "$campaign/Q0sq1" "$campaign/Q0sq3.2" --output "$campaign/comparison"
        ;;
    *)
        echo "Usage: $0 {prepare|events|counterterms|analyze} CAMPAIGN [WIDTH [TABLE_ROOT]]" >&2
        exit 2
        ;;
esac
