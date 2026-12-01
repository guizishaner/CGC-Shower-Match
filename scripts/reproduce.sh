#!/usr/bin/env bash
# Build the numerical inputs and generate both profiles in one output directory.
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 OUTPUT_DIRECTORY [TABLE_WORKERS]" >&2
    exit 2
fi
output=$(realpath -m -- "$1")
workers=${2:-1}
config="$source_dir/configs/confirmed_native_pp5360.json"
grid="$source_dir/configs/mgbw_grid_pp5360.json"
export GBW_KERNEL_CACHE="${GBW_KERNEL_CACHE:-$output/cache/mgbw}"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
generator() { bash "$source_dir/scripts/run.sh" "$@"; }

if [[ ! -s "$GBW_KERNEL_CACHE/k1_coarse.npz" || ! -s "$GBW_KERNEL_CACHE/k1_fine.npz" ||
      ! -s "$GBW_KERNEL_CACHE/k1_refined.npz" ]]; then
    generator build-kernels --shards "$workers" --workers "$workers"
fi
if [[ ! -s "$GBW_KERNEL_CACHE/angular_geometry.npz" ]]; then
    generator build-kernels --part gluon --shards "$workers" --workers "$workers"
fi
for width in 1 3.2; do
    tables="$output/tables/Q0sq$width"
    if [[ ! -s "$GBW_KERNEL_CACHE/k1_h/geometry.npz" ]] &&
       { [[ ! -s "$tables/manifest.json" ]] || grep -q '"kernel_recipe_sha256"' "$tables/manifest.json"; }; then
        generator build-kernels --part h --shards "$workers" --workers "$workers"
    fi
    if [[ ! -s "$tables/manifest.json" ]]; then
        generator build-tables "$config" --grid "$grid" --high-order-h --reference-mu0 0.2 \
            --q0-sq "$width" --output "$tables" --shards "$workers" --workers "$workers"
    fi
    generator run "$config" --tables "$tables" --q0-sq "$width" --output "$output/runs/Q0sq$width"
done
generator compare "$output/runs/Q0sq1" "$output/runs/Q0sq3.2" --output "$output/comparison"
