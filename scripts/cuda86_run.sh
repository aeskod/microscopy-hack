#!/usr/bin/env bash
# From a fresh Sage checkout with both pinned submodules and the two existing environments.
set -euo pipefail
source scripts/cuda86_env.sh
mkdir -p outputs
out=$(mktemp -d outputs/cuda86.XXXXXXXX)
echo "$out"
exec > >(tee "$out/run.log") 2>&1
set -x
cuda86_wait_cpu
hostname
nproc
nvidia-smi
lscpu
sha256sum scripts/cuda86* tests/cuda86_tests.py scripts/{cnn_bench,gpu_validate_grid,simulate_gpu,download_data}.py \
    src/ipt_gpu/*.{cu,py} external/tbg-ipt/src/*.py external/cascade-hunters/src/cascade_hunters/*.py > "$out/code.sha256"
find "$CASCADE_HUNTERS_DATA/theory/ipt" "$CASCADE_HUNTERS_DATA/pseudo/dev" -type f -print0 |
    sort -z | xargs -0 sha256sum > "$out/input.sha256"
cuda86_wait_cpu
"$GPU_PY" -u scripts/cuda86_physics.py "$out/maps"
cuda86_wait_cpu
"$CNN_PY" -u scripts/cuda86_data.py "$out"
cuda86_wait_cpu
"$CNN_PY" -u scripts/cuda86_train.py "$out"
"$CNN_PY" scripts/cuda86_score.py "$out"
"$CNN_PY" scripts/cuda86_verify.py "$out"
"$CNN_PY" scripts/cuda86_tables.py "$out" > "$out/cuda86_tables.md"
bash scripts/cuda86_check.sh
sha256sum --quiet -c "$out/code.sha256"
sha256sum --quiet -c "$out/input.sha256"
(cd "$out" && find maps images nets -type f -print0 | sort -z | xargs -0 sha256sum > arrays.sha256 &&
    sha256sum *.csv *.npy *.json > results.sha256)
date -u
