#!/usr/bin/env bash
# Run from the root of a fresh, private Sage checkout.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$PWD/external/cascade-hunters/src:$PWD/external/tbg-ipt/src"
export CASCADE_HUNTERS_DATA="$HOME/cnn.vDwXgO0t/data/cascade-hunters-1f0c22f"
export MPLCONFIGDIR="$PWD/.mpl" NUMBA_CACHE_DIR="$PWD/.numba" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD"
py="$HOME/cnn.vDwXgO0t/.venv/bin/python"

run=${1:?Pass a new output path under outputs/}
set -x
"$py" -m scripts.cpu_distort_bench "$run"
"$py" -m scripts.cpu_distort_verify "$run"
(cd "$run" && sha256sum --quiet -c blocks.sha256)
"$py" -m unittest discover -s tests -p 'cpu_distort_test.py' -v

