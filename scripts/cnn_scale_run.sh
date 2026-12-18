#!/usr/bin/env bash
# Запускать из собственного каталога на Sage. Повтор с тем же OUT продолжает обучение.
set -euo pipefail
manifest=${1:?Укажите каталог с манифестами}
out=${2:?Укажите путь для результатов}
py="${CNN_PYTHON:-$HOME/cnn.vDwXgO0t/.venv/bin/python}"
probe_py="${PROBE_PYTHON:-$HOME/ipt100.PTapClfL/.venv/bin/python}"
export CASCADE_HUNTERS_DATA="${CASCADE_HUNTERS_DATA:-$HOME/cnn.vDwXgO0t/data/cascade-hunters-1f0c22f}"
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/external/cascade-hunters/src:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
export MPLCONFIGDIR="$PWD/mpl" NUMBA_CACHE_DIR="$PWD/numba"
exec 9>"$out/train.lock"
flock -n 9
exec >>"$out/commands.log" 2>&1
set -x
date -u
"$py" -m unittest discover -s tests -p '*cnn*.py' -v
"$probe_py" -m unittest discover -s tests -p 'test_match_search.py' -v
"$probe_py" -m unittest discover -s tests -p 'test_match_channels.py' -v
if [[ ! -s "$out/probe.json" ]]; then
    "$probe_py" scripts/cnn_scale_probe.py "$out/probe.json"
fi
"$py" -u scripts/cnn_scale_train.py "$manifest" "$out"
"$py" scripts/cnn_scale_audit.py "$manifest" "$out"
"$py" scripts/cnn_scale_metrics.py "$out"
"$py" scripts/cnn_scale_plot.py "$out"
sha256sum scripts/cnn_scale_* scripts/cnn_bench.py tests/cnn_scale_test.py \
    src/cascade_matcher/*.py external/cascade-hunters/src/cascade_hunters/*.py \
    "$out"/*.{json,csv,png,npz} "$out"/?-*-*/*.{pt,npy,npz,json} >"$out/SHA256SUMS"
sha256sum --quiet -c "$out/SHA256SUMS"
date -u
echo DONE
