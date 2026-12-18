#!/usr/bin/env bash
# Run from the project or bundle root on an allocated Sage GPU worker.
set -euo pipefail
export CASCADE_HUNTERS_DATA="$PWD/data/cascade-hunters-1f0c22f"
export PYTHONPATH="$PWD/external/cascade-hunters/src"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p outputs
run=$(mktemp -d outputs/cnn.XXXXXXXX)
echo "$run"
exec > >(tee "$run/log") 2>&1
echo "bash scripts/cnn_sage.sh"
sha256sum scripts/cnn* external/cascade-hunters/src/cascade_hunters/*.py > "$run/code.sha256"
find "$CASCADE_HUNTERS_DATA/theory/ipt" "$CASCADE_HUNTERS_DATA/pseudo/dev" -type f -print0 |
  sort -z | xargs -0 sha256sum > "$run/input.sha256"
if [[ -f versions.txt ]]; then
    cp versions.txt "$run/"
else
    git rev-parse HEAD > "$run/versions.txt"
    git -C external/cascade-hunters rev-parse HEAD >> "$run/versions.txt"
fi
if [[ -n "${SAGE_PYTHON:-}" ]]; then
    runner=("$SAGE_PYTHON")
else
    runner=(uv run --no-project --python 3.12.16 --with torch==2.8.0 --with numpy==2.5.5
            --with scipy==1.18.1 --with matplotlib==3.11.2)
fi
"${runner[@]}" -m unittest discover -s tests -p test_cnn_bench.py -v
"${runner[@]}" -u scripts/cnn_bench.py "$run/results"
"${runner[@]}" scripts/cnn_report.py "$run/results"
"${runner[@]}" scripts/cnn_summary.py "$run/results"
"${runner[@]}" scripts/cnn_verify.py "$run/results"
