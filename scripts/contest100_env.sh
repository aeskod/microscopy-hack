set -eu
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$PWD/external/cascade-hunters/src:$PWD/external/tbg-ipt/src"
export CASCADE_HUNTERS_DATA="$HOME/cnn.vDwXgO0t/data/cascade-hunters-1f0c22f"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl" NUMBA_CACHE_DIR="$PWD/.numba" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD"
export SCALE="$HOME/cpu-distort.c77oJ0lB/scale516_v1" WEIGHTS="$HOME/cnn_scale.cO3BSOQW/outputs"
cpu="$HOME/ipt100.PTapClfL/.venv/bin/python"
cnn="$HOME/cnn.vDwXgO0t/.venv/bin/python"
mkdir -p outputs/contest100 cache tests docs
