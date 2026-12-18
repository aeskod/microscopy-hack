# Source from the Sage checkout root.
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$PWD/external/tbg-ipt/src:$PWD/external/cascade-hunters/src"
export CASCADE_HUNTERS_DATA="$HOME/cnn.vDwXgO0t/data/cascade-hunters-1f0c22f"
export GPU_PY="$HOME/ipt100.PTapClfL/.venv/bin/python" CNN_PY="$HOME/cnn.vDwXgO0t/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$PWD/.cache" CUPY_CACHE_DIR="$PWD/.cache/cupy" CUDA_CACHE_PATH="$PWD/.cache/cuda"
export NUMBA_CACHE_DIR="$PWD/.cache/numba" MPLCONFIGDIR="$PWD/.cache/mpl"
cuda86_wait_cpu() {
    while compgen -G "$HOME/cpu-distort.*/RUNNING" >/dev/null; do
        sleep 10
    done
    date -u
}
