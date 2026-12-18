#!/bin/bash
source scripts/contest100_env.sh
out=outputs/contest100
export CUBLAS_WORKSPACE_CONFIG=:4096:8
function await_file() {
    while ! test -s "$1"; do
        if grep -q Traceback "$out/cpu.log" "$out/extend.log" "$out/previous.log"; then
            echo "Ошибка одного из этапов" >&2
            exit 1
        fi
        sleep 15
    done
}
date -u
await_file cache/previous.npy
if ! test -s "$out/audit100.json"; then
    CUDA_VISIBLE_DEVICES="" nice -n 19 "$cpu" -u scripts/contest100_check.py 100
fi
for n in 100 500; do
    await_file "$out/probe$(printf '%03d' $((n-1))).json"
    date -u
    CUDA_VISIBLE_DEVICES="" nice -n 15 "$cpu" -u scripts/contest100_score.py "$n" probe
    if test "$n" = 100; then
        await_file "$out/gen499.json"
        if ! test -s "$out/audit500.json"; then
            CUDA_VISIBLE_DEVICES="" nice -n 19 "$cpu" -u scripts/contest100_check.py 500
        fi
    fi
done
if ! test -s "$out/timing.json"; then
    CUDA_VISIBLE_DEVICES="" nice -n 10 "$cpu" -u scripts/contest100_bench.py
fi
date -u
for seed in 17 43 91; do
    for head in bce ce; do
        await_file "$WEIGHTS/C-$seed-$head/done.json"
        echo "Готова C-$seed-$head"
    done
done
date -u
"$cnn" -u scripts/contest100_predict.py
for n in 100 500; do
    "$cpu" -u scripts/contest100_score.py "$n"
done
date -u
echo DONE
