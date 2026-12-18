#!/bin/bash
source scripts/contest100_env.sh
export CUDA_VISIBLE_DEVICES=""
out=outputs/contest100
while ! grep -q '^DONE$' "$out/sage.log"; do
    if grep -q 'Traceback' "$out/sage.log"; then exit 1; fi
    sleep 10
done
date -u
if test -s "$out/timing.json"; then
    cp "$out/timing.json" "$out/timing_concurrent.json"
fi
nice -n 10 "$cpu" -u scripts/contest100_score.py 500 probe
nice -n 10 "$cpu" -u scripts/contest100_bench.py
date -u
bash scripts/contest100_tests.sh >"$out/tests_final.log" 2>&1
tail -4 "$out/tests_final.log"
date -u
