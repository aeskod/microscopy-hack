#!/bin/bash
source scripts/contest100_env.sh
export CUDA_VISIBLE_DEVICES=""
nice -n 10 "$cpu" -u scripts/contest100_cpu.py freeze
while ! grep -q '^probe total ' outputs/contest100/cpu.log; do
    if grep -q 'Traceback' outputs/contest100/cpu.log; then exit 1; fi
    sleep 5
done
date -u
nice -n 10 "$cpu" -u scripts/contest100_cpu.py extend
date -u
