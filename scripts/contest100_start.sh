#!/bin/bash
source scripts/contest100_env.sh
export CUDA_VISIBLE_DEVICES=""
index="$HOME/cpu-distort.c77oJ0lB/cpu_distort_inputs.sha256"
echo "d51d385c490abbc33e00fa5f3c22e402cef6d42337a3ba9062077110aef4a9c1  $index" | sha256sum -c -
(cd "$CASCADE_HUNTERS_DATA" && sha256sum --quiet -c "$index")
date -u
nice -n 10 "$cpu" -u scripts/contest100_cpu.py
date -u
