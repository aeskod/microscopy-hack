#!/bin/bash
source scripts/contest100_env.sh
out=outputs/contest100
while ! grep -q '^DONE$' "$out/finish.log"; do
    if grep -q 'Traceback' "$out/finish.log"; then exit 1; fi
    sleep 10
done
date -u
"$cpu" scripts/contest100_plot.py
"$cpu" scripts/contest100_tables.py
for i in {1..60}; do
    test -s "$WEIGHTS/SHA256SUMS" && break
    sleep 10
done
"$cpu" scripts/contest100_verify.py
date -u
sha256sum scripts/contest100* tests/contest100_test.py src/cascade_matcher/*.py scripts/cnn_bench.py scripts/cnn_scale*.py external/cascade-hunters/src/cascade_hunters/*.py >"$out/source_final.sha256"
sha256sum --quiet -c "$out/source_final.sha256"
echo VERIFIED
