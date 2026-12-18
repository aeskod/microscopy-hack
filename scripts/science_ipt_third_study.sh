#!/usr/bin/env bash
# Воспроизведение пяти трудных случаев без перезаписи существующих серий.
set -euo pipefail

: "${CASCADE_HUNTERS_DATA:?Укажите абсолютный путь к снимку ef23a5e}"
export PYTHONPATH="$PWD/src:$PWD/external/tbg-ipt/src:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
test -d outputs/nested
test -d outputs/instruments
test -d outputs/resolution_full02
for name in third_axis0 third_axis1 third_ct third_deep third_results charge_transfer metric_witness metric_certificate.json; do
    if [[ -e outputs/$name ]]; then
        echo "Выход уже существует: outputs/$name" >&2
        exit 1
    fi
done
for i in 0 1; do python scripts/science_ipt_third_axis.py outputs/third_axis$i --level $i; done

mkdir outputs/third_ct
function run_third_branch {
 local part=$1 number=$2 tag item base
 for item in A B C D R; do
  tag=${item}_$part
  base=outputs/third_ct/$tag
  args=(2.9)
  if [[ $part == low ]];then args+=(2.8 3 2.7 3.1);fi
  nice -n 10 python -u scripts/science_ipt_ctscan.py outputs/third_axis0/$tag "$base" --workers 2 --targets "${args[@]}" --enforce --seed "$number" > "$base.log" 2>&1 || { tail -18 "$base.log";return 1; }
  echo "$tag"; tail -2 "$base.log"
  number=$((number+20000))
 done
}
run_third_branch high 55500001
run_third_branch low 55700001

unset number
mkdir outputs/third_deep
for tag in A_low A_high B_low B_high C_low C_high D_low D_high R_low R_high; do
 number=$((${number:-56500001}+20000))
 base=outputs/third_deep/$tag
 nice -n 11 python -u scripts/science_ipt_ctscan.py outputs/third_axis1/$tag "$base" --workers 2 --targets 2.9 --enforce --intervals 16384 --steps 88 --average 40 --frequencies 48 --stride 2 --spacing .75 --verify 8 --seed "$number" > "$base.log" 2>&1 || { tail -18 "$base.log";exit 1; }
 echo "$tag"; tail -2 "$base.log"
done

nice -n 10 python -u scripts/science_ipt_third_observe.py outputs/third_results
python scripts/science_ipt_charge_transfer.py outputs/charge_transfer
python scripts/science_ipt_metric_witness.py outputs/metric_witness
python -S scripts/science_ipt_metric_check.py outputs/metric_certificate.json
