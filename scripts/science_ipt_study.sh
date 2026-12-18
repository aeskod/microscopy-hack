#!/usr/bin/env bash
# Из корня проекта в Linux/WSL, после uv sync --locked [--extra gpu].
# bash scripts/science_ipt_study.sh ИМЯ [этап ...]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
name=${1:-}
if [[ ! $name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo 'Нужно свободное имя каталога внутри outputs, например audit-01' >&2
    exit 2
fi
shift
work="$root/outputs/$name"
if [[ ! -x "$root/.venv/bin/python" ]]; then
    echo 'Сначала выполните uv sync --locked, для CUDA добавьте --extra gpu.' >&2
    exit 2
fi
export CASCADE_HUNTERS_DATA=${CASCADE_HUNTERS_DATA:-"$root/data/cascade-hunters"}
if [[ $CASCADE_HUNTERS_DATA != /* || ! -d $CASCADE_HUNTERS_DATA ]]; then
    echo 'Нужен абсолютный путь CASCADE_HUNTERS_DATA к снимку данных.' >&2
    exit 2
fi
export PYTHONPATH="$root/src:$root/external/tbg-ipt/src:$root"
export PATH="$root/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 IPT_NPROC=8 MPLBACKEND=Agg
if [[ -z ${STUDY_REVISION:-} ]]; then
    STUDY_REVISION=$(git -C "$root" rev-parse HEAD)
    export STUDY_REVISION
fi
mkdir -p "$root/outputs"
if [[ ! -e $work ]]; then
    mkdir "$work"
    printf '%s\n' "$root" > "$work/.ipt-study"
elif [[ -L $work || ! -f "$work/.ipt-study" || $(cat "$work/.ipt-study") != "$root" ]]; then
    echo "Уже занято другим расчётом. Выберите новое имя." >&2
    exit 2
fi
cd "$work"
mkdir -p outputs/{runs,replay,axis2,scans,ct,anchor,maxwell} logs
t6=$(python -c 'print(1/(.08617333262*6))')
hot=$(python -c 'print(1/(.08617333262*40.8))')
read -r -a gates <<< "$(python -c 'print(*[round((v-.7)/9.48,4) for v in range(2,32)])')"
read -r -a dense <<< "$(python -c 'print(*[i/100 for i in range(260,311)])')"

study_python() {
    local tool=$1
    shift
    python "$root/scripts/science_ipt_$tool.py" "$@"
}

study_inputs() {
    local file
    mkdir -p outputs/qmc outputs/primary/zhang
    for file in Fig5.zip Fig7.zip w2dynamics_input_files.zip README.txt; do
        curl --retry 2 --max-time 90 --max-filesize 2000000 -fsSL --proto '=https' \
            "https://zenodo.org/records/13378388/files/$file?download=1" -o "outputs/qmc/$file"
    done
    printf '%s  %s\n' d569fc451a49a0c89dec3f1f6eb82afb0058979db0e6d354768049a246a0f82c \
        outputs/qmc/README.txt | sha256sum -c -
    PYTHONPATH="$root/scripts:$PYTHONPATH" python -c 'from pathlib import Path
from science_ipt_axis import QMC_HASHES, verified
for name in QMC_HASHES:
    verified(Path("outputs/qmc"), name)'
    curl --retry 2 --max-time 90 --max-filesize 35000000 -fsSL --proto '=https' \
        'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13575161/supplementaryFiles' \
        -o outputs/primary/zhang/supplementaryFiles_
    study_python zhang outputs/zhang_source
}

study_axis() {
    local tag=$1
    shift
    study_python axis "outputs/axis2/$tag" "$@"
}

study_run() {
    local tag=$1 replay=$2
    shift 2
    study_python runs "outputs/runs/$tag" "$@"
    study_python replay "outputs/runs/$tag" "outputs/replay/$replay"
}

study_scan() {
    local axis=$1 series=$2 seed=$3
    shift 3
    study_python ctscan "outputs/axis2/$axis" "outputs/scans/$series" --seed "$seed" "$@"
}

study_proof() {
    local folder=$1
    study_python degree "$folder/degree" --root "$folder" --size 1536 --low 32 --passes 3 \
        --box .00000108 .000024 .000003 .0006 .000132 --depth 12 --nu-radius .00000003 --u-radius .0000001
    study_python degreecheck "$folder/degree-check" --root "$folder" --name degree
    if [[ $folder == *_G0 ]]; then
        study_python secant "$folder" "$folder/secants"
        study_python secantcheck "$folder" "$folder/secant-check"
    fi
}

study_stage() {
    local size k count tag model
    local -a args
    case "$1" in
    closed)
        for tag in L6_G0 L12_G0 L0_G0 L6_G1 L12_G1; do
            study_python tables "outputs/cert_$tag" "$root/examples/ipt_controls/$tag.json" --workers 3
            study_proof "outputs/cert_$tag"
        done
        study_python jets outputs/jets --size 1536 --workers 3
        study_python thermal_jets outputs/thermal_bound --thermal 16384
        study_proof outputs
        ;;
    theorem)
        study_python theorem outputs/theorem2
        study_python satellite outputs/satellite
        study_python exchange outputs/exchange2
        study_python crossover outputs/crossover
        ;;
    tails)
        study_python tail_probe outputs/tail_probe
        study_python smooth_tail outputs/smooth_tail
        study_python pole_response outputs/pole_response
        ;;
    ensemble)
        study_python bath_ensemble outputs/ensemble --steps 256
        ;;
    eta_axis)
        study_python eta_axis outputs/eta_axis
        ;;
    eta_proof)
        for tag in L6_lo L6_root L6_hi L12_lo L12_root L12_hi L0_lo L0_root L0_hi; do
            study_python eta_tables "outputs/tables_$tag" "$root/examples/ipt_eta/$tag.json" \
                --size 2048 --thermal 32768 --low 80 --workers 2
            case "$tag" in
                L6_root) args=(--box .0000004 .00001 .00014 .000034 .00005) ;;
                *_root) args=(--box .0000004 .000014 .00014 .000034 .00005 --depth 12) ;;
                *) args=(--box .0000002 .000004 .000001 .000012 .00002) ;;
            esac
            study_python eta_degree "outputs/eta_$tag" "outputs/tables_$tag" "${args[@]}"
            study_python eta_degree "outputs/check_eta_$tag" "outputs/tables_$tag" --verify "outputs/eta_$tag"
        done
        ;;
    inputs)
        study_inputs
        ;;
    limits)
        study_python limits outputs/limits
        study_python weights outputs/weights
        study_python certificate outputs/certificate2
        study_python transfer outputs/selection
        ;;
    axes)
        study_axis control
        study_axis back --reverse
        study_axis local --convention local
        study_axis second --model th1.04_w0.9_xi10_eps4
        for size in 128 256 1024 2048; do
            study_axis "n$size" --size "$size" --targets 0 .9 1.8 2 3.3 --start pole
        done
        for k in 4 9 12 18 24 36; do
            study_axis "k$k" --length "$k" --targets 0 .9 1.8 2 3.3 --start pole
        done
        study_axis rai --model rai --beta 1
        study_axis qmc --model rai --beta 1 --length 0 --gamma 0
        study_axis qmc1 --model rai --beta 1 --length 0 --gamma 1
        study_axis qmc_local --model rai --beta 1 --length 0 --gamma 0 --convention local
        study_axis zero --start zero --mix .1 --targets 0 .9 1.8 2 3.3
        study_axis thermal_025 --model rai --beta .25 --gamma 0 --length 0 --size 256
        study_axis thermal_01 --model rai --beta .1 --gamma 0 --length 0 --size 256
        study_axis zero_c --gamma 0
        study_axis fine --length 18 --size 1024
        study_axis fineback --length 18 --size 1024 --reverse
        study_axis fine36 --length 36 --size 1024 --targets 2.6 2.7 2.8 2.9 3 3.1
        study_axis back36 --length 36 --size 1024 --targets 2.6 2.7 2.8 2.9 3 3.1 --reverse
        study_axis qmcback --model rai --beta 1 --length 0 --gamma 0 --reverse
        study_axis qmcwarm --model rai --beta 1 --length 0 --gamma 0 --size 1024 \
            --targets 0 .9 1.8 2 2.8 2.9 3.3 --start pole
        study_axis negative --targets 0 -.9 -1.8 -2 -2.8 -2.9 -3.3 --start pole
        study_axis positive --targets 0 .9 1.8 2 2.8 2.9 3.3 --start pole
        study_axis m6K --beta "$t6" --size 1024
        study_axis dense --targets "${dense[@]}"
        study_axis dense_back --targets "${dense[@]}" --reverse
        study_axis qmc1retry --model rai --beta 1 --length 0 --gamma 1 --targets 2.1 2 \
            --mix .1 --maxit 1200
        study_axis gates --beta "$t6" --size 1024 --targets "${gates[@]}"
        study_axis gates_back --beta "$t6" --size 1024 --targets "${gates[@]}" --reverse
        ;;
    bounds)
        study_python enclosure outputs/enclosed2 \
            outputs/axis2/{control,back,second,qmc,qmc_local,thermal_01,thermal_025,fine,n2048,k36,zero_c} --dense
        for count in 32 64 128 256 512; do
            study_python rational "outputs/rational$count" \
                outputs/axis2/{control,back,second,fine,zero_c} --length "$count"
        done
        study_python rational --replay outputs/rational256/witnesses.csv
        ;;
    folds)
        study_python anchor outputs/anchor/plain
        study_python anchor outputs/anchor/fine --targets 2.8 2.9 --length 18 --size 1024
        study_python anchor outputs/anchor/reverse --reverse --targets 2.8 2.9
        study_python anchor outputs/anchor/qmc --model rai --length 0 --gamma 0 --targets 2.8 2.9
        study_python folds outputs/anchor/plain outputs/arc
        study_python folds outputs/anchor/plain outputs/arc025 --ds .25 --count 320
        study_python folds outputs/anchor/fine outputs/arc18 --ds 1.25 --count 100
        ;;
    maxwell)
        study_python maxwell outputs/maxwell/closed --reverse
        study_python maxwell outputs/maxwell/open --gamma 1
        study_python maxwell outputs/maxwell/local --convention local
        study_python maxwell outputs/maxwell/hot --beta .1
        study_python maxwell outputs/maxwell/n1024 --size 1024 --targets .2 .4 .6 .9 1.6 1.8
        study_python maxwell outputs/maxwell/k18 --size 1024 --length 18 --targets .2 .4 .6 .9 1.6 1.8 --reverse
        study_python maxwell outputs/maxwell/k36 --size 1024 --length 36 --targets .4 .6 1.6 1.8
        ;;
    atlas)
        study_python atlas outputs/atlas_forward
        study_python atlas outputs/atlas_reverse --reverse
        study_python rational outputs/atlas_rational2 outputs/atlas_forward outputs/atlas_reverse --length 256
        study_python rational --replay outputs/atlas_rational2/witnesses.csv
        study_python enclosure outputs/atlas_enclosed outputs/atlas_forward outputs/atlas_reverse
        ;;
    recover)
        study_python recover outputs/recover outputs/axis2/{qmcback,qmcwarm,qmc1retry,qmc1,m6K} \
            outputs/atlas_{forward,reverse}
        ;;
    nested)
        study_python nested outputs/nested --workers 3
        study_python rational --replay outputs/nested/witnesses.csv
        ;;
    control)
        study_run control control
        ;;
    runs)
        study_run second second --model th1.04_w0.9_xi10_eps4
        study_run rai rai --model rai --beta 1
        for k in 15 45; do
            study_run "rai_k$k" "rai_k$k" --model rai --beta 1 --sample-len "$k" --engines fp64
        done
        for k in 0.25 0.1; do
            study_run "beta$k" "beta$k" --model rai --beta "$k" --engines fp64 mixed
        done
        study_run resolved resolved_fine --engines fp64 --dw .0625
        study_run medium medium_fine --engines fp64 mixed accelerated --dw .15
        study_run wong6 wong6_fine --engines fp64 --beta "$t6" --dw .0625
        study_run rai_fine rai_fine --model rai --engines fp64 --dw .0625 --sample-len 12 --beta 1
        study_run eta_low eta_low --engines fp64 --dw .03125 --eta .125
        study_run large_k large_k --engines fp64 --dw .0625 --sample-len 18
        study_run second_resolved second_resolved --model th1.04_w0.9_xi10_eps4 --engines fp64 --dw .0625 --width 500
        study_run wong6stock wong6stock --beta "$t6"
        ;;
    resolution)
        study_python branches outputs/runs/control outputs/refine
        study_python branches outputs/runs/control outputs/frozen --frozen
        study_python resolution decimate outputs/runs/control outputs/phases --fine outputs/refine/1.8_eighth_cpu.npz
        study_python resolution paired outputs/runs/control outputs/paired
        study_python resolution regulator outputs/runs/control outputs/regulator
        study_python shadow outputs/runs/control outputs/perturb --cpu-cases
        ;;
    cuda)
        study_python cuda_atlas outputs/cuda2
        study_python inverse outputs/inverse --fresh outputs/runs/control --gpu
        study_python roundoff outputs/inverse/inverse.csv outputs/roundoff
        study_python compare outputs/comparison
        ;;
    cpu)
        study_python cpu_atlas outputs/cpu
        ;;
    sampling)
        for tag in quarter eighth reduced; do
            study_python sampling "outputs/sampling_$tag" "$tag"
        done
        ;;
    impurity)
        study_python cthyb outputs/ct/exact
        study_python cthyb outputs/ct/exact2 --seed 277319 --chains 24 --workers 3 --blocks 64 --warm 9000 --intervals 32768
        study_python cthyb outputs/ct/control --axis outputs/axis2/control
        study_python cthyb outputs/ct/back --axis outputs/axis2/back --targets 2.8 2.9 --seed 8492
        study_python cthyb outputs/ct/qmc --axis outputs/axis2/qmc --seed 719537
        study_python cthyb outputs/ct/long --axis outputs/axis2/control --targets 1.8 0 .9 3.3 \
            --seed 390641 --chains 16 --workers 6 --blocks 64 --warm 10000 --intervals 32768
        study_python cthyb outputs/ct/high --axis outputs/axis2/n2048 --targets 1.8 3.3 \
            --seed 250681 --workers 6 --intervals 32768
        ;;
    ct)
        study_scan control control 730001
        study_scan qmc rai 830001
        args=(--targets 1.8 2.8 2.9 3.3 0 .9 2 --workers 4 --intervals 16384 --frequencies 48 \
              --stride 2 --spacing .5 --support 750)
        study_scan local alternative 930001 "${args[@]}"
        study_scan qmc_local rai_alt 1030001 "${args[@]}"
        study_scan local constrained 930001 "${args[@]}" --enforce
        study_scan qmc_local rai_fixed 1030001 "${args[@]}" --enforce
        study_python ctcheck outputs/ctcheck outputs/scans/{control,rai,alternative}
        study_python ctcheck outputs/ct_extra outputs/scans/{rai_alt,constrained,rai_fixed}
        study_python project outputs/regularization outputs/scans/{control,rai,alternative}
        ;;
    deep)
        args=(--targets 2 --workers 3 --enforce --steps 180 --average 80 --chains 8 --warm 2000
              --blocks 12 --draws 720 --scale 4 --verify 10 --intervals 16384 --frequencies 48
              --spacing .5 --support 750)
        study_scan qmc rai_deep_low 1813001 "${args[@]}"
        study_scan qmc_local rai_deep_high 1823001 "${args[@]}"
        study_python ctcheck outputs/ct_deep outputs/scans/rai_deep_{low,high}
        ;;
    cycle)
        mkdir -p outputs/cycle
        study_python cycle outputs/cycle/ipt
        study_python cycle outputs/cycle/primary --reference outputs/cycle/ipt --workers 3 --seed 2520001
        ;;
    gates)
        study_scan gates gates 1130001 --targets "${gates[@]}" --workers 6 --intervals 16384 --frequencies 48
        study_python ctcheck outputs/ctcheck_gates outputs/scans/gates
        ;;
    thermal_axes|thermal_runs)
        for tag in warm screen candidate warm_screen warm_candidate; do
            case "$tag" in
                warm) model=th1.06_xi10_eps6 ;;
                *screen) model=th1.06_xi10_eps10 ;;
                *candidate) model=th1.08_w0.7_xi10_eps10 ;;
            esac
            args=(--model "$model")
            if [[ $tag == warm* ]]; then args+=(--beta "$hot"); fi
            if [[ $1 == thermal_axes ]]; then
                study_axis "$tag" "${args[@]}"
            else
                study_run "$tag" "$tag" "${args[@]}"
            fi
        done
        ;;
    thermal_ct)
        study_scan screen screen 1230001 --workers 5
        study_scan warm_screen warm_screen 1330001 --workers 5
        study_scan candidate candidate 1430001 --workers 5
        study_scan warm_candidate warm_candidate 1530001 --workers 5
        study_scan warm warm 1630001 --workers 5
        study_python ctcheck outputs/ct_thermal outputs/scans/{screen,candidate,warm,warm_screen,warm_candidate}
        ;;
    results)
        study_python benchmarks outputs/benchmarks --ct outputs/scans
        study_python midspec outputs/midspec
        study_python stm outputs/stm
        study_python filter outputs/filter
        study_python temperature outputs/temperature
        ;;
    figures)
        study_python figures outputs/figures
        ;;
    *)
        echo "Неизвестный этап $1" >&2
        return 2
        ;;
    esac
}

if (( $# == 0 )); then
    set -- closed theorem inputs limits axes bounds folds maxwell atlas recover nested control runs resolution \
           cuda cpu sampling impurity ct deep cycle gates thermal_axes thermal_runs thermal_ct results figures
fi
for stage in "$@"; do
    if [[ ! $stage =~ ^[a-z_]+$ ]]; then exit 2; fi
    log=$(mktemp "logs/$stage.XXXXXX")
    echo "[$(date -u +%T)] $stage $work/$log"
    study_stage "$stage" 2>&1 | tee "$log"
done
