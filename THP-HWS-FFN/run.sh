#!/usr/bin/env bash
set -euo pipefail

# No arguments or --cl runs the CL sweep. --single selects the original pipeline.
if [[ $# == 0 || ( ${1:-} == -* && ${1:-} != --single ) ]]; then
    if [[ ${1:-} == --cl ]]; then shift; fi
    cd "$(dirname "$0")"
    python_bin=python3
    if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    python_bin=${PYTHON:-$python_bin}
    root=runs
    for arg in "$@"; do
        case "$arg" in
            --resume|--resume=*|--eval-only|--help|-h)
                exec "$python_bin" Continual.py "$@" ;;
            --smoke) root=runs/smoke ;;
        esac
    done

    ranks=(2 4 6 8 16)
    args=(Continual.py)
    out=
    while (( $# )); do
        case "$1" in
            --out) out=${2:?Missing output directory}; shift ;;
            --out=*) out=${1#*=} ;;
            --rank|--projector-rank) ranks=("${2:?Missing rank}"); shift ;;
            --rank=*|--projector-rank=*) ranks=("${1#*=}") ;;
            *) args+=("$1") ;;
        esac
        shift
    done
    for rank in "${ranks[@]}"; do
        [[ $rank =~ ^[1-9][0-9]*$ ]] || { echo "Invalid rank: $rank" >&2; exit 2; }
        dir="${out:-$root}/rank_$rank"
        if [[ ${#ranks[@]} == 1 && -n $out ]]; then dir=$out; fi
        if [[ -e "$dir/metrics.json" || -e "$dir/checkpoint" ]]; then
            echo "Results exist in $dir. Use a new --out or --resume with a checkpoint." >&2
            exit 1
        fi
        mkdir -p "$dir"
        echo "Starting rank $rank -> $dir"
        "$python_bin" "${args[@]}" --projector-rank "$rank" --out "$dir" 2>&1 | tee -a "$dir/train.log"
    done
    exit 0
fi

if [[ ${1:-} == --single ]]; then shift; fi
device=0
data=data/data_so/fold1/
batch=4
n_head=4
n_layers=4
d_model=512
d_rnn=64
d_inner=1024
d_k=512
d_v=512
dropout=0.1
lr=1e-4
smooth=0.1
epoch=100
log=log.txt

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$device python Main.py -data $data -batch $batch -n_head $n_head -n_layers $n_layers -d_model $d_model -d_rnn $d_rnn -d_inner $d_inner -d_k $d_k -d_v $d_v -dropout $dropout -lr $lr -smooth $smooth -epoch $epoch -log $log
