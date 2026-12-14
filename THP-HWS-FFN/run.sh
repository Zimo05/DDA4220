#!/usr/bin/env bash
set -euo pipefail

# CL runs the ranks supplied on the command line. --single selects the original pipeline.
if [[ $# == 0 || ( ${1:-} == -* && ${1:-} != --single ) ]]; then
    if [[ ${1:-} == --cl ]]; then shift; fi
    cd "$(dirname "$0")"
    python_bin=python3
    if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    python_bin=${PYTHON:-$python_bin}
    width=128
    root=runs/dmodel_$width
    resume=0
    eval_only=0
    smoke=0
    for arg in "$@"; do
        case "$arg" in
            --help|-h)
                echo 'Select ranks with --rank 8, repeated --rank flags, or --ranks 8 4.'
                exec "$python_bin" Continual.py --help ;;
            --resume|--resume=*) resume=1 ;;
            --eval-only) resume=1; eval_only=1 ;;
            --smoke) root=runs/smoke; smoke=1 ;;
        esac
    done

    ranks=()
    args=(Continual.py)
    out=
    requested_width=
    while (( $# )); do
        case "$1" in
            --out) out=${2:?Missing output directory}; shift ;;
            --out=*) out=${1#*=} ;;
            --width) requested_width=${2:?Missing width}; shift ;;
            --width=*) requested_width=${1#*=} ;;
            --rank|--projector-rank) ranks+=("${2:?Missing rank}"); shift ;;
            --rank=*|--projector-rank=*) ranks+=("${1#*=}") ;;
            --ranks)
                shift
                if [[ $# == 0 || $1 == -* ]]; then
                    echo 'Pass one or more ranks after --ranks.' >&2
                    exit 2
                fi
                while [[ $# != 0 && $1 != -* ]]; do
                    ranks+=("$1")
                    shift
                done
                continue ;;
            *) args+=("$1") ;;
        esac
        shift
    done

    if (( ! smoke && ! eval_only )); then
        if [[ -n $requested_width && $requested_width != "$width" ]]; then
            echo "FFN CL uses d_model=$width for all ranks. Remove --width $requested_width." >&2
            exit 2
        fi
        if (( ! resume )); then requested_width=$width; fi
        if [[ /$out/ =~ /dmodel_([0-9]+)/ && ${BASH_REMATCH[1]} != "$width" ]]; then
            echo "Choose an output directory matching d_model=$width." >&2
            exit 2
        fi
    fi
    if [[ -n $requested_width ]]; then args+=(--width "$requested_width"); fi

    if (( ${#ranks[@]} == 0 )); then
        if (( ! resume )); then
            echo 'Select the ranks to train with --rank 8 or --ranks 8 4.' >&2
            exit 2
        fi
    else
        seen_ranks=' '
        for rank in "${ranks[@]}"; do
            [[ $rank =~ ^[1-9][0-9]*$ ]] || { echo "Invalid rank: $rank" >&2; exit 2; }
            if [[ $seen_ranks == *" $rank "* ]]; then
                echo "Repeated rank: $rank" >&2
                exit 2
            fi
            seen_ranks+="$rank "
        done
    fi

    if (( resume )); then
        if (( ${#ranks[@]} > 1 )); then
            echo 'Resume or evaluate one checkpoint at a time.' >&2
            exit 2
        fi
        if (( ${#ranks[@]} == 1 )); then args+=(--projector-rank "${ranks[0]}"); fi
        if [[ -n $out ]]; then args+=(--out "$out"); fi
        exec "$python_bin" "${args[@]}"
    fi

    for rank in "${ranks[@]}"; do
        dir="${out:-$root}/rank_$rank"
        if [[ ${#ranks[@]} == 1 && -n $out && /${out%/} != */dmodel_$width ]]; then
            dir=$out
        fi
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
