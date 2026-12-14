#!/usr/bin/env bash
set -euo pipefail

# CL runs the ranks supplied on the command line. --single selects the original pipeline.
if [[ $# == 0 || ( ${1:-} == -* && ${1:-} != --single ) ]]; then
    if [[ ${1:-} == --cl ]]; then shift; fi
    cd "$(dirname "$0")"
    python_bin=${PYTHON:-python3}
    root=runs
    resume=0
    for arg in "$@"; do
        case "$arg" in
            --help|-h)
                echo 'Select ranks with --rank 8, repeated --rank flags, or --ranks 8 4.'
                exec "$python_bin" Continual.py --help ;;
            --resume|--resume=*|--eval-only) resume=1 ;;
        esac
    done

    ranks=()
    args=(Continual.py)
    out=
    while (( $# )); do
        case "$1" in
            --out) out=${2:?Missing output directory}; shift ;;
            --out=*) out=${1#*=} ;;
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
data=${1:-data/data_so/fold1}
if [[ "$data" != /* ]]; then data="$PWD/$data"; fi
cd "$(dirname "$0")"
python_bin=${PYTHON:-python3}
epochs=${EPOCHS:-30}
if [[ -z "${CHECKPOINT:-}" ]]; then
    "$python_bin" Main.py -data "$data" -causal -epoch "$epochs" -baseline -save thp.pt -log thp.log
    "$python_bin" Main.py -data "$data" -causal -epoch "$epochs" -pretrained thp.pt -save ws-thp.pt -log ws-thp.log
fi
"$python_bin" Online.py -data "$data" -checkpoint "${CHECKPOINT:-ws-thp.pt}" -mode full \
    -split "${SPLIT:-dev}" -log online.jsonl -save ws-consolidated.pt
