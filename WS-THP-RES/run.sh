#!/usr/bin/env bash
set -euo pipefail

# No arguments or --cl runs the CL sweep. --single selects the original pipeline.
if [[ $# == 0 || ( ${1:-} == -* && ${1:-} != --single ) ]]; then
    if [[ ${1:-} == --cl ]]; then shift; fi
    cd "$(dirname "$0")"
    python_bin=${PYTHON:-python3}
    root=runs
    for arg in "$@"; do
        case "$arg" in
            --resume|--resume=*|--eval-only|--help|-h)
                exec "$python_bin" Continual.py "$@" ;;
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
