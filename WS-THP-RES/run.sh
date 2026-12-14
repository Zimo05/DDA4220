#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --cl ]]; then
    shift
    cd "$(dirname "$0")"
    exec "${PYTHON:-python3}" Continual.py "$@"
fi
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
