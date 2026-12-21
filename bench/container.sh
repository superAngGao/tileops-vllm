#!/usr/bin/env bash
# Reproduce the isolated H200 experiment on a GPU assigned to you.
set -euo pipefail
: "${GPU:?set GPU to an available GPU index or UUID}"
: "${MODEL:?set MODEL to the local checkpoint directory}"
: "${TILEOPS_SRC:?set TILEOPS_SRC to the pinned TileOPs checkout}"
: "${WHEEL:?set WHEEL to the pinned vLLM wheel}"
cd "$(dirname "$0")/.."
output=${1:?provide an output directory and at least one mode}
shift
: "${1:?provide at least one mode}"
mkdir -p "$output"
echo "c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b  $WHEEL" | sha256sum -c -
case "$(git -C "$TILEOPS_SRC" rev-parse HEAD)" in
    a8c7e9ac391ac448aaa05ae2ce3baec8f03d3f78|92e532a891e5df870cb5b29765bf578951c72b88) ;;
    *) echo "Use a tested TileOPs revision from README.md" >&2; exit 1 ;;
esac
test -f "$MODEL/config.json"
docker run --rm --gpus "device=$GPU" --shm-size=8g --entrypoint bash \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_NO_USAGE_STATS=1 \
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/tileops/src \
  -v "$(realpath "$MODEL"):/model:ro" -v "$(realpath "$TILEOPS_SRC"):/tileops:ro" \
  -v "$(realpath "$WHEEL"):/wheels/$(basename "$WHEEL"):ro" \
  -v "$PWD:/src:ro" -v "$(realpath "$output"):/result" -w /tmp \
  ghcr.io/tile-ai/tileops-ci-runner@sha256:0aea23439ebe3cde83c9e9eb03ba92fcfc2d53b8dcb4f816bc06a258bc391905 -c '
    set -eu
    unset PIP_CONSTRAINT
    python -m pip install --no-index --no-deps /wheels/*.whl
    if [[ "$1" == contracts ]]; then
        python -u /src/bench/contracts.py
        exit
    fi
    if [[ "$1" != native ]]; then
        mkdir /tmp/plugin
        cp -R /src/pyproject.toml /src/tileops_vllm /tmp/plugin/
        python -m pip install --no-index --no-deps --no-build-isolation /tmp/plugin
    fi
    python -u /src/bench/run.py /model /result "$@"
  ' bash "$@"
