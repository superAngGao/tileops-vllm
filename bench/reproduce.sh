#!/usr/bin/env bash
# Use a fresh directory for each paired run on a dedicated H200.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?local Qwen3.8-27B checkpoint}"
: "${TILEOPS_SRC:?local TileOPs git repository}"
: "${WHEEL:?pinned vLLM wheel}"
: "${GPU:?GPU index or UUID}"
export MODEL="$(realpath "$MODEL")" WHEEL="$(realpath "$WHEEL")"
dest=$(realpath -m "${1:?new output directory}")
mkdir "$dest"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
rev=a8c7e9ac391ac448aaa05ae2ce3baec8f03d3f78
git clone --quiet --local --no-checkout "$TILEOPS_SRC" "$scratch/tileops"
export TILEOPS_SRC="$scratch/tileops"
git -C "$TILEOPS_SRC" -c core.autocrlf=false checkout --quiet --detach "$rev"
mkdir "$scratch/old"
git archive e723db12c65c78f316ccc62f34fa2b1dda18def4 | tar -x -C "$scratch/old"
# Use the same upstream revision and launcher for both adapter versions.
cp bench/container.sh "$scratch/old/bench/container.sh"
args=(--graph --repeat 7)
full=gemm+proj+gqa+gdn+decode
bash bench/container.sh "$dest/base" native "${args[@]}"
bash "$scratch/old/bench/container.sh" "$dest/old" "$full" --gqa "${args[@]}"
git -C "$TILEOPS_SRC" apply "$PWD/patches/tileops.patch"
bash bench/container.sh "$dest/check" contracts
bash bench/container.sh "$dest/new" "$full" --gqa "${args[@]}"
python -m bench.paired "$dest/base/native.json" "$dest/new/$full.json" \
    --old "$dest/old/$full.json" > "$dest/comparison.json"
for mode in gemm+proj silu+norm gemm+proj+silu+norm gdn decode gqa gqa+decode; do
    extra=()
    if [[ "$mode" == *gqa* ]]; then extra+=(--gqa); fi
    bash bench/container.sh "$dest/new" "$mode" "${extra[@]}" "${args[@]}"
    python -m bench.paired "$dest/base/native.json" "$dest/new/$mode.json" \
        > "$dest/$mode-summary.json"
done
bash bench/container.sh "$dest/end" native "${args[@]}"
