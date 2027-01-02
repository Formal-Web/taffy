#!/usr/bin/env bash
# Run all correctness checks and the benchmark for one research stage, then
# write the shared driver result under research/<stage>/results/<commit>.json.
#
# Usage: research/run-stage.sh <stage> [--gpu]
# Stages: grid-maximise grid-fr grid-stretch grid-align flex flex-base flex-lines flex-cross
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <stage> [--gpu]" >&2
    exit 2
fi

stage="$1"
shift
gpu=0
if [[ "${1:-}" == "--gpu" ]]; then
    gpu=1
fi

case "$stage" in
    grid-maximise) feature="research-grid-maximise"; gpu_feature="research-grid-maximise-gpu" ;;
    grid-fr) feature="research-grid-fr"; gpu_feature="research-grid-fr-gpu" ;;
    grid-stretch) feature="research-grid-stretch"; gpu_feature="research-grid-stretch-gpu" ;;
    grid-align) feature="research-grid-align"; gpu_feature="research-grid-align-gpu" ;;
    flex) feature="research-flex-onepass"; gpu_feature="research-flex-gpu" ;;
    flex-base) feature="research-flex-base"; gpu_feature="research-flex-base-gpu" ;;
    flex-lines) feature="research-flex-lines"; gpu_feature="research-flex-lines-gpu" ;;
    flex-cross) feature="research-flex-cross"; gpu_feature="research-flex-cross-gpu" ;;
    *)
        echo "unknown stage: $stage" >&2
        exit 2
        ;;
esac

features="$feature"
if [[ $gpu -eq 1 ]]; then
    features="$feature,$gpu_feature"
fi

echo "== model check: $stage =="
"$ROOT/research/$stage/verify.sh"

echo "== differential and Taffy suite: $stage ($features) =="
cargo test --tests --features "$features"

echo "== benchmark and result: $stage =="
cargo run --release --features "$features" --example layout_discovery_driver -- "$stage"
