#!/usr/bin/env bash
# Run all checks for one research stage, in order, stopping at the first failure:
#   1. protected harness and approved stock patch checks
#   2. TLA+ model check
#   3. stock and candidate Taffy suites
#   4. candidate/stock comparison, fallback and baseline call-isolation checks
#   5. Criterion benchmark and result file (unless --check-only is passed)
#
# Usage: research/run-stage.sh <stage> [--gpu] [--check-only]
# Stages: grid-maximise grid-fr grid-stretch grid-align flex flex-base flex-lines flex-cross flex-align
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
check_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) gpu=1 ;;
        --check-only) check_only=1 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

case "$stage" in
    grid-maximise) feature="research-grid-maximise"; gpu_feature="research-grid-maximise-gpu" ;;
    grid-fr) feature="research-grid-fr"; gpu_feature="research-grid-fr-gpu" ;;
    grid-stretch) feature="research-grid-stretch"; gpu_feature="research-grid-stretch-gpu" ;;
    grid-align) feature="research-grid-align"; gpu_feature="research-grid-align-gpu" ;;
    flex) feature="research-flex-onepass"; gpu_feature="research-flex-gpu" ;;
    flex-base) feature="research-flex-base"; gpu_feature="research-flex-base-gpu" ;;
    flex-lines) feature="research-flex-lines"; gpu_feature="research-flex-lines-gpu" ;;
    flex-cross) feature="research-flex-cross"; gpu_feature="research-flex-cross-gpu" ;;
    flex-align) feature="research-flex-align"; gpu_feature="research-flex-align-gpu" ;;
    *)
        echo "unknown stage: $stage" >&2
        exit 2
        ;;
esac

features="$feature"
if [[ $gpu -eq 1 ]]; then
    features="$feature,$gpu_feature"
fi

echo "== protected harness check: $stage =="
"$ROOT/research/check-protected.sh"

echo "== approved stock patch check: $stage =="
"$ROOT/research/check-stock.sh"

echo "== model check: $stage =="
"$ROOT/research/$stage/verify.sh"

echo "== Taffy stock suite: $stage =="
cargo test --tests

echo "== Taffy candidate suite: $stage ($features) =="
cargo test --tests --features "$features"

echo "== comparison and baseline call isolation: $stage =="
cargo run --release --quiet --features "$features" --example layout_discovery_driver -- "$stage" --compare-only

if [[ $check_only -eq 1 ]]; then
    exit 0
fi

echo "== benchmark and result: $stage =="
cargo run --release --quiet --features "$features" --example layout_discovery_driver -- "$stage" --benchmark
