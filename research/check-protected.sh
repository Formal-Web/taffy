#!/usr/bin/env bash
# Check that person-owned harness files (driver, run scripts, stock adapters,
# approved patch, reference models and pass rules) have not changed since
# review. The path manifest is generated from the fixed files plus every
# subject verify script and MC pass-rule module.
# Usage: research/check-protected.sh [--update]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LIST="research/protected-files.txt"
SUMS="research/protected-files.sha256"

generate_paths() {
    {
        cat <<'EOF'
.github/workflows/ci.yml
research/approved-stock.patch
research/check-protected.sh
research/check-stock.sh
research/driver/fixtures.rs
research/driver/main.rs
research/driver/mod.rs
research/driver/stock_adapters.rs
research/flex/Flex.tla
research/flex-base/FlexBase.tla
research/flex-cross/FlexCross.tla
research/flex-lines/FlexLines.tla
research/grid-align/GridAlign.tla
research/grid-fr/GridFr.tla
research/grid-maximise/GridMaximise.tla
research/grid-stretch/GridStretch.tla
research/protected-files.txt
research/run-stage.sh
EOF
        find research -mindepth 2 -maxdepth 2 -type f \
            \( -name "verify.sh" -o -name "MC_*.cfg" -o -name "MC_*.tla" \) -print
    } | LC_ALL=C sort -u
}

hash_paths() {
    local output="$1"
    : > "$output"
    while IFS= read -r path; do
        [[ -n "$path" ]] || continue
        if [[ ! -f "$path" ]]; then
            echo "FAIL  protected path missing: $path" >&2
            return 1
        fi
        shasum -a 256 "$path" >> "$output"
    done < "$LIST"
}

if [[ $# -gt 1 || $# -eq 1 && "$1" != "--update" ]]; then
    echo "usage: $0 [--update]" >&2
    exit 2
fi

if [[ "${1:-}" == "--update" ]]; then
    generate_paths > "$LIST"
    hash_paths "$SUMS"
    echo "updated $LIST and $SUMS"
    exit 0
fi

expected="$(mktemp "${TMPDIR:-/tmp}/taffy-protected-paths.XXXXXX")"
trap 'rm -f "$expected"' EXIT
generate_paths > "$expected"
if [[ ! -f "$LIST" || ! -s "$LIST" ]]; then
    echo "FAIL  missing protected path manifest: $LIST" >&2
    exit 1
fi
if ! cmp -s "$LIST" "$expected"; then
    echo "FAIL  protected path manifest is incomplete or stale:" >&2
    diff -u "$LIST" "$expected" >&2 || true
    exit 1
fi
if [[ ! -f "$SUMS" ]]; then
    echo "FAIL  missing $SUMS" >&2
    exit 1
fi
current="$(mktemp "${TMPDIR:-/tmp}/taffy-protected.XXXXXX")"
trap 'rm -f "$expected" "$current"' EXIT
hash_paths "$current"
if ! cmp -s "$SUMS" "$current"; then
    echo "FAIL  protected harness files changed; review required:" >&2
    diff -u "$SUMS" "$current" | sed -n 's/^[-+][0-9a-f]*  //p' | sort -u >&2 || true
    exit 1
fi
echo "PASS  protected harness files unchanged"
