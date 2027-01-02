#!/usr/bin/env bash
# Check that person-owned harness files (driver, run scripts, stock adapters,
# approved patch and reference models) have not changed since review.
# Usage: research/check-protected.sh [--update]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LIST="research/protected-files.txt"
SUMS="research/protected-files.sha256"
if [[ "${1:-}" == "--update" ]]; then
    while IFS= read -r path; do
        [[ -n "$path" ]] || continue
        shasum -a 256 "$path"
    done < "$LIST" > "$SUMS"
    echo "updated $SUMS"
    exit 0
fi
if [[ ! -f "$SUMS" ]]; then
    echo "FAIL  missing $SUMS" >&2
    exit 1
fi
current="$(mktemp "${TMPDIR:-/tmp}/taffy-protected.XXXXXX")"
trap 'rm -f "$current"' EXIT
while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    shasum -a 256 "$path"
done < "$LIST" > "$current"
if ! cmp -s "$SUMS" "$current"; then
    echo "FAIL  protected harness files changed; review required:" >&2
    diff -u "$SUMS" "$current" | sed -n 's/^[-+][0-9a-f]*  //p' | sort -u >&2 || true
    exit 1
fi
echo "PASS  protected harness files unchanged"
