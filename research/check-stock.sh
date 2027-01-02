#!/usr/bin/env bash
# Verify that the stock Taffy source is still the upstream implementation at
# STOCK_COMMIT (default fd161b1). Every upstream line in an existing source
# file must remain, and every added line must belong to a feature-gated call
# site or module declaration. New research modules are allowed when they are
# declared from a feature-gated module declaration.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STOCK_COMMIT="${STOCK_COMMIT:-fd161b1}"

if ! git cat-file -e "${STOCK_COMMIT}^{commit}" 2>/dev/null; then
    echo "missing stock commit: $STOCK_COMMIT" >&2
    exit 1
fi

failed=0
APPROVED_PATCH="$ROOT/research/approved-stock.patch"

# 0. The complete diff of existing upstream source files must match the
#    approved patch exactly. This prevents adding unapproved code inside an
#    existing feature-gated region or immediately after it.
if [[ ! -f "$APPROVED_PATCH" ]]; then
    echo "FAIL  missing approved stock patch: $APPROVED_PATCH" >&2
    exit 1
fi
stock_paths=()
while IFS= read -r stock_path; do
    stock_paths+=("$stock_path")
done < <(git ls-tree -r --name-only "$STOCK_COMMIT" -- src)
current_patch="$(mktemp "${TMPDIR:-/tmp}/taffy-stock-diff.XXXXXX")"
trap 'rm -f "$current_patch"' EXIT
git diff --no-color --no-ext-diff --binary "$STOCK_COMMIT" -- "${stock_paths[@]}" > "$current_patch"
if ! cmp -s "$APPROVED_PATCH" "$current_patch"; then
    echo "FAIL  current src diff does not match $APPROVED_PATCH" >&2
    diff -u "$APPROVED_PATCH" "$current_patch" | head -120 >&2 || true
    failed=1
fi

# 1. Every upstream line is still present: no deletions from existing src files.
while IFS=$'\t' read -r added deleted path; do
    [[ -n "${path:-}" ]] || continue
    if [[ ! "$path" =~ ^src/ ]]; then
        continue
    fi
    if [[ "$deleted" != "0" ]]; then
        echo "FAIL  $path: $deleted upstream line(s) removed" >&2
        failed=1
    fi
done < <(git diff --numstat "$STOCK_COMMIT" -- src)

# 2. Every added line belongs to a feature-gated call site or module
#    declaration. Each added hunk must start with a research cfg attribute.
seen_in_block=0
stock_file=1
while IFS= read -r line; do
    case "$line" in
        "+++ "*)
            path="${line#+++ b/}"
            if git cat-file -e "$STOCK_COMMIT:$path" 2>/dev/null; then
                stock_file=1
            else
                stock_file=0
            fi
            seen_in_block=0
            ;;
        "+"*)
            if [[ $stock_file -eq 0 ]]; then
                continue
            fi
            text="${line#+}"
            if [[ "$text" =~ ^[[:space:]]*$ ]]; then
                continue
            fi
            if [[ $seen_in_block -eq 0 ]]; then
                if [[ "$text" =~ ^[[:space:]]*\#\[cfg\(.*research- ]] \
                    || [[ "$text" =~ ^[[:space:]]*\#\[cfg_attr\(.*research- ]]
                then
                    seen_in_block=1
                else
                    echo "FAIL  added line outside a feature-gated block: $text" >&2
                    failed=1
                fi
            fi
            ;;
        "@@"*)
            seen_in_block=0
            ;;
        *)
            seen_in_block=0
            ;;
    esac
done < <(git diff --no-color -U0 "$STOCK_COMMIT" -- src | grep -E '^(\+\+\+ |\+|@@|diff |index |--- )' || true)

# 3. New source modules must be reachable from a feature-gated module
#    declaration in a file that exists upstream.
while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    if git cat-file -e "$STOCK_COMMIT:$path" 2>/dev/null; then
        continue
    fi
    module_name="$(basename "$path" .rs)"
    if [[ "$module_name" == "mod" ]]; then
        module_name="$(basename "$(dirname "$path")")"
    fi
    if ! grep -RInE -B12 "^[[:space:]]*(pub(\([^)]*\))?[[:space:]]+)?mod[[:space:]]+${module_name}[[:space:]]*;" src \
        | grep -qE 'cfg\(|research-'; then
        echo "FAIL  new module has no feature-gated declaration: $path" >&2
        failed=1
    fi
done < <(git diff --name-only --diff-filter=A "$STOCK_COMMIT" -- src)

if [[ $failed -eq 0 ]]; then
    echo "PASS  stock source matches $STOCK_COMMIT apart from feature-gated research call sites and modules"
fi
exit "$failed"
