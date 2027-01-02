#!/usr/bin/env bash
# Run the Flex base-size TLA+ model checks in fresh temporary directories.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TLA2TOOLS_JAR="${TLA2TOOLS_JAR:-/Applications/TLA+ Toolbox.app/Contents/Eclipse/tla2tools.jar}"
TLC_WORKERS="${TLC_WORKERS:-auto}"
JAVA="${JAVA:-}"

if [[ -z "$JAVA" ]]; then
    if command -v java >/dev/null 2>&1 && java -version >/dev/null 2>&1; then
        JAVA="java"
    elif [[ -x /Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java ]]; then
        JAVA="/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java"
    else
        echo "no working java found; set JAVA" >&2
        exit 1
    fi
fi

if [[ ! -f "$TLA2TOOLS_JAR" ]]; then
    echo "missing TLA+ tools jar: $TLA2TOOLS_JAR" >&2
    exit 1
fi

MODELS=("MC_FlexBase:pass" "MC_FlexBaseParallel:pass")
if [[ $# -gt 0 ]]; then
    MODELS=()
    for model in "$@"; do
        case "$model" in
            MC_FlexBase|MC_FlexBaseParallel) MODELS+=("$model:pass") ;;
            *) echo "unknown model: $model" >&2; exit 1 ;;
        esac
    done
fi

failed=0
for entry in "${MODELS[@]}"; do
    model="${entry%%:*}"
    expected="${entry##*:}"
    workdir="$(mktemp -d "${TMPDIR:-/tmp}/taffy-flex-base-tlc.XXXXXX")"
    cp "$HERE"/*.tla "$HERE"/*.cfg "$workdir"/
    log="$workdir/tlc.log"
    set +e
    (cd "$workdir" && "$JAVA" -XX:+UseParallelGC -cp "$TLA2TOOLS_JAR" \
        tlc2.TLC -workers "$TLC_WORKERS" "$model") >"$log" 2>&1
    status=$?
    set -e
    if [[ "$expected" == "pass" ]]; then
        if [[ $status -eq 0 ]] && grep -q "Model checking completed. No error has been found." "$log"; then
            echo "PASS  $model"
            rm -rf "$workdir"
        else
            echo "FAIL  $model (expected no error, exit $status); log: $log" >&2
            tail -n 40 "$log" >&2
            failed=1
        fi
    fi
done
exit "$failed"
