#!/usr/bin/env bash
# Run the Flex alignment TLA+ model checks in fresh temporary directories.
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

MODELS=(
    "MC_FlexAlign:pass"
    "MC_FlexAlignSequential:pass"
    "MC_FlexAlignParallel:pass"
    "MC_FlexAlignWorkgroup:pass"
    "MC_FlexAlignNoPartialsBarrier:fail"
    "MC_FlexAlignNoReduceBarrier:fail"
    "MC_FlexAlignNoPublishBarrier:fail"
)
if [[ $# -gt 0 ]]; then
    MODELS=()
    for model in "$@"; do
        case "$model" in
            MC_FlexAlign|MC_FlexAlignSequential|MC_FlexAlignParallel|MC_FlexAlignWorkgroup)
                MODELS+=("$model:pass") ;;
            MC_FlexAlignNoPartialsBarrier|MC_FlexAlignNoReduceBarrier|MC_FlexAlignNoPublishBarrier)
                MODELS+=("$model:fail") ;;
            *) echo "unknown model: $model" >&2; exit 1 ;;
        esac
    done
fi

failed=0
for entry in "${MODELS[@]}"; do
    model="${entry%%:*}"
    expected="${entry##*:}"
    workdir="$(mktemp -d "${TMPDIR:-/tmp}/taffy-flex-align-tlc.XXXXXX")"
    cp "$HERE"/*.tla "$HERE"/*.cfg "$workdir"/
    log="$workdir/tlc.log"
    set +e
    (cd "$workdir" && "$JAVA" -XX:+UseParallelGC -cp "$TLA2TOOLS_JAR" \
        tlc2.TLC -workers "$TLC_WORKERS" "$model") >"$log" 2>&1
    status=$?
    set -e
    case "$expected" in
        pass)
            if [[ $status -eq 0 ]] && grep -q "Model checking completed. No error has been found." "$log"; then
                echo "PASS  $model"
                rm -rf "$workdir"
            else
                echo "FAIL  $model (expected no error, exit $status); log: $log" >&2
                tail -n 40 "$log" >&2
                failed=1
            fi ;;
        fail)
            if grep -q "Invariant SameAsReference is violated." "$log"; then
                echo "PASS  $model (expected counterexample: SameAsReference violated)"
                rm -rf "$workdir"
            else
                echo "FAIL  $model (expected SameAsReference violation, exit $status); log: $log" >&2
                tail -n 40 "$log" >&2
                failed=1
            fi ;;
    esac
done
exit "$failed"
