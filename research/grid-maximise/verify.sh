#!/usr/bin/env bash
# Run the Grid maximize-tracks TLA+ model checks in fresh temporary directories.
#
# The reference, sweep and workgroup configurations must pass. Every barrier-off
# configuration is a negative control: TLC must find a SameAsReference violation
# in each. Deadlock checking stays enabled; the specs stutter at AllDone.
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
    "MC_GridMaximise:pass"
    "MC_GridMaximiseSweep:pass"
    "MC_GridMaximiseWorkgroup:pass"
    "MC_GridMaximiseNoInitBarrier:fail"
    "MC_GridMaximiseNoSelectBarrier:fail"
    "MC_GridMaximiseNoStepBarrier:fail"
    "MC_GridMaximiseNoRemovedBarrier:fail"
)

if [[ $# -gt 0 ]]; then
    MODELS=()
    for model in "$@"; do
        case "$model" in
            MC_GridMaximise|MC_GridMaximiseSweep|MC_GridMaximiseWorkgroup) MODELS+=("$model:pass") ;;
            MC_GridMaximiseNoInitBarrier|MC_GridMaximiseNoSelectBarrier|MC_GridMaximiseNoStepBarrier|MC_GridMaximiseNoRemovedBarrier) MODELS+=("$model:fail") ;;
            *) echo "unknown model: $model" >&2; exit 1 ;;
        esac
    done
fi

failed=0
for entry in "${MODELS[@]}"; do
    model="${entry%%:*}"
    expected="${entry##*:}"
    workdir="$(mktemp -d "${TMPDIR:-/tmp}/taffy-grid-maximise-tlc.XXXXXX")"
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
            fi
            ;;
        fail)
            if grep -q "Invariant SameAsReference is violated." "$log"; then
                echo "PASS  $model (expected counterexample: SameAsReference violated)"
                rm -rf "$workdir"
            else
                echo "FAIL  $model (expected SameAsReference violation, exit $status); log: $log" >&2
                tail -n 40 "$log" >&2
                failed=1
            fi
            ;;
    esac
done

exit "$failed"
