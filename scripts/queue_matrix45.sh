#!/usr/bin/env bash
# Start in an immutable snapshot after sourcing scripts/env45.sh. No legacy jobs.
set -euo pipefail
: "${CACHE_ROOT:?}" "${RUN_ROOT:?}" "${CODE_VERSION:?}"
export DATA_ROOT="$CACHE_ROOT" MIOPEN_FIND_MODE=3
exec 8>"$CACHE_ROOT/queue.lock"
flock -n 8 || exit 4
train="$RUN_ROOT/train"
mkdir -p "$train/matrix"
echo "$$" > "$train/queue.pid"
driver="$CODE_VERSION"
trap 'echo "exit=$? at $(date -Is)"' EXIT
check_pause() { if [[ -e "$CACHE_ROOT/PAUSE" ]]; then exit 75; fi; }
run_trial() {
    local cfg="configs/$1.yaml" job="$train/${2}_gz_only_1729" action
    check_pause
    action=$(python -B scripts/matrix_state.py "$cfg" "$job")
    echo "$(date -Is) $action $1 $CODE_VERSION"
    if [[ "$action" == done ]]; then return; fi
    local options=()
    if [[ "$action" == resume ]]; then options+=(--resume); fi
    if [[ "$route" != b0 ]]; then python -Bu scripts/grid_gate.py "$cfg"; fi
    python -Bu -m gravity_bayes.cli profile --config "$cfg"
    check_pause
    python -Bu scripts/restart_check.py "$cfg"
    check_pause
    python -Bu -m gravity_bayes.cli train --config "$cfg" --seed 1729 --run "$job" "${options[@]}"
    [[ $(python -B scripts/matrix_state.py "$cfg" "$job") == done ]]
}
for route in b0 b1 b2; do
    check_pause
    pin="$train/matrix/$route.commit"
    if [[ -f "$pin" ]]; then
        CODE_VERSION=$(cat "$pin")
    else
        CODE_VERSION="$driver"
    fi
    [[ "$CODE_VERSION" =~ ^[0-9a-f]{40}$ ]]
    cd "$CACHE_ROOT/versions/$CODE_VERSION"
    export CODE_VERSION PYTHONPATH="$PWD:$CACHE_ROOT/deps"
    if [[ "$route" == b0 ]]; then run_trial b_grid_200 b0; else run_trial "${route}_s" "$route"; fi
    run_trial "${route}_f" "${route}_fullfft"
    run_trial "${route}_sf" "${route}_joint"
done
echo "matrix finished $(date -Is)"
