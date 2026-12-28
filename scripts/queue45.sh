#!/usr/bin/env bash
# Run from an immutable source checkout, after sourcing env45.sh.
set -euo pipefail
: "${CODE_VERSION:?missing code revision}" "${RUN_ROOT:?}" "${CACHE_ROOT:?}"
export DATA_ROOT="$CACHE_ROOT" MIOPEN_FIND_MODE=3
export PYTHONPATH="$PWD:$CACHE_ROOT/deps"
exec 8>"$CACHE_ROOT/queue.lock"
flock -n 8 || exit 4
echo "queue $$ version $CODE_VERSION"
mkdir -p "$RUN_ROOT/train"
echo "$$" > "$RUN_ROOT/train/queue.pid"
run_model() {
    test ! -e "$CACHE_ROOT/PAUSE" || exit 75
    local config=$1 route=$2 seed=$3
    local job="$RUN_ROOT/train/${route}_${seed}"
    if [[ -f "$job/heartbeat.json" ]] && grep -Eq '"status": "(early_stopped|finished)"' "$job/heartbeat.json"; then
        echo "completed $job"
        return
    fi
    local options=()
    if [[ -f "$job/last.pt" ]]; then options+=(--resume); fi
    echo "starting $job at $(date -Is)"
    python -Bu -m gravity_bayes.cli train --config "configs/$config.yaml" --seed "$seed" --run "$job" "${options[@]}"
}
for seed in 1729 2718 3141; do
    run_model acode_s1 acode_gz_only "$seed"
    if [[ "$seed" == "1729" ]]; then
        # No B0 training on partial data. Checkpoint testing uses full training statistics.
        test -e "$RUN_ROOT/audit/generator_contract.json"
        python -Bu -m gravity_bayes.cli profile --config configs/b_grid_200.yaml
        python -Bu scripts/restart_check.py configs/b_grid_200.yaml
    fi
    run_model b_grid_200 b0_gz_only "$seed"
done
for seed in 1729 2718 3141; do
    run_model acode_s1_prior acode_conditions_only "$seed"
done
echo "queue finished at $(date -Is)"
