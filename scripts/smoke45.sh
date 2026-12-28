#!/usr/bin/env bash
set -eu
mkdir -p "$RUN_ROOT/profiles"
export MIOPEN_FIND_MODE=3
export AMD_SERIALIZE_KERNEL=0
export DATA_ROOT="$CACHE_ROOT"
export TORCH_SHOW_CPP_STACKTRACES=0
exec 9>"$CACHE_ROOT/training.lock"
flock -n 9 || exit 4
if [[ "${USE_PILOT_MANIFEST:-0}" != "1" ]]; then
python -m gravity_bayes.models.a_projection --data-root "$DATA_ROOT" --output "$RUN_ROOT/pilot_projection.jsonl" --limit 36 --workers 1 --true-partition
fi
for name in acode_s1 b_grid_200 a_general_v1; do
    echo "Profile $name"
    if ! python -u -m gravity_bayes.profile "configs/$name.yaml" ; then echo "FAILED $name"; fi
done
