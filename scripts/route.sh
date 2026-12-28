#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cfg=configs/a_general_v1.yaml
action="${1:---help}"
if (( $# )); then shift; fi
case "$action" in
    profile|train|audit-renderer|build-labels)
        exec python -m gravity_bayes.cli "$action" --config "$cfg" "$@" ;;
    restart-check) exec python scripts/restart_check.py "$cfg" ;;
    sample|evaluate|audit) exec python -m gravity_bayes.cli "$action" "$@" ;;
    *) printf '%s\n' "$cfg" "profile | restart-check | train | sample | evaluate | audit | build-labels | audit-renderer" ;;
esac
