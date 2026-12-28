#!/usr/bin/env bash
set -euo pipefail
source scripts/env45.sh
while python -c 'import json,os; a=json.load(open(os.environ["RUN_ROOT"]+"/audit/cache.json")); exit(int(a["rows"]>=10000 or len(a["errors"])>0))'; do
    kill -0 "$1" || exit 3
    sleep 15
done
export DATA_ROOT="$CACHE_ROOT" VERIFIED_CACHE=1
python -u -m gravity_bayes.data.audit
