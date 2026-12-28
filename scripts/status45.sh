#!/usr/bin/env bash
# Source scripts/env45.sh before using this from the server checkout.
set -eu
: "${RUN_ROOT:?}" "${CACHE_ROOT:?}"
date -Is
if [[ -r "$RUN_ROOT/train/queue.pid" ]]; then
    pid="$(cat "$RUN_ROOT/train/queue.pid")"
    ps -p "$pid" -o pid,etime,stat,comm || echo 'queue not running'
    ps --ppid "$pid" -o pid,etime,pcpu,rss,stat,comm || true
fi
free -h | head -2
df -h "$CACHE_ROOT" "$RUN_ROOT" | tail -2
if command -v rocm-smi >/dev/null; then rocm-smi --showmeminfo vram; fi
cd "$CACHE_ROOT"
python -I -S - <<'PY'
from pathlib import Path
from datetime import datetime
import os,json
runs=Path(os.environ['RUN_ROOT'])
for stage in ['audit_s1','audit']:
    path=runs/stage/'generator_contract.json'
    if path.exists():
        a=json.loads(path.read_text())
        print(stage,a['splits'],len(a['failures']),'failures')
    else:
        print(stage,'no contract yet')
if (cache:=runs/'audit/cache.json').exists():
    a=json.loads(cache.read_text())
    print('cache',a['rows'],a['verified'],len(a['errors']),'errors')
for file in sorted((runs/'train').glob('*/heartbeat.json')):
    h=json.loads(file.read_text())
    print(file.parent.name,h['status'],datetime.fromtimestamp(h['utc']).isoformat(timespec='seconds'),
        h['step'],round(h['epoch'],3),round(h['loss'],5),'last.pt',file.with_name('last.pt').exists())
    metrics=file.with_name('metrics.jsonl')
    scores=[json.loads(row) for row in metrics.read_text().splitlines() if '"validation_loss"' in row and row.endswith('}')]
    if scores:
        s=scores[-1]
        print('latest validation',s['step'],s['validation_loss'],'n',s.get('case_count'),s.get('posterior',{}).get('cover90'))
PY
