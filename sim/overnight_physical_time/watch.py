"""Show complete native conditions only and surface exceptions or stalled durable workers."""
import json,time
from pathlib import Path
import sys

def status(root):
    locks=root/'locks';report={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    report['model_locks']=len(list(locks.glob('*.json')))
    groups={d.name:sum(1 for _ in d.glob('*.npz')) for d in (root/'native').glob('*') if d.is_dir()}
    report['native_rows']=sum(groups.values());report['complete_80_start_conditions']=sum(v==80 for v in groups.values());report['partial_groups']={k:v for k,v in groups.items() if v!=80}
    report['clock_surgery_rows']=sum(1 for _ in (root/'clock_only/native').glob('*/*.npz'))
    report['fresh_native_rows']=sum(1 for _ in (root/'fresh_replication/native').glob('*/*.npz'))
    report['common_hazard_rows']=sum(1 for _ in (root/'common_hazards/native').glob('*/*.npz'))
    report['frozen_tape_checks']={k:sum(1 for _ in (root/k).glob('*.json')) for k in ('audits','ranks','cadence','precision','conditioning')}
    report['complete']={k:(root/k).exists() for k in ('fit.complete','native_0.complete','native_1.complete','clock_only/native.complete','remote_complete.json','local_verification.json')}
    report['reports']={k:(root/k).exists() for k in ['reader/geometry.html','native_summary.json','clock_only/summary.json','reader/index.html','report.md']}
    report['log_errors']={}
    for d in [root/'logs',root/'clock_only/logs']:
        for path in sorted(d.glob('*.log')):
            if path.name.startswith(('physics_','sim_')):continue
            text=path.read_text(errors='replace')[-2200:]
            if 'Traceback (most recent call last)' in text or 'OutOfMemoryError' in text:report['log_errors'][str(path.relative_to(root))]=text[-180:]
    return report
if __name__=='__main__':print(json.dumps(status(Path(sys.argv[1])),indent=2))
