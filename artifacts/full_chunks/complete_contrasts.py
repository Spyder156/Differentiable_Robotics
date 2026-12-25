"""Evaluate all complete preregistered contrasts when an unrelated control is partially observed."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace
from analyze import analyze,load,read
from closing import METHODS
from lock import sha
from monitor import write
from supervise import condition,SEEDS
from task_table import write_table


def run(root):
    base=root/'analysis';final=json.loads((base/'closure-verified.json').read_text());plan0=json.loads((base/'control_pilot/comparison.json').read_text())
    supported={name for name in METHODS if all(v[name]==160 for v in final['summary']['rows_present_per_seed_and_arm'].values())}
    comps={k:v for k,v in plan0['comparisons'].items() if set(v)<=supported}
    manifest=root/'protocol/test.jsonl';dst=base/'full_contrasts_three_seeds';provenance={};bank={k:{s:{} for s in SEEDS} for k in sorted(supported)}
    inventory={r['row']:r for r in read(base/'native-checksums.jsonl')}
    for block in ['shadow/all','wave2','wave3']:
        mf=root/'protocol'/(block+'.jsonl');paths={k:{str(s):('shadow_' if block=='shadow/all' else '')+condition('geometry',s,*METHODS[k]) for s in SEEDS} for k in bank}
        one=load(root,mf,paths,False)
        for k,v in one.items():
            for s,rows in v.items():
                for (su,t,i),row in rows.items():
                    location=f'native/test/{row["model"]}/rows/{su}_t{t:02d}_i{i:02d}.json';known=inventory[location]
                    if known['row_sha256']!=sha(root/location) or row['trace_path']!=known['trace']:raise ValueError('Changed archived physical evidence')
                if bank[k][s].keys()&rows.keys():raise ValueError('Duplicate cohort')
                bank[k][s].update(rows)
        provenance[mf.relative_to(root).as_posix()]=dict(manifest_sha256=sha(mf),deployments=paths)
    arms={k:{str(s):condition('geometry',s,*METHODS[k]) for s in SEEDS} for k in bank}
    plan=dst/'comparison.json';write(plan,dict(arms=arms,comparisons=comps,source_cohorts=provenance,selection='Only prespecified contrasts with both arms present for all 160 starts and all three seeds in the signed closure.'))
    analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=dst/'outcomes.json',verify_traces=False),preloaded=bank)
    write_table(base,dst)
    print((dst/'outcomes.json').as_posix(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
