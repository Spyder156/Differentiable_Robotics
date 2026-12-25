"""Select bounded synchronized native repetitions using only predecision command mismatches."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def digest(path):return sha256(path.read_bytes()).hexdigest()
def code_hash(name):return sha256(('pixel-prefix-v1/'+name).encode()).hexdigest()


def freeze(out,original):
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'protocol.json'
    if dest.exists():raise ValueError('A frozen replay policy already exists')
    row=dict(utc=datetime.now(timezone.utc).isoformat(),parent=digest(original/'protocol.json'),
             weights=digest(original/'models/L8/native_lock.json'),selection_source=digest(Path(__file__)),
             trigger='The independent D pixel study showed first-command divergence on a schedule-matched pair in task 3. The first four complete original tasks were examined before this secondary was registered.',
             selection='Inspect all ten unordered arm pairs for each of the ten prespecified starts. Compare applied actions from zero up to the first differing query indicator or earlier endpoint. Retain every flag. If at most six differ, select all; otherwise take the first six by SHA256(pixel-prefix-v1/<key>). Keys are task/start/left/right in original mode order. No success, horizon outcome or post-disagreement reward selects a case.',
             negative_controls='One distinct command-matched case with the same two arms per selected flagged case, chosen from other tasks by a second deterministic hash of flagged/control keys. Omit only if the same pair has no unused command-matched control; disclose omission. Cap six flagged + six controls.',
             endpoint='Report original and synchronized successes, durations, actual branch tick, whether the clocks disagree, measured common sensor requests and plan hashes, all actual physical camera differences before the branch, and exact physical fingerprint at any split. Preserve the original 50 independent trajectories and all 100 pair audits.',
             hardware='D only after its live pixel study, static cadence shard and primary novel-transfer synchronized checks have relinquished the worker; prospective runtime and weights frozen from the same D study.')
    dest.write_text(json.dumps(row,indent=2))


def select(out,original):
    protocol=json.loads((out/'protocol.json').read_text())
    if protocol['selection_source']!=digest(Path(__file__)) or protocol['parent']!=digest(original/'protocol.json'):
        raise ValueError('Replay registration changed')
    design=json.loads((original/'protocol.json').read_text());flags=[];clean=[];allrows=[]
    for spec in design['native_panel']:
        key=f"t{spec['task']:02d}_i{spec['init']:02d}"
        traces={}
        for mode in design['modes']:
            with np.load(original/'native'/(key+'_'+mode+'.npz')) as d:
                traces[mode]={k:d[k] for k in ['action','cuts','plans','sim_digest','camera_digest']}
        for left,right in combinations(design['modes'],2):
            a,b=traces[left],traces[right];n=min(len(a['action']),len(b['action']))
            ca,cb=set(a['cuts']),set(b['cuts'])
            fork=next((j for j in range(n) if (j in ca)!=(j in cb)),n)
            different=np.flatnonzero(np.any(a['action'][:fork]!=b['action'][:fork],axis=1))
            if str(a['sim_digest'])!=str(b['sim_digest']) or str(a['camera_digest'])!=str(b['camera_digest']):
                raise ValueError('Original start is unpaired')
            row=dict(**spec,key=key+'_'+left+'_'+right,modes=[left,right],orig_fork_or_end=fork,
                     first_early_command=int(different[0]) if len(different) else None,
                     reset=str(a['sim_digest']),observation=str(a['camera_digest']),first_plan=sha256(a['plans'][0].tobytes()).hexdigest())
            allrows.append(row);(flags if len(different) else clean).append(row)
    selected=sorted(flags,key=lambda x:code_hash(x['key']))[:6]
    rows=[];used=set()
    for r in selected:
        rows.append(dict(r,reason='flag'))
        eligible=[q for q in clean if q['modes']==r['modes'] and q['key'] not in used]
        if eligible:
            control=min(eligible,key=lambda q:code_hash(r['key']+'/'+q['key']))
            rows.append(dict(control,reason='control',matched_to=r['key']));used.add(control['key'])
    result=dict(all_pairs=len(allrows),all_flagged=[r['key'] for r in flags],selected_flags=len(selected),
                controls=len(used),total=len(rows),rows=rows,original_command_audit=allrows)
    path=out/'selection.json';data=json.dumps(result,indent=2)
    if path.exists() and path.read_text()!=data:raise ValueError('Changed frozen subset')
    path.write_text(data);print('selected',len(flags),'flags;',len(rows),'native pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','select']);p.add_argument('out',type=Path);p.add_argument('original',type=Path)
    a=p.parse_args();(freeze if a.stage=='freeze' else select)(a.out,a.original)
