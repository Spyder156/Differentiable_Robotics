"""Separate independent learned parameters from repeated placements of an identical deployed model."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from protocol import ROOT,digest,record


def state_hash(state):
    sha=hashlib.sha256()
    for key,value in sorted(state.items()):
        a=value.detach().cpu().contiguous().numpy()
        sha.update(key.encode());sha.update(str(a.dtype).encode());sha.update(str(a.shape).encode());sha.update(a.tobytes())
    return sha.hexdigest()


def audit():
    models=ROOT/'models';dest=ROOT/'native';dest.mkdir(exist_ok=True)
    refs=json.loads((models/'weights_lock.json').read_text());groups=defaultdict(list);hashes={}
    for name,sha in refs['models'].items():
        p=models/(name+'.pt');assert digest(p)==sha
        ck=torch.load(p,map_location='cpu',weights_only=True)
        signature=ck['mode']+'/'+('shared' if ck['recipe']=='unified_binary' else 'separate')+'/'+state_hash(ck['state'])
        groups[signature].append(name);hashes[name]=signature
    counts={}
    for mode in ('turn','direct'):
        names=[f'joint_binary_{mode}_{seed}' for seed in (11,22,33)]
        assert len({hashes[n]for n in names})==1
        for name in names[1:]:
            entries=[]
            for original in sorted((dest/names[0]).glob('*.npz')):
                twin=dest/name/original.name
                if not twin.exists():continue
                with np.load(original) as a,np.load(twin) as b:
                    n=min(len(a['a']),len(b['a']))
                    different=np.flatnonzero(np.any(a['a'][:n]!=b['a'][:n],axis=1))
                    diagnostic={}
                    if len(different):
                        for k in ('front_hash','wrist_hash','q','a'):
                            aa,bb=a[k][:n],b[k][:n]
                            at=np.flatnonzero((aa!=bb).reshape(n,-1).any(1))
                            diagnostic[k]=int(at[0]) if len(at) else None
                        diagnostic['maximum_overlapping_action_difference']=float(np.abs(a['a'][:n]-b['a'][:n]).max())
                        calls=sorted(set(a['launch'].tolist())^set(b['launch'].tolist()))
                        diagnostic['first_query_difference']=calls[0] if calls else None
                    entries.append(dict(id=str(a['id']),first_differences=diagnostic,steps=[len(a['a']),len(b['a'])],goals=[int(a['success']),int(b['success'])],
                        first_action_difference=int(different[0]) if len(different) else None,all_applied_exact=np.array_equal(a['a'],b['a']),
                        same_reset=np.array_equal(a['start'],b['start']),same_query_schedule=np.array_equal(a['launch'],b['launch'])))
            if entries:
                counts[names[0]+'/'+name]=dict(n=len(entries),equal_goals=sum(r['goals'][0]==r['goals'][1] for r in entries),
                    equal_steps=sum(r['steps'][0]==r['steps'][1] for r in entries),applied_exact=sum(r['all_applied_exact'] for r in entries),
                    queries_exact=sum(r['same_query_schedule'] for r in entries),reset_exact=sum(r['same_reset']for r in entries),rows=entries)
    record(dest/'equivalent.json',dict(registered_fits=len(hashes),distinct_conservative_signatures=len(groups),
        interpretation='Exact complete observer parameter tensors, buffers, source-deployment threshold, mode and shared-vs-separate action motor. Replicates with equal signatures are treated as numerical/physical repeats, not independent fitted behaviors.',
        groups=dict(groups),primary_seed_replays=counts))
    if (dest/'verified.json').is_file():
        from whole_grade import trace,comparison
        cfg=json.loads((dest/'roster.json').read_text());lock=digest(dest/'deployment_lock.json')
        names=['joint_binary_turn_11','readout_binary_turn_11','fixed10']
        data={n:{} for n in names}
        for r in cfg:
            tag=r['tag'];key=r['case']['id']
            if tag in data:data[tag][key]=trace(dest/tag/(key+'.npz'),r,lock)
        ids=sorted(data['fixed10'])
        contrasts={n:comparison(data[names[1]],data[n],ids)for n in (names[0],names[2])}
        record(dest/'selected_readout.json',dict(source_fit=digest(models/(names[1]+'.json')),grade=digest(dest/'verified.json'),contrasts=contrasts))
    print('24 selected fits,',len(groups),'distinct conservative executable signatures')
if __name__=='__main__':audit()
