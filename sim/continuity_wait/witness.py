"""Collect two frame-complete examples, selected by an explicit illustration rule."""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def select(folder):
    rows=list(csv.DictReader((folder/'confirm_trials.csv').open()))
    chosen=[];rule=[]
    for relation in (1,-1):
        for row in rows:
            a=row['wait_adaptive_geometry_ensemble_tick'];b=row['wait_ema_geometry_ensemble_tick']
            if int(row['placed_retry_'+a])-int(row['placed_retry_'+b])==relation:
                chosen.append(row['id']);rule.append(dict(id=row['id'],adaptive=int(a),ema=int(b),adaptive_minus_ema=relation));break
    protocol=json.loads((folder/'protocol.json').read_text())
    assert len(chosen)==2
    spec=dict(cases=[c for c in protocol['cases'] if c['key'] in chosen],illustration=rule,
              selection='First case in registered order for each direction of disagreement in realized native placement. Purposive illustrations, outside model selection.')
    (folder/'witness_plan.json').write_text(json.dumps(spec,indent=2))


def capture(plan):
    sys.path.insert(0,'/dev/shm/dec29_path_recovery')
    sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
    import collect, generate
    branch=generate.branch;emit=collect.emit;records=[]
    def full(env,*args,**kwargs):
        result=branch(env,*args,**kwargs)
        records.append((np.stack(env.frames),np.stack(env.states),np.stack(env.actions)))
        return result
    def packet(key,kind,**values):
        if kind!='outcomes':return
        data=dict(pay=values['pay'],steps=values['steps'],native_hashes=values['native_hashes'])
        for i,(rgb,q,a) in enumerate(records):
            assert len(rgb)==len(q)==len(a) and np.array_equal(rgb[np.linspace(0,len(rgb)-1,12,dtype=int)[::3]],values['frames'][i])
            data.update({f'rgb{i}':rgb,f'q{i}':q,f'a{i}':a})
        emit(key,'witness',**data);records.clear()
    generate.branch=full;collect.emit=packet
    collect.collect(SimpleNamespace(file=plan,skip=''))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['select','capture']);p.add_argument('path',type=Path)
    args=p.parse_args();{'select':select,'capture':capture}[args.mode](args.path)
