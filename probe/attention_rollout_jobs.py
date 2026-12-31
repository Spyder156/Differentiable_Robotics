"""Generate immutable, strided job lists without consulting terminal outcomes."""
import argparse
import json
from pathlib import Path
from attention_rollout_protocol import NATIVE,digest,dumps
HERE=Path(__file__).resolve().parent

def make(group):
    reg=NATIVE/'protocol.json';p=json.loads(reg.read_text());source=Path('/media/raghav/HardDrive1/ActionTokenisation/attention_motor/goal_fit');jobs=[];stage=group;models={}
    def add(case,arm,model=None,depth=0,cadence=8):
        if model and model not in models:
            f=source/(model+'.pt');receipt=json.loads(f.with_suffix('.json').read_text());models[model]=digest(f.read_bytes());assert receipt['sha256']==models[model]
        jobs.append(dict(case=case,arm=arm,model=model,depth=depth,cadence=cadence))
    if group in ('sentinel','sentinel_repeat'):
        stage='sentinel';add(dict(id='spatial_t00_i19',suite='spatial',task=0,layout=19,exposure='historical'), 'stock')
    elif group in ('fit','validation','test','disturbed'):
        stage='fork'
        rows=p['forks'].get(group)
        if group=='disturbed':
            source_roster=NATIVE.parent/'selector/disturbed/roster.json'
            assert digest(source_roster.read_bytes())=='91542f5db6b77b49d3d0453f1d2e7b8de047b84b0306b4283ab6ed0b57deacfb'
            rows=[dict(r,physical=r['group'],perturb=r['pulse'],exposure='held')for r in json.loads(source_roster.read_text())]
        for c in rows:
            for arm in ('carry','extra_pass','refresh'):add(c,arm,'two_11',1)
    elif group=='stock':
        for c in p['whole']:add(c,'stock')
    elif group.startswith('whole') or group.startswith('repeat'):
        seed=int(group.split('_')[-1]);rows=p['whole'] if seed==11 else p['seed_repeats']
        for c in rows:
            for family in ('one','two','shared'):
                for d in (1,2):add(c,f'{family}{d}_s{seed}',f'{family}_{seed}',d)
    elif group=='budget':
        for c in p['live']:
            for cadence in (5,8,10):add(c,f'fixed{cadence}','two_11',1,cadence)
    elif group=='live':
        for c in p['live']:
            for arm in p['live_conditions']:add(c,arm,'two_11',1,10)
    else:raise ValueError(group)
    out=NATIVE/'manifests'/f'{group}.json';out.parent.mkdir(exist_ok=True,parents=True)
    pack=dumps(dict(group=group,stage=stage,jobs=jobs,model_sha=models,protocol=digest(reg.read_bytes()),producer=digest((HERE/'attention_rollout_native.py').read_bytes())))
    if out.exists():assert out.read_bytes()==pack
    else:out.write_bytes(pack)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('group');print(make(ap.parse_args().group))
