"""Register the separate equal-budget INERTIA fusion and learned encoder tests."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from cohorts import store
from lock import seal,sha


def cohorts(root):
    path=root/'protocol/secondary';path.mkdir(exist_ok=True,parents=True)
    for split,init_ids in [('validation',(2,15)),('test',(11,42))]:
        bank=[];devices=[[],[]]
        for n,init in enumerate(init_ids):
            for j,suite in enumerate(('spatial','object','goal','10')):
                for k,task in enumerate((0,4)):
                    row=dict(suite=suite,task=task,init=init,split=split,
                             task_exposure='heldout_instruction' if suite=='10' else 'training_instruction')
                    bank.append(row);devices[(j+k+n)%2].append(row)
        store(path/f'pixel_{split}.jsonl',bank)
        for d,sub in zip(('a','b'),devices):store(path/f'pixel_{split}_{d}.jsonl',sub)


def fusion(root):
    root=root.absolute();proto=root/'protocol';code=root/'code';sub=proto/'secondary'
    files=[proto/'wave1.jsonl',proto/'wave1_a.jsonl',proto/'wave1_b.jsonl']
    receipt=root/'cache/manifest.json'
    for mode,mask in [('geometry',False),('free',False),('geometry',True)]:
        ck=root/'inertia_models'/f'{mode}_s11.pt';cal=ck.with_suffix('.json')
        data=json.loads(cal.read_text())
        if data['sha256']!=sha(ck) or data['manifest_sha256']!=sha(receipt):raise ValueError('Incorrect frozen encoder receipt')
        sources=[receipt,cal,sub/'SECONDARY.md',code/'native_inertia.py',code/'grasp_state.py',
                 root.parent/'encoder_v1c/encoder_v1c_step6000.pt']
        name='inertia_'+mode+'_s11_quota40'+('_masked' if mask else '')
        print(seal(SimpleNamespace(root=root,model=name,seed=11,kind='learned',schedule='quota40',token='normal',
                   weights=ck,source=sources,inertia=True,mask_inertia=mask,manifests=files)),flush=True)


def pixel(root):
    root=root.absolute();proto=root/'protocol/secondary';code=root/'code'
    base=root/'inertia_models/geometry_s11.pt';m=root/'cache/manifest.json'
    manifest=json.loads(m.read_text())['splits']
    train={r['id'] for r in manifest['train']};validation={r['id'] for r in manifest['validation']}
    options=[];common=None
    for kind in ('frozen','adapted'):
        ck=root/'pixel_models'/f'geometry_{kind}_s11.pt';rec=ck.with_suffix('.json');d=json.loads(rec.read_text())
        if d['sha256']!=sha(ck) or d['warm_start_sha256']!=sha(base):
            raise ValueError('Pixel continuation integrity mismatch')
        if not set(d['train_ids'])<=train or not set(d['validation_ids'])<=validation or train&validation:
            raise ValueError('Pixel training or calibration scene leakage')
        spec=(d['train_ids'],d['validation_ids'],d['steps'],d['batch'],d['copies'],d['window'])
        if common is not None and common!=spec:raise ValueError('Pixel arms did not receive matched training inputs')
        common=spec
        sources=[m,rec,base,proto/'SECONDARY.md',code/'native_inertia.py',code/'grasp_state.py',
                 root.parent/'encoder_v1c/encoder_v1c_step6000.pt']
        if kind=='adapted':sources.extend([code/'pixel_rollout.py',ck])
        files=[proto/('pixel_'+s+'.jsonl') for s in ('test','validation','test_a','test_b','validation_a','validation_b')]
        options.append(SimpleNamespace(root=root,model='pixel_'+kind+'_s11_quota40',seed=11,kind='learned',schedule='quota40',token='normal',
                                    weights=ck,source=sources,inertia=True,mask_inertia=False,manifests=files))
    for a in options:print(seal(a),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('cohorts','fusion','pixel'));p.add_argument('root',type=Path)
    a=p.parse_args();{'cohorts':cohorts,'fusion':fusion,'pixel':pixel}[a.stage](a.root)
