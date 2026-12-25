"""Register outcome-blind selection and assemble complete initialization waves for exact-prefix replication."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'paper'))
from transfer_evidence import common_prefix,trace


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path,data):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def register(study):
    root=study/'shared_prefix';root.mkdir(exist_ok=True);code=root/'code';code.mkdir(exist_ok=True)
    for p in [Path(__file__),Path(__file__).with_name('shared_prefix.py'),REPO/'encoder/foundation_clock/fit.py',REPO/'encoder/foundation_clock/native.py']:
        shutil.copyfile(p,code/p.name)
    source=study/'foundation_clock/heads';heads=root/'heads';heads.mkdir(exist_ok=True)
    for p in [source/'lock.json',*source.glob('*.pt')]:shutil.copyfile(p,heads/p.name)
    languages={}
    for group in ('unseen_instructions','full_transfer'):
        p=study/group/'new_language.npz';shutil.copyfile(p,root/(group+'.npz'));languages[group]=sha(p)
    spec=dict(selection='For each pair of geometry versus direct or fixed eight in every complete 72-instruction initialization wave, select all cases with any unequal applied motor command before the earlier of the first different query time and a terminal endpoint. For every flagged case add one distinct exact-prefix control with the same comparator on the same worker, preferring the same physical scene. Hash-sort controls using the registered identifiers. Selection uses no successes. Waves are independent and retain all starts. Re-execute both arms with common real sensor frames and motor queries until their first actual schedule divergence, verify the physical fork, then allow independent feedback. Preserve and report the original comparison.',
        population=[17,36],groups=['unseen_instructions','full_transfer'],language=languages,
        cnn='The original source-frozen visual, inverse-temperature, thresholds and motor weights are unchanged.',
        code={p.name:sha(p) for p in code.glob('*.py')},heads=sha(heads/'lock.json'))
    dest=root/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=spec:raise ValueError('Prefix replication registration changed')
    save(dest,spec)
    return root


def select(study):
    root=study/'shared_prefix';proto=json.loads((root/'protocol.json').read_text())
    wave_file=study/'full_transfer/combined.json'
    if not wave_file.exists():return
    combined=json.loads(wave_file.read_text());selected=[];receipt=[]
    for i in combined['starts']:
        candidates=[]
        for group in proto['groups']:
            g=study/group;panel=json.loads((g/'protocol.json').read_text())
            for row in panel['instructions']:
                t=row['task'];base=f't{t:02d}_i{i:02d}_'
                geom=g/'native'/(base+'geometry.npz')
                for m in ('free','fixed8'):
                    other=g/'native'/(base+m+'.npz')
                    checks=common_prefix(geom,other)
                    candidates.append(dict(task=t,init=i,control=m,worker=group,scene=row['scene'],checks=checks))
        flagged=[r for r in candidates if not r['checks']['exact_actions']]
        clean=[r for r in candidates if r['checks']['exact_actions']]
        controls=[]
        for x in flagged:
            pool=[r for r in clean if r['worker']==x['worker'] and r['control']==x['control']]
            fingerprint=lambda r:hashlib.sha256(f'{x["task"]}/{r["task"]}/{i}/{x["control"]}/251225'.encode()).hexdigest()
            if not pool:continue
            chosen=min(pool,key=lambda r:(r['scene']!=x['scene'],fingerprint(r)))
            clean.remove(chosen);controls.append(chosen)
        for category,items in [('flagged',flagged),('control',controls)]:
            for x in items:
                p=study/x['worker']/'native'/f't{x["task"]:02d}_i{x["init"]:02d}_geometry.npz'
                v=trace(p,'geometry')
                selected.append(dict(**x,category=category,**{k:v[k] for k in ('reset','observation','first_plan')}))
        receipt.append(dict(init=i,comparisons=len(candidates),flagged=len(flagged),controls=len(controls)))
    doc=dict(waves=receipt,protocol=sha(root/'protocol.json'),rows=selected)
    save(root/'selection.json',doc)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('mode',choices=['register','select'])
    a=p.parse_args();(register if a.mode=='register' else select)(a.study)
