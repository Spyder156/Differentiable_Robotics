"""Verify both native futures and the ordinary-clock transfer cohort."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def verify(root):
    s=json.loads((root/'protocol.json').read_text())
    lock=json.loads((root/'fit_lock.json').read_text());assert lock['protocol']==sha(root/'protocol.json')
    assert lock['samples']==sha(root/'fit_inputs.npz') and lock['calibration']==sha(root/'calibration.npz')
    src=[]
    for c in s['source']:
        key=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}"
        with np.load(root/'reference'/(key+'.npz')) as r:
            assert len(r['chosen'])==4
            for ix in r['chosen']:
                t=int(r['times'][ix]);wins=[];ends=[]
                for m in ['late','early']:
                    with np.load(root/'branches'/f'{key}_at{t}_{m}.npz') as z:
                        assert str(z['initial'])==str(r['states'][ix]) and len(z['action'])==int(z['end'])-t
                        wins.append(int(z['success']));ends.append(int(z['end']))
                src.append(dict(split=c['split'],case=key,time=t,wins=wins,ends=ends))
    rows=[]
    for c in s['evaluation']:
        key=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}";signature=set()
        for mode in s['modes']:
            with np.load(root/'live'/(key+'_clean_'+mode+'.npz')) as z:
                signature.add((str(z['initial']),str(z['frame']),z['plans'][0].tobytes()))
                t=np.arange(len(z['action']));cuts=z['cuts'];idx=np.searchsorted(cuts,t,side='right')-1
                assert np.array_equal(z['action'],z['plans'][idx,t-cuts[idx]])
                assert bool(z['history'][-1].all())==bool(z['success']) and len(z['history'])==len(t)+1
                assert all(sum((cuts>=i)&(cuts<i+12))==2 for i in range(0,len(t)-11,12))
                rows.append(dict(case=key,suite=c['suite'],task=c['task'],mode=mode,success=int(z['success']),
                    controls=len(t),calls=len(cuts),early=int(sum(z['choices']==2)),decisions=len(z['choices'])))
        assert len(signature)==1,key
    out={'source':{},'suites':{}}
    for split in ['train','val']:
        sub=[r for r in src if r['split']==split];out['source'][split]=dict(pairs=len(sub),success_informative=sum(r['wins'][0]!=r['wins'][1] for r in sub),duration_informative=sum(r['ends'][0]!=r['ends'][1] for r in sub))
    for suite in ['10','90']:
        sub=[r for r in rows if r['suite']==suite];methods={};pairs={}
        for m in s['modes']:
            x=[r for r in sub if r['mode']==m];methods[m]={k:sum(r[k] for r in x) for k in ['success','controls','calls','early','decisions']}
        for a in ['source_calibrated','ordinary_geometry']:
            x=[r['success'] for r in sub if r['mode']==a]
            for b in s['modes']:
                y=[r['success'] for r in sub if r['mode']==b];d=np.asarray(x)-np.asarray(y)
                bs=d[np.random.default_rng(7512).integers(len(d),size=(20000,len(d)))].mean(1)
                pairs[a+' vs '+b]=dict(wins=int((d>0).sum()),losses=int((d<0).sum()),ci95=np.quantile(bs,[.025,.975]).tolist())
        out['suites'][suite]=dict(methods=methods,paired=pairs)
    (root/'results.json').write_text(json.dumps(out,indent=2))
    with (root/'trials.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return out


def manifest(root,check=False):
    p=root/'remote_evidence.json'
    files=sorted(f for d in ['reference','branches','live','models'] for f in (root/d).rglob('*') if f.is_file())
    files+= [root/f for f in ['protocol.json','fit_inputs.npz','calibration.npz','source_outcomes.json','fit_lock.json','native_complete.json']]
    assert len(list((root/'live').glob('*.npz')))==120 and len(list((root/'branches').glob('*.npz')))==96
    table={str(f.relative_to(root)):sha(f) for f in files}
    if check:assert json.loads(p.read_text())==table
    else:p.write_text(json.dumps(table,indent=2))
    return len(table)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[2]);print(verify(root)['source']);print(manifest(root,sys.argv[1]=='verify'))
