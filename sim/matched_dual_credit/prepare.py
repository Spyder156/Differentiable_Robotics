"""Join checked physical forks into actor-free, source-only training examples."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import write,sha

SENSORS=('front','wrist','q','prev','language','plan','age')
SIGNALS=('physics','front_hash','wrist_hash','q_hash')


def summarize(root,capacity,output=None):
    protocol=root/'protocol.json';spec=json.loads(protocol.read_text());digest=sha(protocol)
    pairs=[];examples=[];roster=spec['rows'];present=set()
    for r in roster:
        if all((root/'branches'/(r['id']+'_'+arm+'.npz')).is_file() for arm in ('now','wait')):present.add(r['id'])
    complete_waves=[wave for wave in range(1,6) if all(r['id'] in present for r in roster if r['wave']<=wave)]
    selected=[r for r in roster if r['id'] in present and (r['wave']<=min(capacity,max(complete_waves)) if complete_waves else r['wave']==1)]
    assert selected
    for r in selected:
        paths=[root/'branches'/(r['id']+'_'+a+'.npz') for a in ('now','wait')]
        with np.load(paths[0]) as a,np.load(paths[1]) as b:
            assert str(a['arm'])=='now' and str(b['arm'])=='wait'
            assert all(str(x['id'])==r['id'] and str(x['protocol'])==digest for x in (a,b))
            assert str(a['actor'])==str(b['actor'])
            fork=int(a['fork']);other=int(b['fork']);prefix=min(int(a['steps']),int(b['steps'])) if min(fork,other)<0 else min(fork,other)
            diff={k:int(np.count_nonzero(a[k][:prefix+1]!=b[k][:prefix+1])) for k in SIGNALS}
            diff['commands']=int(np.any(a['a'][:prefix]!=b['a'][:prefix],axis=1).sum())
            exact=fork==other and not any(diff.values())
            if fork>=0 and fork==other:
                if any(not np.array_equal(a[k],b[k]) for k in SENSORS):exact=False
                for arm,data in [('now',a),('wait',b)]:
                    n=int(data['steps']);active=data['launch'];action=data['a'];plans=data['proposal']
                    index=np.searchsorted(active,np.arange(n),side='right')-1
                    assert np.array_equal(action,plans[index,np.arange(n)-active[index]])
                    for tick in range(0,n,20):
                        block=active[(active>=tick)&(active<tick+20)]-tick
                        if tick==fork-fork%20 or 'behavior' not in data or str(data['behavior'])=='fixed':
                            expected=fork%20 if tick==fork-fork%20 and arm=='now' else 15 if tick==fork-fork%20 else 10
                            assert np.array_equal(block,np.asarray([k for k in [0,expected] if k<n-tick]))
                        else:
                            assert block[0]==0 and len(block)<=2 and (len(block)==1 or 5<=block[1]<=15)
                            if n-tick>=16: assert len(block)==2
            row=dict(**r,fork=fork,wait_fork=other,exact=bool(exact),pre_fork=prefix,differences=diff,
                     actor=str(a['actor']),cause=str(a['cause']),goals=[int(a['goal']),int(b['goal'])],calls=[len(a['launch']),len(b['launch'])],
                     steps=[int(a['steps']),int(b['steps'])],hashes=[sha(p) for p in paths])
            pairs.append(row)
            if exact and fork>=0:examples.append({**{k:a[k].copy() for k in SENSORS},'id':r['id'],'fit':r['split']=='fit','goals':row['goals']})
    summary={s:dict(total=sum(r['split']==s for r in pairs),eligible=sum(e['fit']==(s=='fit') for e in examples),
        gains=sum(r['goals']==[1,0] for r in pairs if r['split']==s),losses=sum(r['goals']==[0,1] for r in pairs if r['split']==s),
        successes=[sum(r['goals'][j] for r in pairs if r['split']==s) for j in (0,1)]) for s in ('fit','validation')}
    out=dict(protocol=digest,complete_waves=complete_waves,selected_source_rows=len(selected),strict_eligible=len(examples),source_summary=summary,rows=pairs)
    if output:
        output.mkdir(parents=True,exist_ok=True)
        write(output/'source.json',out,True)
        d={k:np.stack([e[k] for e in examples]) for k in examples[0]}
        with (output/'source.npz').open('wb') as f:np.savez_compressed(f,**d)
    print(summary,flush=True);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--waves',type=int,default=5);p.add_argument('--output',type=Path);a=p.parse_args();summarize(a.root,a.waves,a.output)
