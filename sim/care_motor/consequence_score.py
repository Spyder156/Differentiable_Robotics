"""Score the hard frozen live selector and all physical controls at matched launch cadence."""
import json,sys
from pathlib import Path
import numpy as np
from score import sha
from consequence_gate import Gate

def score(folder,split):
    gates={kind:Gate.load(folder,kind) for kind in ('plan','context')};rows=[]
    for path in sorted((folder/split).glob('*/*_0.npz')):
        prefix=path.name[:-len('0.npz')];arms={};initials=[];digests=[]
        for role in ('0','1','context','plan'):
            f=path.with_name(prefix+role+'.npz')
            with np.load(f) as z:
                c=json.loads(str(z['case']));seq=z['actions'];t=np.arange(len(seq));pred=z['issued'];starts=z['starts'];s=int(z['seed'])
                assert np.array_equal(starts,t[::8]) and np.array_equal(seq,pred[t//8,t%8])
                if 'decision_values' in z:
                    ds=z['decision_values'].tolist();times=z['decision_ticks'];xs=z['decision_features']
                else: # Original documented single-opportunity schema.
                    ds=[float(z['selected'])] if z['reached'] else [];times=[int(z['pivot'])] if ds else [];xs=[z['features']] if ds else []
                if role in gates:
                    assert all(gates[role].decide(x)==u for x,u in zip(xs,ds))
                for tick,mix in zip(starts,z['alpha']):
                    eligible=[i for i,k in enumerate(times) if 0<=tick-k<48]
                    assert mix==(ds[eligible[-1]] if eligible else 0.)
                initials.append(z['initial'].tolist())
                digests.append((str(z['command_sha']),str(z['prefix_sha']),str(z['decision_fingerprint'])))
                arms[role]=dict(goal=int(z['goal']),selected=ds,calls=len(starts),ticks=len(t),applied_plans=int((z['alpha']>0).sum()),sha=sha(f))
        assert all(a==initials[0] for a in initials)
        rows.append(dict(seed=s,suite=c['suite'],task=c['task'],init=c['init'],pivot_prefix_exact=len(set(digests))==1,arms=arms))
    assert len(rows)==(120 if split=='test' else 48)
    result={}
    for name in ('familiar','held'):
        rr=[r for r in rows if (r['suite']=='10')==(name=='held')];aa={}
        for role in arms:
            diff=[r['arms'][role]['goal']-r['arms']['0']['goal'] for r in rr]
            tasks=sorted({(r['suite'],r['task']) for r in rr});per=np.array([np.mean([d for r,d in zip(rr,diff) if (r['suite'],r['task'])==k]) for k in tasks])
            sample=np.random.default_rng(8273).choice(per,(10000,len(per)),replace=True).mean(1)
            selections=[a for r in rr for a in r['arms'][role]['selected']]
            aa[role]=dict(goals=sum(r['arms'][role]['goal'] for r in rr),n=len(rr),gains=diff.count(1),losses=diff.count(-1),p95=np.quantile(sample,[.025,.975]).tolist(),
                          opportunities=len(selections),strengths={str(v):selections.count(v) for v in (0.,.5,1.)},paid=sum(r['arms'][role]['calls'] for r in rr))
        result[name]=aa
    out=folder/f'{split}_scores.json';out.write_text(json.dumps(dict(rows=rows,outcomes=result,strict_pivot=sum(r['pivot_prefix_exact'] for r in rows)),indent=2))
    (folder/f'{split}_verified.json').write_text(json.dumps(dict(rows=len(rows),episodes=len(rows)*4,sha=sha(out)))+'\n')
if __name__=='__main__':score(Path(sys.argv[1]),sys.argv[2])
