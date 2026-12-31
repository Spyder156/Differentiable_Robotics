"""Grade the prespecified task-level contrasts, raw native episodes and source parameter parity."""
from collections import defaultdict
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ARMS=('parent','continue','one','two')
SUITES=('spatial','object','goal','10')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    fits=root/'fits';lock=json.loads((fits/'weights_lock.json').read_text())
    assert all(digest(fits/name)==d for name,d in lock.items())
    for seed in (11,22,33):
        vals=[json.loads((fits/f'{k}_{seed}.json').read_text()) for k in ARMS[1:]]
        assert len({v['draw'] for v in vals})==len({v['parent'] for v in vals})==1
        assert all(v['source_validation']['0']['stock_plan_maxdiff']<1e-5 for v in vals)
    rows={};hashes={};issues=[]
    for s in SUITES:
        for t in ((0,3,6,9) if s=='10' else (0,4,6,9)):
            for init in (22,44):
                for seed in (11,22,33):
                    key=(s,t,init,seed)
                    for arm in ARMS+(('two1','twoerase') if seed==11 and init==22 else ()):
                        case=f'{s}_t{t:02d}_i{init:02d}';path=root/'native'/str(seed)/f'{case}_{arm}_at8.npz'
                        if not path.exists():issues.append(str(path.relative_to(root)));continue
                        with np.load(path,allow_pickle=False) as z:
                            count=int(z['steps']);success=bool(z['success']);actions=z['a'];plan=z['plans'];c=z['start']
                            assert count==len(actions) and np.array_equal(np.arange(0,count,8),c)
                            assert np.allclose(actions,plan[np.arange(count)//8,np.arange(count)%8],rtol=0,atol=0)
                            fingerprint=tuple(z['initial'].tolist())
                        rows.setdefault(key,{})[arm]=(success,count,len(c),fingerprint)
                        hashes[str(path.relative_to(root))]=digest(path)
    assert not issues,(len(issues),issues[:3]);assert len(rows)==96
    grouped={}
    scopes={'adaptation_source':lambda s,t:s!='10' and t in (0,4),'adaptation_excluded':lambda s,t:s!='10' and t in (6,9),'long_motor_excluded':lambda s,t:s=='10','all':lambda s,t:True}
    for exposure,ok in scopes.items():
        selected={k:r for k,r in rows.items() if ok(k[0],k[1])}
        grouped[exposure]={}
        for name,ref in (('continue','parent'),('one','continue'),('two','continue'),('two','one'),('two1','two'),('twoerase','two')):
            avail=[(k,r) for k,r in selected.items() if name in r and ref in r];diff=defaultdict(list)
            gain=loss=match=0; totals=np.zeros(2,int);calls=np.zeros(2,int);ticks=np.zeros(2,int)
            for (s,t,i,seed),r in avail:
                a,b=r[name],r[ref];match+=a[3]==b[3];d=int(a[0])-int(b[0]);diff[s,t].append(d);gain+=d>0;loss+=d<0
                totals+=[a[0],b[0]];calls+=[a[2],b[2]];ticks+=[a[1],b[1]]
            assert match==len(avail)
            x=np.array([np.mean(z) for z in diff.values()]);boot=np.random.default_rng(42501).choice(x,(12000,len(x))).mean(1)
            grouped[exposure][name+'_vs_'+ref]=dict(goals=totals.tolist(),n=len(avail),gain=gain,loss=loss,
                    task_pairs=len(x),start_fingerprint_match=match,paid_calls=calls.tolist(),ticks=ticks.tolist(),
                    difference=float(x.mean()),interval=np.quantile(boot,[.025,.975]).tolist())
    outfile=root/'native_scores.json';tmp=outfile.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(count=len(hashes),shared_task_start_seed_units=len(rows),task_strata=grouped,raw_sha256=hashes),indent=2)+'\n');tmp.replace(outfile)
    print('NATIVE VERIFIED',len(hashes),grouped['all'])

if __name__=='__main__':main()
