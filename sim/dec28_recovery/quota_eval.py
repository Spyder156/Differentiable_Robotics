"""Every individual request decided online with the same exact total retry budget."""
from pathlib import Path
import json,sys
import numpy as np
def compute(root):
    folder=root/'labels/test';items=[]
    for p in sorted(folder.glob('g*.json')):
        r=json.loads(p.read_text());seal=json.loads(p.with_name(p.stem+'_precommit.lock').read_text());z=seal['online_quota'];g=z['goal'];b={v['chosen']:v['success']for v in r['branches']}
        assert g==r['online']['goal'] and r['digest']==seal['digest']
        items.append((r['group'],r['condition']+'_'+r['disturbance'],z,np.array([b[-1][g],b[g][g]],int)))
    assert len(items)==200
    for shard in range(7):
        v=sorted([z for _,_,z,_ in items if z['shard']==shard],key=lambda z:z['ordinal']);assert [z['ordinal']for z in v]==list(range(len(v)))
        assert all(sum(z['decision'][k]for z in v)==v[0]['shard_budget']for k in v[0]['decision'])
    group=np.asarray([a[0]for a in items]);y=np.stack([a[3]for a in items]);idx=np.arange(len(items));models={};placed={}
    for k in items[0][2]['decision']:
        dec=np.array([int(r[2]['decision'][k]) for r in items]);succ=y[idx,dec];assert dec.sum()==100
        placed[k]=succ;models[k]=dict(success=int(succ.sum()),calls=int(dec.sum()),by_layout=[[int(succ[group==g].sum()),int(dec[group==g].sum())]for g in range(10)])
    rng=np.random.default_rng(83);sample=rng.integers(0,10,(10000,10));diff={}
    for k in ['raw','ema','inertia','prediction','straight','guard_prediction','guard_straight','proprio']:
        for seed in ['11','22','33','ensemble']:
            a=placed[k+'_signed_'+seed];b=placed[k+'_scalar_'+seed];per=np.array([(a[group==g]-b[group==g]).mean()for g in range(10)])
            diff[k+'_'+seed]=dict(placement_delta=int(a.sum()-b.sum()),cluster_ci=np.quantile(per[sample].mean(1),[.025,.975]).tolist())
    g=y[:,1]-y[:,0]
    out=dict(n=len(items),single_goal_requests=True,scope='all policies committed on the live prefix, before first physical action; replay endpoints from matched native trials',calls=100,continue_success=int(y[:,0].sum()),retry_success=int(y[:,1].sum()),oracle_same_calls=int(y[:,0].sum()+sum(sorted(g,reverse=True)[:100])),random_expected=float(y[:,0].sum()+g.mean()*100),models=models,signed_minus_scalar=diff)
    (root/'online_budget.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':compute(Path(sys.argv[1]))
