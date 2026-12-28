"""Retrospective single-request, source-marginal and oracle comparisons at 200 retries."""
from pathlib import Path
import json,sys
import numpy as np
def reserve(scores,cap,rate=False):
    out=[];left=cap
    for t,x in enumerate(scores):
        k=(left>0 and (left==len(scores)-t or bool(x)));out.append(int(k));left-=k
    assert left==0
    return np.array(out)
def main(root):
    rows=[]
    for p in sorted((root/'labels/test').glob('g*.json')):
        r=json.loads(p.read_text());s=json.loads(p.with_name(p.stem+'_precommit.lock').read_text());b={v['chosen']:v['success']for v in r['branches']}
        for g in [0,1]:
            rows.append((r['group'],g,s['online_quota']['shard'],s['online_quota']['ordinal'],s['online_quota']['shard_budget'],int(b[-1][g]),int(b[g][g]),s['predictions']))
    assert len(rows)==400
    mode_keys=list(rows[0][-1]);layouts=np.array([r[0]for r in rows]);goals=np.array([r[1]for r in rows]);sh=np.array([r[2]for r in rows]);order=np.array([r[3]for r in rows]);y=np.array([[r[5],r[6]]for r in rows]);idx=np.arange(len(rows));gain=y[:,1]-y[:,0]
    block=[]
    for i in range(7):
        for g in [0,1]:
            ix=idx[(sh==i)&(goals==g)];ix=ix[np.argsort(order[ix])];block.append((ix,rows[ix[0]][4]))
    rng=np.random.default_rng(12523);resamp=rng.integers(0,10,(20000,10))
    def stat(values):
        group=np.array([values[layouts==g].mean()for g in range(10)])
        return dict(count=float(values.sum()),rate=float(values.mean()),layout_bootstrap95=np.quantile(group[resamp].mean(1),[.025,.975]).tolist(),by_layout=[float(values[layouts==g].sum())for g in range(10)])
    # The random comparator uses color-specific source-validation marginal firing
    # probability, but conditional on the fixed per-color/shard call totals every
    # subset within a block is equiprobable. No test outcome or sensor enters it.
    base=np.zeros(len(rows));oracle=np.zeros(len(rows),int)
    for ix,cap in block:
        base[ix]=y[ix,0]+gain[ix]*(cap/len(ix));oracle[ix[np.argsort(-gain[ix],kind='stable')[:cap]]]=1
    source_rates=[]
    for g in [0,1]:
        vals=[]
        for p in (root/'labels/train').glob('g*.json'):
            r=json.loads(p.read_text());b={a['chosen']:a['success']for a in r['branches']};vals.append(int(b[g][g])-int(b[-1][g])>.25)
        source_rates.append((sum(vals)+.5)/(len(vals)+1))
    random=stat(base);random['source_benefit_rate_by_goal']=source_rates;randdraw=[];globaldraw=[]
    # In a globally constrained reference where goal-specific totals may vary,
    # draws are favored according to source-only estimated benefit by color.
    odds=np.array(source_rates)[goals]/(1-np.array(source_rates)[goals])
    for j in range(4000):
        d=np.zeros(len(rows),int)
        for ix,n in block:d[rng.choice(ix,n,replace=False)]=1
        randdraw.append(int(y[idx,d].sum()))
        dd=np.zeros(len(rows),int);dd[rng.choice(idx,200,replace=False,p=odds/odds.sum())]=1;globaldraw.append(int(y[idx,dd].sum()))
    random['monte_carlo_count_95']=np.quantile(randdraw,[.025,.975]).tolist()
    native={};placed={}
    for k in mode_keys:
        d=np.zeros(len(rows),int)
        for ix,cap in block:d[ix]=reserve([rows[t][7][k]['median'][rows[t][1]]for t in ix],cap)
        assert d.sum()==200
        suc=y[idx,d];placed[k]=suc;native[k]=dict(placement=stat(suc),calls=int(d.sum()),paired_vs_random=stat(suc-base),paired_vs_quota_oracle=stat(suc-y[idx,oracle]))
    pairdiff={}
    for m in ['raw','ema','inertia','prediction','straight','guard_prediction','guard_straight','proprio']:
        for seed in ['ensemble','11','22','33']:
            pairdiff[m+'_'+seed]=stat(placed[m+'_signed_'+seed]-placed[m+'_scalar_'+seed])
    result=dict(scope='Retrospective deterministic 200/400 replay of live-sealed median decisions, independent per instructed color. Primary 100/200 commitments are separately prospectively sealed.',n=len(rows),calls=200,uniform_source_marginal_conditioned_on_cap=random,global_source_weighted_random=dict(mean=float(np.mean(globaldraw)),interval=np.quantile(globaldraw,[.025,.975]).tolist(),source_benefit_rate_by_goal=source_rates),oracle_same_blocks=stat(y[idx,oracle]),oracle_global= int(y[:,0].sum()+sum(sorted(gain,reverse=True)[:200])),readers=native,signed_minus_scalar=pairdiff)
    (root/'quota400.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
