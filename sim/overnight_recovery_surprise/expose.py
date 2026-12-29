"""Publish only causal sensors. Compare early inputs against their previously captured true clean sibling."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
from register import sha,put
def expose(r):
    matched={};cases=[json.loads(s) for s in (r/'cases.jsonl').read_text().splitlines()]
    for split in ('cal','test'):
        group=[v for v in cases if v['split']==split];b=r/split;good={};checks={}
        for row in group:
            k=row['id'];p=b/'receipts'/(k+'.json')
            if not p.exists():continue
            rec=json.loads(p.read_text());pair={}
            for stage in ('early','late'):
                f=b/stage/(k+'.npz')
                if not f.is_file():break
                h=sha(f);assert h==rec['phases'][stage]['sha'];pair[stage]=h;dest=r/stage/'exposed'/f.name;dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists():os.link(f,dest)
                with np.load(f) as z:
                    assert set(z.files)=={'rgb','wrist','q','prev','ticks','instruction','id','decision'}
                    assert int(z['decision'])==row[stage+'_decision'] and z['rgb'].shape==z['wrist'].shape==(20,128,128,3)
                    assert np.array_equal(z['ticks'],np.arange(rec['phases'][stage]['last']-19,rec['phases'][stage]['last']+1))
                    if stage=='early':
                        with np.load(r.parent/'recovery_early/exposed'/(row['group']+'_nominal.npz')) as nom:checks[k]={v:np.array_equal(z[v],nom[v]) for v in ('rgb','wrist','q','prev','ticks','instruction','decision')}
            if len(pair)==2:good[k]=pair
        if good:put(b/'verified_sensor_queue.json',good)
        if len(good)==len(group) and not(b/'prefix_verified.json').is_file():
            put(b/'prefix_verified.json',dict(rows=len(group),sha256=good,exact_clean_siblings=sum(all(x.values()) for x in checks.values()),mismatches={k:v for k,v in checks.items() if not all(v.values())},protocol=sha(r/'protocol.json')))
if __name__=='__main__':expose(Path(sys.argv[1]))
