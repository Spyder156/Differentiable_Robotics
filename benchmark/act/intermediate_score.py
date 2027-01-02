"""Independent same-weight intermediate ACT timing verification on the exact paired 80 cases."""
from collections import defaultdict
import csv,numpy as np
from score import DEFAULT,read,sha,save
def verify(root):
    dest=root/'intermediate_timing';cases=read(root/'registry/held.json')['cases'];lock=read(dest/'weight_lock.json')
    assert lock['checkpoint']==sha(root/'models/geometry_return_10000.pt') and lock['protocol']==sha(dest/'protocol.json')
    rows=[];diff=defaultdict(list);opens=[0,0];steps=[0,0]
    for c in cases:
        cid=c['id'];ps=[root/'runs/held/geometry_return/10000'/(cid+'.npz'),dest/'runs'/(cid+'.npz')]
        js=[read(p.with_suffix('.json')) for p in ps]
        assert all(x['checkpoint_sha256']==lock['checkpoint'] and x['success']==int(all(x['goals'])) for x in js)
        assert all(sha(p)==x['raw_sha256'] for p,x in zip(ps,js))
        assert len({(x['initial_sha256'],x['sensors_sha256']) for x in js})==1
        with np.load(ps[0]) as a,np.load(ps[1]) as b:
            assert np.array_equal(b['launch'],np.arange(0,len(b['action']),10))
            n=min(len(a['action']),len(b['action']));different=np.flatnonzero(a['renew'][:n]!=b['renew'][:n]);k=int(different[0]) if len(different) else n
            err=float(np.abs(a['action'][:k]-b['action'][:k]).max(initial=0));qerr=float(np.abs(a['realq'][:k]-b['realq'][:k]).max(initial=0))
        delta=js[0]['success']-js[1]['success'];diff[cid.rsplit('_i',1)[0]].append(delta)
        for j in (0,1):opens[j]+=js[j]['plans'];steps[j]+=js[j]['controls']
        rows.append(dict(case_id=cid,adaptive=js[0]['success'],fixed10=js[1]['success'],delta=delta,first_different_schedule_tick=int(different[0]) if len(different) else None,common_controls=k,
                         prefix_action_max=err,prefix_proprio_max=qerr,initial_sha256=js[0]['initial_sha256'],adaptive_sha=js[0]['raw_sha256'],fixed_sha=js[1]['raw_sha256']))
    assert len(rows)==80 and len(diff)==40
    ds=[np.mean(v) for v in diff.values()];ci=100*np.quantile(np.random.default_rng(400).choice(ds,(10000,40)).mean(1),[.025,.975])
    with (dest/'paired.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(dest/'scores.json',dict(held=80,adaptive=sum(x['adaptive'] for x in rows),fixed10=sum(x['fixed10'] for x in rows),wins=sum(x['delta']>0 for x in rows),losses=sum(x['delta']<0 for x in rows),adaptive_minus_fixed_pp=100*float(np.mean(ds)),task_bootstrap95_pp=ci.tolist(),
                                 adaptive_fixed_calls_per100=(100*np.array(opens)/steps).tolist(),exact_command_and_physics_prefixes=sum(x['prefix_action_max']==0 and x['prefix_proprio_max']==0 for x in rows)))
    save(dest/'verified.json',dict(held=80,checkpoint=lock['checkpoint'],protocol=lock['protocol'],scores_sha=sha(dest/'scores.json'),case_table_sha=sha(dest/'paired.csv')))
if __name__=='__main__':verify(DEFAULT)
