"""Audit the actual one-query controller, physical outcomes and out-of-fit action cost."""
from pathlib import Path
import importlib.util,json,sys
import numpy as np
def load(root):
    s=importlib.util.spec_from_file_location('continuity_base',root/'code/score.py');m=importlib.util.module_from_spec(s);sys.path.insert(0,str(root/'code'));s.loader.exec_module(m);return m
def summarize(root):
    m=load(root);from protocol import save,checksum
    u=root/'utility';d=json.loads((u/'protocol.json').read_text());modes=d['conditions'];rows=[];fail=[];receipt={};fits={};components={}
    for seed in (11,22):
        with np.load(u/f'costs_{seed}.npz')as z:
            X=z['native_cost'];idx=z['idx'];split=z['partition'];assert len(X)==len(split)==len(idx);audit=X[split==2];cal=X[split==1]
            arm=z['arm'][split==2];grip=z['gripper_error'][split==2]
            np.testing.assert_allclose(audit,(6*arm+2*grip)/7,atol=1e-7,rtol=1e-6)
        for name in ('sensor','visual'):
            f=u/'models'/f'{name}_{seed}.json';s=json.loads(f.read_text());assert s['cost_table']==checksum(u/f'costs_{seed}.npz') and s['weights']==checksum(f.with_suffix('.pt'));assert s['protocol']==checksum(u/'protocol.json')
            with np.load(u/'models'/f'{name}_{seed}_held.npz')as q:
                assert np.array_equal(q['audit_rows'],np.flatnonzero(split==2));ch=q['audit_choice'];ac=audit[np.arange(len(ch)),ch]
                assert abs(float(ac.mean())-s['audit']['cost'])<1e-7;assert s['best_constant_index']==int(np.argmin(cal.mean(0)))
            fits[f'{name}_{seed}']=s
            if name=='sensor':
                ids=np.arange(len(audit));rule_choices={'constant':np.full(len(ids),s['best_constant_index']),'causal_utility':ch,'hindsight':audit.argmin(1)}
                parts={'query_windows':len(ids),'gripper_slots':10*len(ids),'queries_with_gripper_error_change':int((np.ptp(grip,axis=1)>0).sum())}
                for rule,choice in rule_choices.items():
                    parts[rule]=dict(arm_mae=float(arm[ids,choice].mean()),gripper_errors=int(round(10*float(grip[ids,choice].sum()))))
                components[str(seed)]=parts
    for c in d['cases']:
        k=m.key(c);start=None;ref=None;rec=dict(**c,conditions={});saved={}
        for mode in modes:
            p=u/'native'/(k+'_'+mode+'.npz');receipt[p.stem]=checksum(p)
            with np.load(p)as b:
                assert b['protocol']==checksum(u/'protocol.json');controls=len(b['a']);queries=b['queries'];assert np.array_equal(queries,np.arange(0,controls,10))and controls==int(b['steps'])
                if start is None:start=b['start'].tolist()
                assert b['start'].tolist()==start
                if mode=='ema_reference':ref=(b['a'][:10],b['q'][:11],b['img'][:11])
                if mode not in ('raw_reference','ema_reference')and not all(np.array_equal(prev,cur)for prev,cur in zip(ref,(b['a'][:10],b['q'][:11],b['img'][:11]))):fail.append((k,mode))
                if mode.startswith('utility_'):
                    s=fits[f"{mode.split('_')[1]}_{c['seed']}"];assert b['weight']==s['weights'] and np.array_equal(b['choice'],np.argmin(b['estimated'],1))
                ch=b['choice'];g=b['gain'];assert np.all((g>=0)&(g<=1));touch=b['touch'];qtouch=touch[queries]
                rec['conditions'][mode]=dict(success=int(b['success']),steps=controls,calls=len(queries),gain=float(g.mean()),gain_on_touch=m.finite_mean(g[qtouch]),gain_away=m.finite_mean(g[~qtouch]),gain_temporal_std=float(g.std()),positive_query_fraction=float((g>.001).mean()),query_count_above_half=int((g>.5).sum()),choice_counts=[int((ch==i).sum())for i in range(6)],actual_touch=bool(touch.any()),any_bilateral=bool((b['left']&b['right']).any()),lift25=bool(np.max(b['height'])>=.025),first_close=int(np.flatnonzero(b['a'][:,6]>0)[0])if np.any(b['a'][:,6]>0)else -1)
                saved[mode]=(b['a'],b['q'],b['img'])
        rec['identical_sensor_and_constant_trace']=all(np.array_equal(a,b)for a,b in zip(saved['utility_sensor'],saved['source_best']))
        rows.append(rec)
    assert len(receipt)==252;stats={};paired={}
    for tag,seed in [('primary',11),('replication',22),('all',None)]:
        rr=[r for r in rows if seed is None or r['seed']==seed];stats[tag]={};paired[tag]={}
        for arm in modes:stats[tag][arm]={n:m.stats(rr,[r['conditions'][arm][n]for r in rr])for n in ('success','steps','calls','gain','gain_temporal_std','positive_query_fraction','actual_touch','any_bilateral','lift25')}
        for a,b in [('utility_sensor','source_best'),('utility_sensor','ema_reference'),('utility_sensor','frequency'),('utility_sensor','utility_visual'),('utility_sensor','continuous'),('utility_sensor','raw_reference'),('utility_visual','source_best'),('frequency','source_best')]:
            vals=[r['conditions'][a]['success']-r['conditions'][b]['success']for r in rr];paired[tag][a+' minus '+b]=dict(change=m.stats(rr,vals),wins=vals.count(1),losses=vals.count(-1),ties=vals.count(0))
    save(u/'rows.json',rows);save(u/'scores.json',dict(source_action_components=components,touch_and_lift_scope='All recorded pre-action observations; the final post-action touch and object height were not recorded in this panel.',rollouts=len(receipt),native_control_ticks=sum(v['steps']for r in rows for v in r['conditions'].values()),native_queries=sum(v['calls']for r in rows for v in r['conditions'].values()),first_plan_checks=len(rows)*5,first_plan_mismatches=fail,full_sensor_paths_equal_constant=sum(r['identical_sensor_and_constant_trace']for r in rows),tables=stats,paired=paired,fits=fits,files=receipt))
if __name__=='__main__':summarize(Path(sys.argv[1]))
