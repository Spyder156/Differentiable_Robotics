"""Paired physical endpoints, identical-prefix audits, and realized exposure to restored frames."""
from pathlib import Path
from collections import defaultdict
import json,sys
import numpy as np
from protocol import FILTERS,MOTORS,checksum,save

def key(c):return f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_s{c['seed']}"
def finite_mean(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)];return float(a.mean())if len(a)else None
def stats(rows,v):
    if not len(v):return None
    clusters=defaultdict(lambda:defaultdict(list))
    for r,x in zip(rows,v):clusters[r['suite'],r['task']][r['init']].append(float(x))
    task=np.array([np.mean([np.mean(z)for z in by_init.values()])for by_init in clusters.values()])
    boot=np.random.default_rng(441693).choice(task,size=(10000,len(task))).mean(1)
    return dict(mean=float(task.mean()),sum=float(np.sum(v)),n=len(v),tasks=len(task),task95=np.quantile(boot,[.025,.975]).tolist())
def inspect(d):
    pulse=d['pulse'];T=int(d['steps']);assert len(pulse)==len(d['a'])==T
    calls=np.arange(0,T,10);w=np.array([pulse[max(0,t-5):t+1].sum()for t in calls])
    touch=d['touch'].astype(bool);bil=d['left']&d['right'];a=d['a'];h=np.r_[d['height'],float(d['terminal_height'])]
    ev=np.flatnonzero(touch);t=int(d['touch_at']);assert t==(int(ev[0])if len(ev)else -1)
    if t>=0:
        local=slice(t,min(T,t+10));pre=slice(max(0,t-10),t)
        be=finite_mean(d['residual'][pre]);af=finite_mean(d['residual'][local])
    else:be=af=None
    touched_names={n for s in d['contact_names']for n in s.split('|')if n}
    return dict(success=int(d['success']),steps=T,calls=len(calls),close_at=int(d['close_at']),touch_at=t,any_touch=bool(touch.any() or d['terminal_touch']),any_bilateral=bool(bil.any()),bilateral_ticks=int(bil.sum()),close_ticks=int((a[:,6]>0).sum()),max_rise_mm=float(h.max()*1000),lift25=bool(h.max()>=.025),touched_table=any('table' in n for n in touched_names),touched_geometry=sorted(touched_names),first_touched_geometry=sorted(str(d['contact_names'][t]).split('|'))if t>=0 else [],pulse_frames=int(pulse.sum()),queries_any=int((w>0).sum()),queries_six=int((w==6).sum()),restored_observations_in_query_histories=int(w.sum()),query_ticks=calls[w>0].tolist(),relative_feature_displacement=finite_mean(d['residual']),visual_speed=finite_mean(d['speed']),visual_turn_degrees=finite_mean(d['turn']),at_touch_residual=af,pre_touch_residual=be)
def paired_audit(base,arm,cond,case):
    # Until the first changed observation can enter an actual ten-tick query, both worlds must share all commands and observations.
    pulse=arm['pulse'];x=inspect(arm);T0,T1=len(base['a']),len(arm['a']);event='touch_at'if cond.startswith('touch')else 'close_at';a=int(arm[event]);b=int(base[event]);begin=a+(20 if cond.endswith('late')else 0);expected=np.array([a>=0 and begin<=t<begin+16 for t in range(T1)])
    assert np.array_equal(pulse,expected)
    upto=x['query_ticks'][0]if x['query_ticks']else min(T0,T1);common=min(T0,T1);N=min(upto,common)
    state_end=min(N+1,common)
    same_cmd=np.array_equal(base['a'][:N],arm['a'][:N]);same_state=np.array_equal(base['q'][:state_end],arm['q'][:state_end]);same_rgb=np.array_equal(base['img'][:state_end],arm['img'][:state_end])
    same_root=base['start'].tolist()==arm['start'].tolist()
    if not x['query_ticks']:
        same_all=T0==T1 and same_cmd and np.array_equal(base['end_q'],arm['end_q']) and str(base['end'])==str(arm['end'])
    else:same_all=None
    changed=np.flatnonzero(np.any(base['a'][:common]!=arm['a'][:common],axis=1));j=x['query_ticks'][0]if x['query_ticks']else None
    support=0 if j is None else max(0,min(10,common-j))
    commands=arm['a'][j:j+support]-base['a'][j:j+support]if support else None
    return dict(first_changed_query_support=support,first_changed_query_translation_mae=float(np.abs(commands[:,:3]).mean())if support else None,first_changed_query_wrist_mae=float(np.abs(commands[:,3:6]).mean())if support else None,first_changed_query_gripper_disagreements=int(np.count_nonzero(commands[:,6]))if support else None,case=case,condition=cond,event_identical=a==b,earliest_possible_plan_change=j,first_applied_change=int(changed[0])if len(changed)else None,first_eligible_plan_command_l2=float(np.linalg.norm(base['a'][j]-arm['a'][j]))if j is not None and j<common else None,identical_start=same_root,identical_commands_to_first_opportunity=same_cmd,identical_state_to_first_opportunity=same_state,identical_camera_to_first_opportunity=same_rgb,conserved_prefix_controls=N,unexposed_endpoint_identical=same_all)
def score(root):
    d=json.loads((root/'design.json').read_text());rows=[];aud=[];receipts={};errors=[]
    for c in d['cases']:
        tag=key(c);row=dict(**c,conditions={});reference=None
        for m in MOTORS:
            native={}
            for con in FILTERS:
                label=tag+'_'+m+'_'+con;p=root/'native'/(label+'.npz')
                with np.load(p)as f:
                    assert str(f['design'])==checksum(root/'design.json') and int(f['seed'])==c['seed']
                    keep=['pulse','steps','success','a','q','img','qhash','start','end','end_q','touch','left','right','height','terminal_height','terminal_touch','touch_at','close_at','contact_names','residual','speed','turn']
                    native[con]={k:f[k]for k in keep}
                v=native[con];rr=inspect(v);assert np.isfinite(v['a']).all() and np.all(np.isin(v['a'][:,6],[-1,1]))
                if reference is None:reference=v['start'].tolist()
                assert v['start'].tolist()==reference
                receipts[label]=checksum(p);row['conditions'][m+'_'+con]=rr
            for con in ('close','close_late','touch','touch_late'):
                a=paired_audit(native['ema'],native[con],con,tag);a['motor']=m;aud.append(a)
                if not all(a[k]for k in ('event_identical','identical_start','identical_commands_to_first_opportunity','identical_state_to_first_opportunity','identical_camera_to_first_opportunity'))or a['unexposed_endpoint_identical']is False:errors.append(a)
        rows.append(row)
    tables={};paired={};training={};pairs=[('ema','raw'),('delay3','raw'),('ema','delay3'),('close','ema'),('touch','ema'),('touch','touch_late'),('close','close_late'),('touch','close')]
    for scope,se in [('primary',11),('replication',22),('all',None)]:
        sel=[r for r in rows if se is None or r['seed']==se];tables[scope]={};paired[scope]={};training[scope]={}
        for m in MOTORS:
            for con in FILTERS:
                n=m+'_'+con;rr=[r['conditions'][n]for r in sel]
                tables[scope][n]={k:stats(sel,[v[k]for v in rr])for k in ('success','steps','calls','any_touch','any_bilateral','lift25','pulse_frames','queries_any','queries_six','restored_observations_in_query_histories','visual_speed','visual_turn_degrees')}
            for a,b in pairs:
                for subgroup in (['all','eligible','equal_exposure']if a in ('close','touch') and b in ('touch_late','close_late')else ['all']):
                    ss=[r for r in sel if subgroup=='all' or (r['conditions'][m+'_'+a]['queries_any']>0 if subgroup=='eligible' else all(r['conditions'][m+'_'+a][k]==r['conditions'][m+'_'+b][k]for k in ('pulse_frames','queries_any','queries_six','restored_observations_in_query_histories')) and r['conditions'][m+'_'+a]['queries_any']>0)]
                    aa=[r['conditions'][m+'_'+a]for r in ss];bb=[r['conditions'][m+'_'+b]for r in ss];diff=[x['success']-y['success']for x,y in zip(aa,bb)]
                    paired[scope][m+'_'+a+' minus '+b+' '+subgroup]=dict(change=stats(ss,diff),wins=diff.count(1),losses=diff.count(-1),ties=diff.count(0),balanced_frames=sum(x['pulse_frames']==y['pulse_frames']for x,y in zip(aa,bb)),balanced_actual_history_exposure=sum(x['restored_observations_in_query_histories']==y['restored_observations_in_query_histories']for x,y in zip(aa,bb)),queries=stats(ss,[x['queries_any']-y['queries_any']for x,y in zip(aa,bb)]))
        for con in FILTERS:
            training[scope][con]=stats(sel,[r['conditions']['smooth_'+con]['success']-r['conditions']['raw_'+con]['success']for r in sel])
        def delta(r,m):return r['conditions'][m+'_ema']['success']-r['conditions'][m+'_raw']['success']
        training[scope]['interaction']=stats(sel,[delta(r,'smooth')-delta(r,'raw')for r in sel])
    assert len(receipts)==504 and len(rows)==36
    save(root/'rows.json',rows);save(root/'prefixes.json',aud)
    save(root/'scores.json',dict(primary='Native task success, smooth-trained touch pulse minus +20 delayed touch pulse, seed11. Bootstrap intervals across 12 task identities. Positive favors immediate restoration. Baseline established separately for each motor/sensor cross.',tables=tables,paired=paired,cross_training=training,rollouts=len(receipts),distinct_starts=24,complete_seed_task_start_blocks=len(rows),native_control_ticks=sum(v['steps']for r in rows for v in r['conditions'].values()),pulse_prefixes=len(aud),matched_prefix_controls=sum(a['conserved_prefix_controls']for a in aud),prefix_mismatches=errors,receipts=receipts))
if __name__=='__main__':score(Path(sys.argv[1]))
