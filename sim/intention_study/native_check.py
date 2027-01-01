"""Independently verify each real actuator tape and summarize matched whole-task and acquisition outcomes."""
from collections import Counter
import argparse,json,time
from pathlib import Path
import numpy as np
from native_roster import H
from native_mirror import save,sha,manifests


def visits(hit):
    return int(np.sum(hit&~np.r_[False,hit[:-1]]))


def first_reacquisition(hit,rise):
    # Require a held lift, four complete controls without bilateral grasp, and two ticks of renewed grasp.
    held_lift=False;released=0;qualified_release=False;renewed=0
    for tick,(grip,height) in enumerate(zip(hit,rise)):
        if grip:
            if qualified_release:
                renewed+=1
                if renewed>=2:return tick
            held_lift=held_lift or height>=.025;released=0
        else:
            renewed=0
            if held_lift:released+=1
            if released>=4:qualified_release=True
    return None


def recovered_lift(hit,rise):
    return first_reacquisition(hit,rise) is not None


def score(path,c,job,hashcheck):
    with np.load(path,allow_pickle=False) as x:
        tag=job['tag'];cid=c['id'];assert (str(x['id']),str(x['tag']),str(x['suite']),int(x['layout']),int(x['task']))==(cid,tag,c['suite'],c['layout'],c['task'])
        n=int(x['steps']);g=bool(x['goal']);assert len(x['q'])==len(x['front'])==len(x['wrist'])==len(x['clauses'])==len(x['grasp'])==len(x['rise'])==n+1 and bool(x['clauses'][-1].all())==g
        a=x['a'];req=x['requested'];q=x['q'];t=np.arange(n);launch=x['launch'];up=x['update_ticks'];ages=t-launch[np.searchsorted(launch,t,side='right')-1];idx=np.searchsorted(up,t,side='right')-1
        np.testing.assert_array_equal(ages,x['age']);assert np.all((ages>=0)&(ages<20)) and np.isfinite(a).all() and np.max(abs(a))<=1 and np.all(abs(a[:,6])==1)
        queued=x['plans'][idx,ages];np.testing.assert_array_equal(queued,x['queued']);assert np.isfinite(x['tokens']).all() and x['tokens'].shape==(len(launch),96)
        for s in range(0,n,20):
            cuts=launch[(launch>=s)&(launch<min(n,s+20))]-s;assert len(cuts) and cuts[0]==0
            if s+20<=n:assert len(cuts)==2
            if len(cuts)>1:assert len(cuts)==2 and 5<=cuts[1]<=15
        if job['schedule']=='fixed':np.testing.assert_array_equal(launch,np.arange(0,n,10))
        if job['kind']=='command':
            if job['study']=='direct':np.testing.assert_allclose(req,queued,rtol=1e-5,atol=1e-5)
            else:np.testing.assert_array_equal(req,queued)
        at=int(x['override_tick']);actual_override=(at>=0 and at<n);assert len(x['override_token'])==int(actual_override)
        if actual_override:
            ci=np.searchsorted(launch,at,side='right')-1;np.testing.assert_array_equal(x['replaced_token'][0],x['tokens'][ci]);mode=str(x['override_kind']);donor={'sham':x['tokens'][ci],'previous':x['tokens'][ci-1],'zero':np.zeros(96,'f')}[mode];np.testing.assert_array_equal(x['override_token'][0],donor);assert ages[at]==5;np.testing.assert_array_equal(up,np.sort(np.r_[launch,at]))
        else:np.testing.assert_array_equal(up,launch)
        if at<0:np.testing.assert_array_equal(a,req)
        else:np.testing.assert_array_equal(a[at:],req[at:])
        pinned=job['schedule']=='pinned'
        if pinned:
            teacher=H/'native/trials'/job['reference']/(cid+'.npz');assert str(x['teacher_trace_sha'])==sha(teacher)
            with np.load(teacher) as other:seconds={int(v//20):int(v%20) for v in other['launch'] if v%20}
            np.testing.assert_array_equal(launch,[i for i in range(n) if i%20 in (0,seconds.get(i//20,10))]);fallback=sum(i//20 not in seconds for i in launch if i%20)
        else:fallback=0
        ids=x['targets'].astype(int);names=x['objects'].tolist();grasp=x['grasp'];rise=x['rise'];target=[]
        for j in ids:
            hit=grasp[:,j];lift=hit&(rise[:,j]>=.025);target.append(dict(name=names[j],held=bool(hit.any()),lifted25mm=bool(lift.any()),max_held_lift=float(rise[hit,j].max()) if hit.any() else None,grasp_segments=visits(hit),lost_and_reacquired=visits(hit)>=2,regained_after_held_lift=recovered_lift(hit,rise[:,j])))
        names_other=[i for i in range(len(names)) if i not in set(ids)];otherheld=bool(grasp[:,names_other].any()) if names_other else False
        result=dict(id=cid,suite=c['suite'],task=int(c['task']),layout=c['layout'],reward_familiar=bool(c['source_reward_task']),goal=g,steps=n,queries=len(launch),complete_blocks=n//20,launch_phases=(launch[launch%20>0]%20).tolist(),has_named_target=bool(len(ids)),named_target_grasp=any(v['held'] for v in target),named_target_lift=any(v['lifted25mm'] for v in target),named_loss_reacquire=any(v['lost_and_reacquired'] for v in target),named_regained_after_lift=any(v['regained_after_held_lift'] for v in target),any_other_grasp=otherheld,targets=target,feedback_arm_mae=float(abs(queued[:,:6]-req[:,:6]).mean()),feedback_jaw_changes=int(np.sum(queued[:,6]!=req[:,6])),override=actual_override,geometry_fallback_second_calls=int(fallback),initial=x['initial'].tolist(),checkpoint=str(x['checkpoint']),file_sha256=hashcheck)
        if at>=0:
            p=H/'native/trials'/job['reference']/(cid+'.npz');assert str(x['parent_trace_sha'])==sha(p)
            with np.load(p) as r:
                m=min(at,n,int(r['steps'])); reached=at<n and at<int(r['steps']);eq={k:np.array_equal(x[k][:m+(k in ('q','front','wrist'))],r[k][:m+(k in ('q','front','wrist'))]) for k in ('a','q','front','wrist')};eq['issued_commands']=np.array_equal(x['requested'][:m],r['a'][:m]);eq['initial']=np.array_equal(x['initial'],r['initial']);eq['reached']=(at<n)==(at<int(r['steps']));eq['tokens']=np.array_equal(x['tokens'][launch<m],r['tokens'][r['launch']<m]);eq['prefix_duration']=n==int(r['steps']) if not reached else True
                if reached:
                    eq['fork_physics']=np.array_equal(x['fork_physics'][x['fork_tick']==at],r['fork_physics'][r['fork_tick']==at]);eq['observed_causal_state']=np.array_equal(x['observed'][at],r['observed'][at]);eq['previous_applied']=np.array_equal(x['a'][at-1],r['a'][at-1]);eq['current_phase']=int(x['age'][at])==int(r['age'][at])==5
                    stop=min(at+5,n,int(r['steps']));base_grasp=r['grasp'][:,ids];base_rise=r['rise'][:,ids];actual_grasp=grasp[:,ids]
                    result.update(named_at_fork=bool(base_grasp[at].any()),named_pre_fork=bool(base_grasp[:at+1].any()),named_lift_at_fork=bool((base_grasp[at]&(base_rise[at]>=.025)).any()),named_eligible_at_fork=bool(len(ids)),named_during_five=bool(actual_grasp[at+1:stop+1].any()),baseline_named_during_five=bool(base_grasp[at+1:stop+1].any()))
                    result.update(first_arm_delta=float(abs(a[at,:6]-r['a'][at,:6]).max()),first_jaw_delta=bool(a[at,6]!=r['a'][at,6]),end_commit_ee_mm=float(1000*np.linalg.norm(q[stop,:3]-r['q'][stop,:3])),comparison_tick=int(stop),code_shift_norm=float(np.linalg.norm(x['override_token'][0]-x['replaced_token'][0])))
                result.update(reached=reached,strict_prefix=all(eq.values()),prefix=eq)
        return result


def paired(a,b):
    keys=sorted(set(a)&set(b));gr=sorted({(a[k]['suite'],a[k]['task']) for k in keys});ix=np.array([gr.index((a[k]['suite'],a[k]['task'])) for k in keys]);delta=np.array([int(a[k]['goal'])-int(b[k]['goal']) for k in keys]);rng=np.random.default_rng(20270101);samples=rng.integers(len(gr),size=(10000,len(gr)));freq=np.bincount(ix,minlength=len(gr));diff=np.bincount(ix,weights=delta,minlength=len(gr));ci=np.quantile(diff[samples].sum(1)/freq[samples].sum(1),[.025,.975]);return dict(n=len(keys),n_instructions=len(gr),left_goals=sum(a[k]['goal'] for k in keys),right_goals=sum(b[k]['goal'] for k in keys),wins=int((delta>0).sum()),losses=int((delta<0).sum()),difference=float(delta.mean()),paired_task_bootstrap_95=ci.tolist(),same_initial_signature=sum(a[k]['initial']==b[k]['initial'] for k in keys))


def summarize(rows):
    named=[r for r in rows if r['has_named_target']];return dict(n=len(rows),goals=sum(r['goal'] for r in rows),queries=sum(r['queries'] for r in rows),controls=sum(r['steps'] for r in rows),complete_blocks=sum(r['complete_blocks'] for r in rows),second_phase=dict(Counter(i for r in rows for i in r['launch_phases'])),named_eligible=len(named),named_grasp=sum(r['named_target_grasp'] for r in named),named_lift=sum(r['named_target_lift'] for r in named),named_loss_reacquired=sum(r['named_loss_reacquire'] for r in named),named_loss_reacquired_and_goal=sum(r['named_loss_reacquire'] and r['goal'] for r in named),named_regained_after_lift_and_goal=sum(r['named_regained_after_lift'] and r['goal'] for r in named),jaw_feedback_edits=sum(r['feedback_jaw_changes'] for r in rows))


def main():
    n=H/'native';a,b,c=manifests(n);variants=a+b+c+json.loads((n/'supplement.json').read_text())['variants'];cases={x['id']:x for x in json.loads((n/'roster.json').read_text())['nominal']};extra=json.loads((n/'no_prior/roster.json').read_text());variants+=extra['variants'];cases.update({x['id']:x for x in extra['cases']});confirm=json.loads((n/'no_prior_confirmation/roster.json').read_text());variants+=confirm['variants'];cases.update({x['id']:x for x in confirm['cases']});done={};summary={};written=set()
    while True:
        for v in variants:
            tag=v['tag'];d=n/'audit'/tag;done.setdefault(tag,{})
            for rc in (n/'digests'/tag).glob('*.json'):
                key=rc.stem
                if key in done[tag]:continue
                p=n/'trials'/tag/(key+'.npz');q=d/(key+'.json');
                if not p.exists():continue
                cached=json.loads(q.read_text()) if q.exists() else {}
                if 'named_regained_after_lift' in cached and (not cached.get('reached',False) or 'named_at_fork' in cached):r=cached
                else:
                    dig=sha(p);assert dig==json.loads(rc.read_text())['sha256'];r=score(p,cases[key],v,dig);save(q,r)
                done[tag][key]=r
            if len(done[tag])==len(v['cases']) and tag not in summary:
                rs=list(done[tag].values());summary[tag]={label:summarize(rr) for label,rr in [('all',rs),('familiar-short',[r for r in rs if r['suite']!='10']),('unseen-long',[r for r in rs if r['suite']=='10']),('reward-held-short',[r for r in rs if r['suite']!='10' and not r['reward_familiar']]),('reward-familiar',[r for r in rs if r['reward_familiar']])]};save(n/'scores'/f'{tag}.json',summary[tag]);written.add(tag)
        if len(summary)==len(variants):save(n/'same_case_summaries.json',summary);return
        time.sleep(9)

if __name__=='__main__':main()
