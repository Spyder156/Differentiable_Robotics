"""Match funded selections with all five measured physical outcomes, then decompose timing and selection."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from protocol import sha,write
from fund import funded,fixed

def interval(x,groups):
    x=np.asarray(x,dtype=float);groups=np.array(groups);uniq=sorted(set(groups))
    vg=np.array([np.mean(x[groups==i],axis=0) for i in uniq])
    samples=np.random.default_rng(295136).integers(len(uniq),size=(10000,len(uniq)))
    return dict(mean=np.mean(vg,axis=0).tolist(),ci95=np.quantile(vg[samples].mean(1),[.025,.975],axis=0).tolist(),independent_groups=len(uniq))

def native(root):
    plan=json.loads((root/'protocol.json').read_text());prior=root.parent/'grasp_branch/timing';meta={};physical={};steps={};evidence={}
    for r in (json.loads(s) for s in (prior/'native_outcomes.jsonl').read_text().splitlines() if s.strip()):
        k=r['trial_id'];j=[0,1,3,5,8].index(int(r['lift_step']));physical.setdefault(k,[-1]*5)[j]=int(r['success']);steps.setdefault(k,[-1]*5)[j]=int(r['steps_from_closure'])
        meta[k]=dict(family='historical',group=int(k[1:4]),base=int(k[1:4]));evidence.setdefault(k,{})[str(j)]=r['verified_fork']
    assert len(physical)==96 and all(len(v)==5 and min(v)>=0 for v in physical.values())
    for c in plan['cases']:
        k=c['key'];meta[k]=dict(family=c['family'],group=c['group'],base=c['init'])
        po=root/'outcomes'/(k+'.npz');px=root/'observations'/(k+'.npz')
        with np.load(po,allow_pickle=False) as f,np.load(px,allow_pickle=False) as p:
            assert np.array_equal(f['native_hashes'],p['native_hashes'])
            assert f['pay'].shape==(5,) and set(f['pay'].tolist())<={0,1}
            assert f['frames'].shape==(5,4,128,128,3)
            physical[k]=f['pay'].astype(int).tolist();steps[k]=f['steps'].astype(int).tolist()
            evidence[k]=dict(native_prefixes=f['native_hashes'].tolist(),native_outcomes=sha(po),observations=sha(px))
    return meta,physical,steps,evidence

def report(root):
    lock=json.loads((root/'choice_lock.json').read_text());assert lock['choices']==sha(root/'choices.jsonl') and lock['training']==sha(root/'fit_lock.json')
    meta,rewards,steps,evidence=native(root);write(root/'native_matrix.json',dict(choices_precede_scoring=sha(root/'choice_lock.json'),options=[0,1,3,5,8],meta=meta,outcomes=rewards,steps=steps,fingerprints=evidence))
    rows=[json.loads(line) for line in (root/'choices.jsonl').read_text().splitlines()]
    by=defaultdict(dict)
    for row in rows:
        assert row['id'] not in by[row['cohort'],row['model']]
        by[row['cohort'],row['model']][row['id']]=row
    results={};comp={};mechan={};table=[];oracle={};quality=json.loads((root/'forecast_quality.json').read_text());forecast={}
    with (root/'outcome_matrix.csv').open('w',newline='') as f:
        cols=['id','family','layout','native_init','continue','retry_1','retry_3','retry_5','retry_8'];writer=csv.writer(f);writer.writerow(cols)
        for key in sorted(rewards):writer.writerow([key,meta[key]['family'],meta[key]['group'],meta[key]['base'],*rewards[key]])
    for cohort in ['historical','source_scene','new_task']:
        ids=sorted(k for k,m in meta.items() if m['family']==cohort);assert len(ids)==96
        groups=[meta[k]['base'] for k in ids];layout=[meta[k]['group'] for k in ids]
        y=np.array([rewards[k] for k in ids]);ns=np.array([steps[k] for k in ids]);ii=np.arange(len(ids));out={};suc={};fix={};cs={}
        for (tag,name),data in by.items():
            if tag!=cohort:continue
            assert set(data)==set(ids)
            chosen=np.array([data[k]['choice'] for k in ids])
            guard=np.array([data[k]['fund_guard'] for k in ids])
            if name!='alternating_fixed5':
                scores=np.array([data[k]['scores'] for k in ids]);replay,gg=funded(np.array(ids),scores,lock['thresholds'][name]);assert np.array_equal(replay,chosen) and np.array_equal(gg,guard)
            else:assert np.array_equal(fixed(ids),chosen)
            assert (chosen!=0).sum()==48
            actual=y[ii,chosen];forced={int(t):y[ii,np.where(chosen>0,j,0)] for j,t in enumerate((0,1,3,5,8)) if j}
            assigned=chosen>0;same=forced[5];suc[name]=actual;fix[name]=same;cs[name]=chosen
            counts=np.bincount(chosen,minlength=5).tolist()
            out[name]=dict(placed=int(actual.sum()),trials=len(ids),calls=48,guard_last=int(guard.sum()),choice_counts=counts,
                mean_control_ticks=float(ns[ii,chosen].mean()),placement_rate=interval(actual,groups),
                success_same_ids_force={str(t):int(v.sum()) for t,v in forced.items()},timing_minus_forced5=interval(actual-same,groups),
                timing_gains=int(np.sum(actual>same)),timing_losses=int(np.sum(actual<same)),
                selected_opportunity_oracle=int(np.where(assigned,y[:,1:].max(1),y[:,0]).sum()))
            if name!='alternating_fixed5':
                native_adv=y[:,1:]-y[:,:1];sq=(scores-native_adv)**2
                out[name]['native_advantage_mse']=interval(sq.mean(1),groups)
                out[name]['mse_by_opportunity']=sq.mean(0).tolist()
                out[name]['predicted_advantage_by_opportunity']=scores.mean(0).tolist()
                out[name]['observed_advantage_by_opportunity']=native_adv.mean(0).tolist()
            for i,k in enumerate(ids):
                table.append([cohort,k,meta[k]['group'],meta[k]['base'],name,chosen[i],[0,1,3,5,8][chosen[i]],guard[i],actual[i],same[i],ns[i,chosen[i]],*(data[k]['scores'] if data[k]['scores'] is not None else ['']*4)])
        pairs=[]
        for size in ('full','quarter'):
            prefix=lambda op:f'{size}_{op}_ensemble'
            for a,b in [('full_tangent','direct'),('full_tangent','signed2'),('forecast_tangent','forecast_direct'),('forecast_tangent','full_tangent'),('forecast_direct','direct'),('full_tangent','full_tangent_unit'),('forecast_tangent','forecast_tangent_carry'),('forecast_direct','forecast_direct_carry')]:
                pairs.append((prefix(a),prefix(b)))
            for a in ('direct','signed2','full_tangent','forecast_direct','forecast_tangent'):pairs.append((prefix(a),'alternating_fixed5'))
        for a in ('direct','signed2','full_tangent','forecast_direct','forecast_tangent'):pairs.append((f'full_{a}_ensemble',f'quarter_{a}_ensemble'))
        pairs.extend([('full_full_tangent_ensemble','legacy2_ensemble'),('full_signed2_ensemble','legacy2_ensemble')])
        deltas={};seed_summary={}
        for a,b in pairs:
            dif=suc[a]-suc[b];selected=fix[a]-fix[b];timing=(suc[a]-fix[a])-(suc[b]-fix[b]);assert np.array_equal(dif,selected+timing)
            rec=dict(total=interval(dif,groups),new_layout_interval=interval(dif,layout),selection_at_fixed5=interval(selected,groups),timing_surplus=interval(timing,groups),
               successes_a_only=int((dif>0).sum()),successes_b_only=int((dif<0).sum()),different_launch_ids=int(((cs[a]>0)!=(cs[b]>0)).sum()))
            if a.endswith('_ensemble') and b.endswith('_ensemble'):
                da=np.stack([suc[a.replace('_ensemble','_'+str(n))]-suc[b.replace('_ensemble','_'+str(n))] for n in (11,22,33)])
                rec['per_seed_success_deltas']=da.sum(1).tolist();rec['three_seed_mean']=interval(da.mean(0),groups)
            deltas[a+'__minus__'+b]=rec
        best=y[:,1:].max(1);delta=best-y[:,0];top=np.argsort(-delta,kind='stable')[:48];v=y[:,0].copy();v[top]=best[top]
        oracle[cohort]=dict(always_continue=int(y[:,0].sum()),always_retry={str(t):int(y[:,j].sum()) for j,t in enumerate((0,1,3,5,8)) if j},
            outcome_sensitive_to_retry_time=int(np.sum(np.ptp(y[:,1:],axis=1)>0)),outcome_sensitive_to_any_option=int(np.sum(np.ptp(y,axis=1)>0)),
            cases_all_fail=int(np.sum(y.max(1)==0)),cases_all_succeed=int(np.sum(y.min(1)==1)),funded_joint_oracle=int(v.sum()))
        # Source/test files retain their original row ordering. Restore forecast scores to the same IDs.
        testfile=root/('historical.npz' if cohort=='historical' else 'fresh.npz')
        with np.load(testfile) as f:
            rawids=f['ids'].tolist()
        fileids=[k for k in rawids if k in ids];assert len(fileids)==len(ids)
        forecast[cohort]={}
        for key,vv in quality.items():
            if not vv[cohort]:continue
            q=dict(zip(fileids,vv[cohort]));arr=np.array([q[k] for k in ids]);forecast[cohort][key]=dict(
                predicted_mse=interval(arr[:,0],groups),hold_mse=interval(arr[:,1],groups),carry_mse=interval(arr[:,2],groups),
                predicted_minus_carry_mse=interval(arr[:,0]-arr[:,2],groups))
        results[cohort]=out;comp[cohort]=deltas
    with (root/'policy_matrix.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['cohort','id','layout','native_init','model','option','retry_tick','funded_guard','placed','same_ID_fixed5_placed','controls_from_closure','score1','score3','score5','score8']);writer.writerows(table)
    write(root/'results.json',dict(choice_lock=sha(root/'choice_lock.json'),native_lock=sha(root/'native_matrix.json'),policies=results,comparisons=comp,oracle=oracle,forecast=forecast,
        total_observed_test_branches=5*len(rewards),fresh_physical_paths=960,historical_paths=480,native_actor='Shared original feedback primitive; acquires the actual simulator grasp site for refresh and uses supplied plate pose for transport; gate receives only observations.'))
    for k,out in results.items():print(k,{p:int(out[p]['placed']) for p in ['alternating_fixed5','full_direct_ensemble','full_signed2_ensemble','full_full_tangent_ensemble','full_forecast_direct_ensemble','full_forecast_tangent_ensemble']},oracle[k],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)

