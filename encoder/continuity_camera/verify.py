"""Independent integrity checks on the mirrored recording, model, split and result registers."""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(h):
    info=json.loads((h/'data_lock.json').read_text());plan=info['plan'];groups=defaultdict(set);ticks=defaultdict(set);evs=defaultdict(set);counts=defaultdict(int);windows=defaultdict(int);j=0
    for t in range(40):
        source=h.parent/'dec29_joint_pixels/shards'/f'task_{t}.npz';assert sha(source)==info['tasks'][str(t)]['source']
        with np.load(source) as f:
            a=f['actions'];p=f['prev'];I=f['index']
            labels=np.where((a[:,:,-1]>=0)!=(p[:,4:,-1]>=0),np.where(a[:,:,-1]>=0,1,2),0)
        for row,cls,index in zip(plan[j:j+len(labels)],labels,I):
            part=row['part'];windows[part]+=1;assert [row['task'],row['ep'],row['start']]==index[1:].tolist()
            g=(t,row['ep']);groups[part].add(g)
            for k,e in enumerate(cls):
                tick=(*g,row['start']+k);ticks[part].add(tick)
                if e:evs[part].add((*tick,int(e)));counts[part]+=1
        j+=len(labels)
    assert len(plan)==j==1008
    for k in groups:
        for k2 in groups:
            if k!=k2:assert not groups[k]&groups[k2]
    split={k:dict(windows=windows[k],episodes=len(groups[k]),distinct_target_ticks=len(ticks[k]),window_target_ticks=windows[k]*24,unique_signed_switches=len(evs[k]),switch_occurrences=counts[k],event_bearing_instructions=len({r[0] for r in evs[k]}),tasks=len({r[0] for r in groups[k]})) for k in groups}
    for k,n in {'train':540,'familiar':180,'validation':108,'withheld':180}.items():assert split[k]['windows']==n
    chk={};arm_files=[];thresholds=[];batches={};delta_by_seed={}
    for lockp in sorted(h.glob('*_fit_lock.json')):
        lock=json.loads(lockp.read_text());assert lock['data']==sha(h/'data_lock.json')
        for tag,d in lock['arms'].items():
            p=h/'models'/(tag+'.pt');pbest=h/'models'/(tag+'.best.pt')
            assert sha(p)==d['fixed_sha'] and sha(pbest)==d['selected_sha']
            fp=h/'evaluation'/(tag+'_fixed.json');rec=json.loads(fp.read_text())
            assert rec['checkpoint_sha']==d['fixed_sha'];u=json.loads((h/'use'/(tag+'.json')).read_text());assert u['weights']==d['fixed_sha']
            for part in ('familiar','withheld'):
                timing=rec['results'][part]['motor']['clean']['macro'];assert abs(u['results'][part]['true']['macro']['mae']-timing['mae'])<2e-5
                with np.load(h/'evaluation'/(tag+'_fixed_'+part+'.npz')) as q:
                    true=[plan[i] for i in q['ids']];assert all(x['part']==part for x in true) and len(true)==split[part]['windows']
                    assert int((q['events']!=0).sum())==counts[part] and np.isfinite(q['probs']).all()
            physical=json.loads((h/'physical'/(tag+'_test.json')).read_text())['rows'];assert len(physical)==40*2*2 and len({r['key'] for r in physical})==40
            assert all(len(r['choices'])==7 for r in physical)
            meta=json.loads((h/'models'/(tag+'.json')).read_text());assert tag.startswith('frozen') or all(g['grad']['transformer']>0 and g['grad']['grid']>0 for g in meta['gradients'])
            thresholds.append([tag,d['threshold'],d['chosen']]);arm_files.append(tag)
        chk[lockp.name]=sha(lockp)
    receipt=json.loads((h/'archive_receipt.json').read_text());assert receipt['original_shards']==40 and receipt['native_branch_recordings']==340
    out=dict(splits=split,gradient_verified=True,all_clean_use_tolerances=2e-5,physical_test_records_per_model=160,branch_inputs_per_state=7,validated_models=len(arm_files),arms=arm_files,locks=chk,thresholds=thresholds,minimum_source_feature_cosine=min(q['min_source_cos'] for q in info['tasks'].values()),archive=receipt)
    (h/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(models=len(arm_files),splits=split,source_cos=out['minimum_source_feature_cosine'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
