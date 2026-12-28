"""Prospective transfer to gentle contact interventions; reuse the original labeled gallery."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from protocol import sha
from pick_transfer import prepare,descriptors,gallery,analyze,index
from joint import JointActor
from transfer_turns import norm

def assess(margins,rows):
    results={}
    for label in ('all','exclude sham','sham','grip_selected','retention_selected','motor unseen'):
        mask=np.array([r['split']!='train' and (
            label=='all' or (label=='exclude sham' and r['mode']!='sham')
            or r['mode'] in ('nominal',label) and label in ('sham','grip_selected','retention_selected')
            or label=='motor unseen' and r['source'].startswith('10_') and r['mode']!='sham') for r in rows])
        selected=[r for r,ok in zip(rows,mask) if ok]
        if not selected:continue
        out=analyze(margins[mask],selected)
        for split,v in out.items():
            rr=[r for r in selected if r['split']==split];lookup={r['group']:r['held'] for r in rr if r['mode']=='nominal'}
            v['total_matched_comparisons']=sum(r['mode']!='nominal' and r['group'] in lookup for r in rr)
            v['unchanged_outcomes']=v['total_matched_comparisons']-v['pairs'];v['matched_groups']=len(lookup)
        results[label]=out
    return results

@torch.inference_mode()
def main(root):
    out=root/'gentle_transfer';out.mkdir(exist_ok=True);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    original=root/'data/acquisition_transfer';fresh=root/'data/gentle_acquisition_transfer'
    a,xa,la=prepare(root,original);b,xb,lb=prepare(root,fresh)
    use=np.array([r['split']=='train' for r in a]);training=[r for r,t in zip(a,use) if t]
    assert len(training)==1738;names={r['instruction'] for r in training}
    for r in b:r['split']='newlayout' if r['instruction'] in names else 'newtask'
    rows=training+b;assert len({r['id'] for r in rows})==len(rows)
    arrays=[np.concatenate([aa[use],bb]) for aa,bb in zip(xa,xb)];del xa,xb
    z,q,u,t=[torch.as_tensor(v,device='cuda') for v in arrays];lang=torch.cat([la[use],lb])
    nom,ok=index(rows);evalmask=np.array([r['split']!='train' for r in rows])&ok
    for i in np.flatnonzero(evalmask):
        assert np.array_equal(arrays[2][i],arrays[2][nom[i]]) and np.array_equal(arrays[3][i],arrays[3][nom[i]])
    original_weights=json.loads((root/'pick_transfer/scores.json').read_text())['weights']
    report={};saved={}
    def record(key,margins):
        report[key]={k:assess(v,rows) for k,v in margins.items()}
        for k,v in margins.items():saved[key+'/'+k]=v
    for name,x in [('camera',arrays[0]),('measured_state',arrays[1]),('commands',arrays[2])]:
        d=descriptors(x);record(name,gallery(d,d,rows))
    for m in ('turn','direct','fixed','detached_turn','inertial_turn'):
        ensembles={}
        for seed in (11,22,33):
            k=f'{m}_{seed}';file=root/'models'/(k+'.pt');assert sha(file)==original_weights[k]
            model=JointActor(m).cuda().eval();model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'])
            for view in ('natural','nominal_robot','nominal_camera'):
                parts=[];memory=[];gate=[]
                for first in range(0,len(rows),24):
                    i=np.arange(first,min(first+24,len(rows)));j=np.where(evalmask[i],nom[i],i)
                    vi=j if view=='nominal_camera' else i;qi=j if view=='nominal_robot' else i
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        h,path=model.observe(z[vi].float(),q[qi],u[qi],t[i],lang[i]);s,_=model.hazard(h,path)
                    parts.append(path[:,-3:].float().cpu().numpy());memory.append(h[:,-1].float().cpu().numpy());gate.append(s.float().cpu().numpy())
                data=descriptors(np.concatenate(parts))
                data.update(motor_state=norm(np.concatenate(memory)),native_gate=np.concatenate(gate))
                if view=='natural':ref=data
                margins=gallery(ref,data,rows);record(k+'/'+view,margins);ensembles.setdefault(view,[]).append(margins)
            print(k,flush=True)
        for view,group in ensembles.items():record(m+'_ensemble/'+view,{k:np.mean([v[k] for v in group],0) for k in group[0]})
    dump=dict(results=report,original_gallery_sha=sha(original/'complete.json'),new_archive_sha=sha(fresh/'complete.json'),original_weights=original_weights,source_rows=len(training),query_rows=len(b),query_exclusions=json.loads((fresh/'complete.json').read_text()).get('excluded'))
    tmp=out/'scores.part';tmp.write_text(json.dumps(dump,indent=2,allow_nan=False));tmp.replace(out/'scores.json')
    (out/'rows.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(out/'margins.npz',**saved)
    (out/'complete').write_text('Gentle acquisition rankings verified.\n')
if __name__=='__main__':main(Path(sys.argv[1]))
