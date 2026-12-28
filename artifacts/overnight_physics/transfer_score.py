"""Check that acquisition rankings survive task exposure and physical disturbance controls."""
import json
from pathlib import Path
import numpy as np

def summarize(root):
    out=root/'joint/pick_transfer';receipt=out/'scores.json';physics=root/'evidence/realized_motion.json'
    if not receipt.exists() or not physics.exists():return {}
    rows=json.loads((out/'rows.json').read_text());indices={r['id']:i for i,r in enumerate(rows)}
    pairs=[p for p in json.loads(physics.read_text())['all_pairs'] if p['opposite'] and p['split'] in ('newtask','newlayout') and p['id'] in indices and p['ref'] in indices]
    models={'turn':'turn_ensemble/natural/signed_turn','direct':'direct_ensemble/natural/signed_turn','geometric magnitude':'turn_ensemble/natural/magnitude','geometric last state':'turn_ensemble/natural/state','measured state':'measured_state/natural/signed_turn','same robot':'turn_ensemble/nominal_robot/signed_turn','same cameras':'turn_ensemble/nominal_camera/signed_turn','condition prior':'source_condition_prior/natural/state'}
    with np.load(out/'margins.npz') as f:pred={k:f[v] for k,v in models.items()}
    result={}
    for panel,eligible in [('four acquisition-unseen instructions',[p for p in pairs if p['split']=='newtask']),('three motor-unseen instructions',[p for p in pairs if p['split']=='newtask' and p['id'].startswith('10_')]),('familiar acquisition instructions on new layouts',[p for p in pairs if p['split']=='newlayout'])]:
        panel_result={}
        for subset,subset_pairs in [('all',eligible),('exclude ejection',[p for p in eligible if p['mode']!='slip']),('maximum 25 mm XY separation',[p for p in eligible if p['peak_relative_xy_mm']<=25])]+[(m,[p for p in eligible if p['mode']==m]) for m in ('slick','slip','offset_near','offset_far')]:
            tally={};per_task={};n=len(subset_pairs)
            for p in subset_pairs:
                i=indices[p['id']];j=indices[p['ref']];r=rows[i];assert r['held']!=rows[j]['held']
                one={k:float((s[i]-s[j])*(1 if r['held'] else -1)>0)+.5*float(s[i]==s[j]) for k,s in pred.items()}
                for k,v in one.items():tally[k]=tally.get(k,0)+v
                per_task.setdefault(r['instruction'],[]).append(one['turn']-one['direct'])
            if n:
                deltas=np.array([np.mean(v) for v in per_task.values()])
                boot=np.random.default_rng(84).choice(deltas,(5000,len(deltas))).mean(1)
                panel_result[subset]=dict(n=n,points=tally,tasks=len(deltas),paired_task_delta=float(deltas.mean()),paired_task_ci=np.quantile(boot,[.025,.975]).tolist(),
                    per_task={k:dict(n=len(v),delta=float(np.mean(v))) for k,v in per_task.items()})
        result[panel]=panel_result
    original=json.loads(receipt.read_text())['results']
    for key,split in [('four acquisition-unseen instructions','newtask'),('familiar acquisition instructions on new layouts','newlayout')]:
        for method,k in [('turn','turn_ensemble'),('direct','direct_ensemble')]:
            ref=original[k+'/natural']['signed_turn'][split];found=result[key]['all']
            assert found['points'][method]==ref['points'] and found['n']==ref['pairs']
    f=root/'pick_transfer_controls.json';tmp=f.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2));tmp.replace(f)
    return result
if __name__=='__main__':
    import sys
    for k,v in summarize(Path(sys.argv[1])).items():
        print(k,[(s,z['n'],z['points']['turn'],z['points']['direct']) for s,z in v.items()])

