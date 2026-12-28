"""Aggregate measured acquisition proximity over the same supported native tasks."""
import json,sys
from pathlib import Path
import numpy as np
from audit_time import write

def summary(root):
    r=root/'event_timing';pairs=[('historical_revised','old_turn','within_bend'),('physical_revised','physical_turn','within_bend'),('trained_emitted','emitted_turn','emitted_bend'),
                                  ('trained_direct','physical_direct','conditional_probability'),('raw_visual','physical_turn','raw_full_bend'),('measured_aperture_speed','physical_turn','measured_finger_speed'),('previous_gripper_switch','physical_turn','previous_jaw_switch')]
    doc={}
    for truth in ['acquire','release']:
        scores={};support=None
        for label,model,metric in pairs:
            v=[json.loads((r/f'{model}_{n}.json').read_text()) for n in [11,22,33]]
            rows=[a['scores'][metric][truth] for a in v];tasks=sorted(rows[0]['by_task']);val=np.mean([[x['by_task'][t] for t in tasks] for x in rows],axis=0)
            ii=np.random.default_rng(501).integers(len(tasks),size=(10000,len(tasks)));ci=np.quantile(val[ii].mean(1),[.025,.975]);scores[label]=dict(auc=float(val.mean()),ci95=ci.tolist(),by_task=dict(zip(tasks,val.tolist())),per_seed=[x['task_balanced_auc'] for x in rows])
            support=dict(physical_tapes=v[0]['cases_with_named_targets'],candidate_windows=v[0]['windows'],informative_tapes=rows[0]['cases'],informative_task_names=len(tasks),positive_candidate_windows=rows[0]['positive_windows'],within_tape_same_phase_pairs=rows[0]['matched_pairs'])
        diff={}
        for a in ['physical_revised','trained_emitted','trained_direct']:
            for b in ['raw_visual','measured_aperture_speed']:
                vals=np.array([scores[a]['by_task'][t]-scores[b]['by_task'][t] for t in tasks]);diff[a+'_minus_'+b]=dict(auc_delta=float(vals.mean()),paired_task_ci95=np.quantile(vals[ii].mean(1),[.025,.975]).tolist())
        doc[truth]=dict(support=support,auc=scores,paired_difference=diff)
    write(r/'summary.json',dict(interpretation='On recorded actions, order candidate instants in the same scene at the same phase by evidence of an upcoming named grasp or release within three controls. The estimator averages within native scene and instruction. It does not estimate whether changing plans would improve the goal.',endpoints=doc))
if __name__=='__main__':summary(Path(sys.argv[1]))
