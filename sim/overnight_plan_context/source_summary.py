"""Summarize frozen source-only intervention, gradient and runtime parity receipts."""
from pathlib import Path
import json,sys
import numpy as np
from plan_register import ARMS,SEEDS,sha,save

def run(root):
    source=root/'source';audit=json.loads((source/'plan_swap_scores.json').read_text())
    grads=json.loads((source/'routing_gradients.json').read_text())['models']
    parity=json.loads((source/'live_parity.json').read_text())['rows']
    report={};rng=np.random.default_rng(817)
    for name in ARMS:
        tags=[f'{name}_{s}' for s in SEEDS];frames=[audit['predictions'][tag] for tag in tags]
        groups=[r['task'] for r in frames[0]]
        assert all([r['task'] for r in rows]==groups for rows in frames)
        cols=['loss','donor_TV','reverse_TV','donor_regret_delta','reverse_regret_delta']
        by_case=np.mean([[[r[k] for k in cols] for r in rows] for rows in frames],0);g=np.asarray(groups)
        values=np.asarray([by_case[g==k].mean(0) for k in sorted(set(groups))])
        idx=rng.integers(len(values),size=(5000,len(values)))
        dots=[c for tag in tags for c in parity[tag]['cases']]
        report[name]=dict(source_tasks=len(values),windows=len(g),mean=values.mean(0).tolist(),paired_task_ci=np.quantile(values[idx].mean(1),[.025,.975],axis=0).tolist(),
            timing_action_cost_gradient={k:float(np.mean([grads[t]['gradient'][k] for t in tags])) for k in grads[tags[0]]['gradient']},
            expected_turn_relative_improvement_over_zero=float(np.mean([grads[t]['expected_turn_improvement_over_zero'] for t in tags])),
            parity=dict(blocks=len(dots),cut_matches=sum(v['natural_cut_match'] for v in dots),gripper_disagreements=sum(v['plan_gripper_disagreements'] for v in dots),
                        max_arm_command_difference=max(v['plan_arm_max_abs'] for v in dots),max_hazard_abs=max(v['probability_max_abs'] for v in dots),
                        expert_issued_arm_mae=float(np.mean([v['expert_issued_arm_mae'] for v in dots])),
                        expert_issued_gripper_mismatch=float(np.mean([v['expert_issued_gripper_mismatch'] for v in dots]))))
    save(root/'source_mechanism.json',dict(source_protocol=sha(source/'plan_swap_protocol.json'),columns=cols,matched=audit['cohort']['matched'],candidates=audit['cohort']['total'],results=report))
if __name__=='__main__':run(Path(sys.argv[1]))

