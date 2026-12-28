"""Register physical histories, branch measurements, budgets and immutable source splits."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
TASKS={'source_scene':'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate','new_task':'LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate'}
STAGES=[1,3,5,8]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def write(p,obj):
    p=Path(p);t=p.with_suffix('.part');t.write_text(json.dumps(obj,indent=1,allow_nan=False));t.replace(p)
def register(hdd):
    out=hdd/'dec29_path_recovery';out.mkdir(exist_ok=True)
    rows=[]
    for k,task in TASKS.items():
        rng=np.random.default_rng(29117 if k=='source_scene' else 29119)
        bases=np.tile(np.arange(38,50),2) if k=='source_scene' else rng.permutation(50)[:24]
        for group,base in enumerate(bases):
            slide=rng.uniform(-.018,.018,4)
            for rep in range(4):
                lo,hi=[(0,.008),(.009,.035),(.035,.056),(.056,.085)][rep]
                rr=rng.uniform(lo,hi);theta=rng.uniform(-np.pi,np.pi)
                rows.append(dict(key=f'{k}_g{group:02}_r{rep}',family=k,task=task,group=group,init=int(base),rep=rep,layout=slide.tolist(),offset=(rr*np.array([np.cos(theta),np.sin(theta)])).tolist()))
    plan=dict(cases=rows,stages=STAGES,options=['continue','retry_at_1','retry_at_3','retry_at_5','retry_at_8'],seeds=[11,22,33],
      objective='Four decision points on a common native observation path; sequence likelihood weights all five actually measured future placements. Immediate retry advantage and differentiable expected cumulative realized placement with retry cost .15, plus matched next-observation auxiliary prediction on the forecast pair. No phase labels, endpoint coordinates, goal offsets, contacts, measured outcomes or future frames in inference.',
      inputs='Causal 39-frame spanning history of the original frozen v1c 17x32 exterior frame tokens, measured predecision proprioception and most recently applied command. 1,3,5,8 are opportunity indices, not learned phase labels. Single active instruction per cohort and same robot operation; no distinct language input.',
      splits='All 240 historical source trajectories (30 initial layouts ×8 perturbations) or deterministic two of eight per layout (60). All five branches per source. Fixed update count, no endpoint or held-out checkpoint selection. Budget threshold from 64 independent unlabeled validation trajectories. Native 96-trial legacy evaluation has been used in earlier studies. Primary evidence: separate fresh 96-trial source-scene layouts and 96-trial held-out official LIVING_ROOM_SCENE5 task. Each set has 24 groups with four new grasp disturbances each. Each grasp attempted from independently repeated common physical state.',
      controls=['direct','signed2','full_tangent','forecast_direct','forecast_tangent'],hidden_width=64,stage_indices=[31,33,35,38],updates=400,batch=24,optimizer='AdamW lr .001, weight decay .01, clip 1.0',full_data=240,reduced_data=60,
      resource='Primary exactly one retry token per two incoming episodes on average (four tokens per hash-ordered block of eight). Continuous source-calibrated threshold and causal remaining-budget guard, latest tick8 fallback if every remaining episode must use a token. No access to future trial scores. Same predeclared order for all models. Compare direct and geometry under same funding, also transplant each selection to fixed tick5 and alternately funded fixed tick5. No interventions beyond maximum one per path.',
      metrics='Binary native placement, 50% exact retry spend, paired differences within native layout or base-init clusters, times chosen, unchanged ID+new time counterfactual, reduced-data scaling and all single/ensemble seeds. Fresh scene 6 test has 12 distinct reused legacy initial files with genuinely new poses and perturbations, primary uncertainty resamples the native initial grouping. Scene 5 has 24 distinct native initial files. Sums over two tasks are descriptive; no cross-task population interval.',
      encoder='Original BF16 forward, FP16 storage, existing frozen projections, matched across all heads. Geometry keeps all 64 dimensions of the causal mixer including signed direction coordinates, raw velocity difference and magnitude. The two-coordinate oriented determinant is a historical restricted control.',
      source_reward_manifest=[sha(f) for f in sorted((hdd/'grasp_branch/stopping/train_rewards').glob('*.json'))],
      old_test='A priori reused/native test; no model, input, threshold, or deadline adjustments based on legacy efficacy.')
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:write(p,plan)
    print(sha(p),len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);register(p.parse_args().hdd)

