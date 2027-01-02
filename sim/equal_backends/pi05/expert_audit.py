"""Action-space error on one prespecified real window per source-validation episode."""
import hashlib
import numpy as np

def evaluate(bank,predict,params):
    rows=[]
    for e in sorted(bank.groups['validation']):
        raw=hashlib.sha256(f'fullpi-act-audit-v1/{e}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(raw[:8],'little'));t=int(rng.integers(4,len(bank.actions[e])-10+1))
        row=bank.window(e,t);b={k:v[None] for k,v in row.items() if k!='a'}
        noise=rng.standard_normal((1,10,32),dtype=np.float32)
        out=np.asarray(predict(params,b,noise))[0,:,:7]
        physical=bank.scale(out,'a',inverse=True);assert np.isfinite(physical).all()
        expert=bank.actions[e][t:t+10]
        played=np.clip(physical,-1.,1.)
        err=np.abs(played[:,:6]-expert[:,:6])
        rows.append(dict(id=e,source_task=int(bank.by_id[e]['task']),start=t,noise_hash=hashlib.sha256(noise.tobytes()).hexdigest(),
            arm_mae=float(err.mean()),jaw_correct=int(np.sum((physical[:,6]>=0)==(expert[:,6]>=0))),
            coordinates_outside_bounds=int(np.sum(np.abs(physical)>1)),per_phase_arm_mae=err.mean(1).tolist(),
            raw_first_control=physical[0].tolist(),expert_first=expert[0].tolist()))
    return dict(episodes=len(rows),real_controls=len(rows)*10,arm_mae=float(np.mean([r['arm_mae'] for r in rows])),
        jaw_correct=sum(r['jaw_correct'] for r in rows),rows=rows,
        scope='Source validation, one same deterministic window and flow sample per episode. Native units, executed-bound six-axis error; no new task success inferred.')
