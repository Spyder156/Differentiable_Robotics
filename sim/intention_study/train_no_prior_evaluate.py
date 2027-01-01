"""Evaluate both independently refitted actors under the same causal sensor restrictions."""
from collections import defaultdict
import json
import numpy as np
import torch

from no_prior_motor import NoPriorMotor
from train import FIRST, R, predictions, segments, sha, write
from train_long import Bank
from train_no_prior import O, SEEDS
from train_sensors import episode, interval


def checkpoints(condition):
    return [(str(seed), NoPriorMotor.load(O / 'models' / f'{condition}_{seed}_1800.pt')) for seed in SEEDS]


def sensor_score(rows):
    counts = defaultdict(lambda: np.zeros(5))
    for r in rows:
        key = r['condition'], r['model'], r['task'], r['live']
        counts[key] += [r['ticks'], r['arm_mae_sum'], r['jaw_wrong'], r['jaw_switch_ticks'], r['switches_wrong']]
    tasks = sorted({r['task'] for r in rows})
    table = {}
    for cond in ('normal', 'removed'):
        for mask in range(16):
            code = f'{mask:04b}'
            per_seed = []
            for seed in SEEDS:
                values = np.stack([counts[cond, str(seed), task, code] for task in tasks])
                if cond == 'removed':
                    twin = code[:3] + str(1-int(code[3]))
                    assert np.array_equal(values, np.stack([counts[cond, str(seed), t, twin] for t in tasks]))
                n, a, j, sw, e = values.T
                per_seed.append(np.stack((a/n, j/n, np.divide(e,sw,out=np.full_like(e,np.nan),where=sw>0)),axis=-1))
            table[cond,code] = np.mean(per_seed, axis=0)
    out = {}
    for (cond,code), x in table.items():
        base = table[cond,'1111']
        out.setdefault(cond,{})[code] = dict(mean=np.nanmean(x,axis=0).tolist(), arm_delta=interval(x[:,0]-base[:,0]),
                jaw_delta=interval(x[:,1]-base[:,1]))
    comparison = table['removed','1111'] - table['normal','1111']
    out['removed_minus_normal_full'] = {'arm': interval(comparison[:,0]), 'jaw': interval(comparison[:,1])}
    out['tasks'] = tasks
    return out


def sensor_study():
    splits = json.loads((R/'inputs/design.json').read_text())['splits']
    with np.load(R/'inputs/text_clip.npz') as z:
        text = torch.tensor(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f'),device='cuda')
    rows=[]
    for cond in ('normal','removed'):
        models = checkpoints(cond)
        for rec in splits['validation']:
            result = episode(models,rec,text)
            rows.extend(dict(r,condition=cond) for r in result)
        del models
    assert len(rows)==131*16*6
    write(O/'sensor_scores.json',sensor_score(rows))
    write(O/'sensor_episodes.json',rows)


@torch.inference_mode()
def long_study():
    saved = np.load(R/'unseen/errors.npz')
    all_errors = {}
    results = {}
    for cond in ('normal','removed'):
        models=checkpoints(cond)
        bank=Bank(models[0][1])
        for key, current in [('episode',bank.episode),('task',bank.task),('begin',bank.start)]:
            assert np.array_equal(saved[key],current),key
            all_errors[key]=current
        for seed,m in models:
            errors=[]
            for i in range(0,len(bank.a),64):
                truth=bank.a[i:i+64]
                _,action,*_ =predictions(m,bank.h[i:i+len(truth)])
                y=m.native(action)
                arm=segments((y[...,:6]-truth[:,None,:,:6]).abs().mean(-1))[:,10-FIRST]
                jaw=segments(((y[...,6]>0)!=(truth[:,None,:,6]>0)).float())[:,10-FIRST]
                errors.append(torch.stack([arm,jaw],-1).cpu().numpy())
            name=f'{cond}_{seed}'
            v=np.concatenate(errors)
            all_errors[name]=v
            results[name] = np.asarray([v[bank.task==t].mean(0) for t in range(10)])
        del models,bank
    summaries={c:np.mean([results[f'{c}_{s}']for s in SEEDS],axis=0) for c in ('normal','removed')}
    diff=summaries['removed']-summaries['normal']
    np.savez_compressed(O/'long_errors.npz',**all_errors)
    write(O/'long_scores.json',dict(episodes=len(np.unique(all_errors['episode'])),tasks=10,blocks=len(all_errors['task']),
                per_seed={n:v.tolist() for n,v in results.items()},mean={k:v.mean(0).tolist() for k,v in summaries.items()},
                removed_minus_normal=dict(arm=interval(diff[:,0]),jaw=interval(diff[:,1]))))


if __name__=='__main__':
    torch.set_num_threads(1)
    assert (O/'selected.json').is_file() and (R/'unseen/verified.json').is_file()
    sensor_study()
    long_study()
    files=['sensor_scores.json','sensor_episodes.json','long_errors.npz','long_scores.json','selected.json','features.ready.json','cohort_amendment.json']
    write(O/'readout_complete.json',dict(files={name:sha(O/name) for name in files},held_episodes=131,excluded_episodes=379,models=6,conditions=16))
