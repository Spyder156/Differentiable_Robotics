"""Test whether the order of two measured visual changes transfers between tasks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from straight_model import VisualEncoder


SEEDS = (11, 22, 33)
# Every candidate belongs to the design. The first probe had seen the earlier
# endpoint-planning results, never the action-order results.
DESIGN = {
    'source': '240 independent source branches with seven constant commands, no changing-command example. 60 disjoint source validation histories. The source branch generator uses matched initial states for all commands.',
    'test': 'Seven goal-image actions on 30 LIBERO-10 histories. Order recognition on all 20 previously captured 49-continuation LIBERO-10 histories, with the actual midpoint and terminal observations. All ten instruction IDs are omitted from the action-frame fit. These are secondary analyses of known cohorts.',
    'transfer': 'Estimate one shared linear action frame from source changes. No model is trained on a pair of changing commands, on a correspondence between episodes, or on a task name, human skill or phase label. The readout alone observes the original motor commands in the source calibration set.',
    'readouts': 'Given a pair of candidate motor sequences AB and BA, choose which generated an observed triplet. Compare signed area against its absolute coordinates, an unsigned angle, endpoints, a midpoint alone and both velocities in time order. All use the same frozen feature vectors and source prototypes. Ties receive half credit. This is a retrospective inverse probe.',
    'planning': 'Choose the command for a supplied goal image without access to any intermediate or final observation from a candidate at test time. Seven-way candidate prototypes come from source action-conditioned changes. Source-validation only chooses shrinkage for this separate forward-goal criterion.',
    'training': 'Source directions are the seven action-specific mean changes. A regularized within-action covariance maps image differences into coordinates that predict the source actions. Compare raw Euclidean coordinates, extracted action frame, and the same training after independently permuting source action IDs per start.',
    'source_choice': 'Select shrinkage among 0.05, 0.25, 1 by accuracy for the seven future images at tick eight on source validation. First listed wins a tie. Use the identical selected value for the correct and the permuted-label negative control.',
    'inference': '10,000 paired bootstrap draws of the ten test instruction IDs. Aggregate starts, candidate goals and pretrained encoder seeds within each instruction. Standard error reflects instruction sampling only.',
    'scope': 'Observability of a change after execution and open-loop short-horizon inverse planning. Task completion requires a separate closed-loop policy evaluation.',
}


def save(path, value):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prototypes(raw):
    return raw.mean(axis=0)


def camera(root, model, seed):
    if model == 'raw':
        return None
    folder = 'guarded/models' if model.startswith('guarded_') else 'models'
    name = model.removeprefix('guarded_')
    ck = torch.load(root / folder / f'small_{name}_{seed}.pt', map_location='cpu', weights_only=True)
    net = VisualEncoder(False).eval()
    net.load_state_dict(ck['encoder'])
    return net


@torch.inference_mode()
def encode(net, x):
    x = x.astype(np.float32, copy=False)
    if net is not None:
        x = torch.cat([net(z) for z in torch.from_numpy(x).split(32)]).numpy()
    return x.reshape(*x.shape[:-2], -1)


def load_source(root, rows):
    starts, futures = [], []
    for row in rows:
        with np.load(root/'counterfactual/features'/(row['key']+'.npz')) as f:
            starts.append(f['hist'][-1])
            futures.append(f['future'])
    return np.stack(starts), np.stack(futures)


def measure(net, bundle):
    starts, ends = [encode(net, x) for x in bundle]
    return np.diff(np.concatenate([np.broadcast_to(starts[:, None, None],
                       (*ends.shape[:2], 1, ends.shape[-1])), ends], axis=2), axis=2)


def frame(samples, shrink):
    # Both four-tick segments contribute. Global source drift is shared by classes.
    mu = prototypes(samples)
    residual = (samples - mu).reshape(-1, samples.shape[-1]).astype(np.float64)
    cov = residual.T @ residual / len(residual)
    contrasts = mu.mean(axis=1)
    contrasts = contrasts - contrasts.mean(axis=0)
    scale = np.trace(cov) / len(cov)
    transform = np.linalg.solve((1-shrink)*cov + shrink*scale*np.eye(len(cov)), contrasts.T)
    return transform.astype(np.float32)


def planning(samples, vecs):
    observed = samples.sum(axis=2)
    predicted = vecs.sum(axis=1)
    dist = ((observed[:, :, None]-predicted)**2).sum(axis=-1)
    # Credit genuine ties uniformly; order of the command list cannot improve accuracy.
    match = np.isclose(dist, dist.min(axis=2, keepdims=True), rtol=1e-6, atol=1e-15)
    return np.diagonal(match/match.sum(2, keepdims=True), axis1=1, axis2=2).mean(1)


def project(x, w):
    return x if w is None else x @ w


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def area(x, y):
    a, b = np.triu_indices(x.shape[-1], 1)
    return x[..., a]*y[..., b]-x[..., b]*y[..., a]


def choice(correct, reversed_score):
    tied = np.isclose(correct, reversed_score, atol=1e-10, rtol=1e-6)
    return np.where(tied, .5, correct > reversed_score).astype(float)


def score_order(observed, mu, phys):
    # Both possible orders consist of the same commands. Action identity and
    # initial posture alone cannot distinguish them. Each actual order is tested.
    pairs = np.array([(i,j) for i in range(7) for j in range(7) if i!=j])
    a, b = pairs.T
    indices = a*7+b
    back = b*7+a
    x, y = observed[indices,0], observed[indices,1]
    u, v = mu[a,0], mu[b,1]
    rev_u, rev_v = mu[b,0], mu[a,1]
    def distance(x, a, b):
        return choice(-((x-a)**2).sum(-1), -((x-b)**2).sum(-1))
    def cos(x, y):
        return (unit(x)*unit(y)).sum(-1)
    def area_cos(x,y,u,v):
        # Exterior product inner product is the determinant of a 2x2 Gram matrix.
        xx,yy,uu,vv=map(unit,(x,y,u,v))
        return ((xx*uu).sum(-1)*(yy*vv).sum(-1)-(xx*vv).sum(-1)*(yy*uu).sum(-1))/np.maximum(1e-8,
               np.sqrt(np.maximum(0.,1-(xx*yy).sum(-1)**2)*np.maximum(0.,1-(uu*vv).sum(-1)**2)))
    obs_angle = cos(x,y)
    ans = {
        'endpoint': distance(x+y,u+v,rev_u+rev_v),
        'midpoint_only': distance(x,u,rev_u),
        'second_only': distance(y,v,rev_v),
        'ordered_changes': choice(-((x-u)**2+(y-v)**2).sum(-1),-((x-rev_u)**2+(y-rev_v)**2).sum(-1)),
        'signed_area': choice(area_cos(x,y,u,v), area_cos(x,y,rev_u,rev_v)),
        'unsigned_angle': choice(-abs(obs_angle-cos(u,v)),-abs(obs_angle-cos(rev_u,rev_v))),
    }
    if x.shape[-1] <= 7:
        obs=np.abs(area(x,y)); fwd=np.abs(area(u,v)); rev=np.abs(area(rev_u,rev_v))
        ans['absolute_area'] = choice(cos(obs,fwd),cos(obs,rev))
    pos = np.linalg.norm(phys[indices,:3]-phys[back,:3],axis=-1)
    jaw = np.abs((phys[indices,6]-phys[indices,7])-(phys[back,6]-phys[back,7]))
    visible = (pos>.003)|(jaw>.005)
    return {k:dict(all=float(v.mean()), physical=float(v[visible].mean()) if visible.any() else None) for k,v in ans.items()}, int(visible.sum())


def run(root, composed, out):
    out.mkdir(exist_ok=True,parents=True)
    plan = dict(**DESIGN, code=digest(Path(__file__)), source_protocol=digest(root/'counterfactual/protocol.json'))
    locked=out/'protocol.json'
    if locked.exists() and json.loads(locked.read_text())!=plan:raise ValueError('Changed registered analysis')
    save(locked,plan)
    if composed is None:
        return
    all_rows=json.loads((root/'counterfactual/protocol.json').read_text())['rows']
    splits={s:[r for r in all_rows if r['split']==s] for s in ('train','validation','novel')}
    source={s:load_source(root,rs) for s,rs in splits.items()}
    orders=json.loads((root/'composition/protocol.json').read_text())['items']
    assert len(orders)==20 and len(splits['train'])==240
    for model in ('raw','guarded_prediction','guarded_straight','straight'):
        for seed in ((11,) if model=='raw' else SEEDS):
            dest=out/f'{model}_{seed}.json'
            if dest.is_file():continue
            net=camera(root,model,seed)
            tr,va,te=(measure(net,source[s]) for s in ('train','validation','novel'))
            rng=np.random.default_rng(4187)
            perm=np.stack([row[rng.permutation(7)] for row in tr])
            shrinkages=(.05,.25,1.)
            transforms=[frame(tr,v) for v in shrinkages]
            val=[planning(va@w,prototypes(tr@w)).mean() for w in transforms]
            best=int(np.argmax(val));results={}
            for mode,w,train in [('euclidean',None,tr),('action_frame',transforms[best],tr),('shuffled_frame',frame(perm,shrinkages[best]),perm)]:
                mu=prototypes(project(train,w))
                seven=planning(project(te,w),mu); rows=[]
                for row in orders:
                    file=composed/(row['key']+'.npz')
                    with np.load(file) as f:
                        origin,mid,end=[project(encode(net,f[k]),w) for k in ('initial','midpoint','endpoint')]
                        origin=origin.reshape(1,-1);mid=np.repeat(mid,7,axis=0)
                        with np.load(root/'composition/scenes'/(row['key']+'.npz')) as scene:
                            observed=np.stack([mid-origin,end-mid],axis=1);scores,n=score_order(observed,mu,scene['state'])
                        rows.append(dict(key=row['key'],task=row['task'],scores=scores,physical_pairs=n))
                results[mode]=dict(goal=[dict(task=r['task'],value=float(v)) for r,v in zip(splits['novel'],seven)],order=rows)
            save(dest,dict(model=model,seed=seed,shrinkage=shrinkages[best],validation=list(map(float,val)),results=results,lock=digest(locked)))
            print(model,seed,'measured',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--composed',type=Path)
    args=p.parse_args();torch.set_num_threads(2);run(args.root,args.composed,args.out)
