"""Learn a causal stopping rule from a complete train-only native payoff matrix."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

STEPS = (1, 3, 5, 8)
FOLDS = 5
RIDGE = 2.0
WEIGHTS = (0.5, 0.2, 0.3)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tie_priority(trial):
    return int.from_bytes(hashlib.sha256(('stopping-tie-'+trial).encode()).digest()[:8],'big')


def features(prefix, visual):
    with np.load(prefix) as data:
        end = int(data['decision_idx']) + 1
        state = data['proprio'][:end].astype(float)
        action = data['prev_action'][:end].astype(float)
    with np.load(visual) as data:
        embedding = data['inertia'][:end].astype('float32')
    aperture = state[:, 6] - state[:, 7]
    offset = state[:, 6] + state[:, 7]
    fingers = np.r_[aperture[-1], aperture[-4], aperture[-8], aperture[-12],
                    offset[-1], offset[-4], aperture[-1]-aperture[-4], aperture[-1]-aperture[-8]]
    motion = np.r_[state[-1,:3]-state[-4,:3], state[-1,:3]-state[-12,:3],
                   action[-1,:3], action[-4,:3], action[-8,:3]]
    recent = embedding[-3:].mean(0)
    visual = np.concatenate([recent, recent-embedding[-8:-5].mean(0), recent-embedding[-16:-13].mean(0)])
    return fingers, motion, visual


def normalize(block, reference, label):
    if label == 2:
        # Preserve directions in the encoder representation; scale slots by train-only RMS variation.
        parts = np.split(reference, 3, axis=1)
        scale = np.repeat([max(x.std(axis=0).mean(), 1e-4) for x in parts], parts[0].shape[1])
    else:
        scale = np.maximum(reference.std(axis=0), 1e-4 if label == 0 else 2e-4)
    center = reference.mean(axis=0)
    return np.clip((block-center)/scale, -8, 8), center, scale


def rows_for(root, timing):
    train_rows = [json.loads(f.read_text()) for f in sorted((root/'train_rewards').glob('*.json'))]
    if len(train_rows) != 240:
        raise ValueError('Expected all 240 train payoff matrices')
    train_ids = [r['trial_id'] for r in train_rows]
    labels = np.array([r['rewards'] for r in train_rows], dtype=float)
    groups = np.array([r['group'] for r in train_rows])
    if labels.shape != (240,5) or not np.isin(labels,[0,1]).all() or set(groups)!=set(range(30)):
        raise ValueError('Incomplete training labels or split mismatch')
    val_rows = read_rows(timing/'validation.jsonl')
    test_rows = read_rows(timing/'test.jsonl')
    val_ids = sorted({r['trial_id'] for r in val_rows})
    test_ids = sorted({r['trial_id'] for r in test_rows})
    if len(val_ids)!=64 or len(test_ids)!=96 or {r['group'] for r in val_rows}!=set(range(30,38)) or {r['group'] for r in test_rows}!=set(range(38,50)):
        raise ValueError('Unexpected blind evaluation groups')
    ids = train_ids+val_ids+test_ids
    if len(ids)!=len(set(ids)):
        raise ValueError('Scene split overlap')
    kernels, serialized = [], {}
    for stage, step in enumerate(STEPS):
        by_trial = []
        for i, trial in enumerate(ids):
            base = root if i < len(train_ids) else timing
            name = f'{trial}_t{step:02d}.npz'
            by_trial.append(features(base/'prefixes'/name, base/'features'/name))
        kernel = np.zeros((len(ids),len(train_ids)))
        for label, observations in enumerate(zip(*by_trial)):
            block = np.array(observations)
            z, center, scale = normalize(block,block[:len(train_ids)],label)
            dist = cdist(z, z[:len(train_ids)], metric='sqeuclidean')
            bandwidth = max(np.median(dist[:len(train_ids)][np.triu_indices(len(train_ids),1)]),1e-8)
            kernel += WEIGHTS[label]*np.exp(-dist/(2*bandwidth))
            key = f's{stage}_b{label}'
            serialized[key+'_center'] = center
            serialized[key+'_scale'] = scale
            serialized[key+'_train'] = z[:len(train_ids)].astype('float32')
            serialized[key+'_bandwidth'] = bandwidth
        kernels.append(kernel)
    return kernels, labels, groups, val_ids, test_ids, serialized


class BackwardInduction:
    def __init__(self, kernels, labels, groups):
        self.kernels = kernels
        self.labels = labels
        self.folds = groups % FOLDS
        self.full = (1 << FOLDS) - 1

    @lru_cache(None)
    def subset(self, mask):
        return np.flatnonzero(((1 << self.folds) & mask) != 0)

    @lru_cache(None)
    def factor(self, stage, mask):
        idx = self.subset(mask)
        k = self.kernels[stage][np.ix_(idx,idx)]
        return cho_factor(k + RIDGE*np.eye(len(idx)),check_finite=False)

    def fit_reward(self, stage, mask, target):
        mean = target.mean()
        beta = cho_solve(self.factor(stage,mask), target-mean, check_finite=False)
        return mean, beta, target.min(), target.max()

    def predict(self, stage, mask, idx, head):
        mean, beta, lo, hi = head
        prediction = mean + self.kernels[stage][np.ix_(idx,self.subset(mask))] @ beta
        return np.clip(prediction,lo,hi)

    def train(self, price, targets=None):
        @lru_cache(None)
        def head(stage, mask):
            idx = self.subset(mask)
            wait = self.labels[idx,0].copy()
            if stage+1 < len(STEPS):
                for fold in range(FOLDS):
                    if not mask & (1<<fold):
                        continue
                    local = np.flatnonzero(self.folds[idx]==fold)
                    held = idx[local]
                    other = mask ^ (1<<fold)
                    # The entire later policy runs without outcomes from these initial states.
                    chosen = choose(stage+1,other,held)
                    wait[local] = self.labels[held,chosen] - price*(chosen>0)
            target = self.labels[idx,stage+1] - price - wait
            if targets is not None and mask==self.full:
                targets[:,stage] = target
            return self.fit_reward(stage,mask,target)

        def choose(start, mask, idx):
            chosen = np.zeros(len(idx),dtype=int)
            for stage in range(start,len(STEPS)):
                active = np.flatnonzero(chosen==0)
                if not len(active):
                    break
                score = self.predict(stage,mask,idx[active],head(stage,mask))
                chosen[active[score>0]] = stage+1
            return chosen

        return [head(s,self.full) for s in range(len(STEPS))]

    def choose(self, heads, idx):
        choice = np.zeros(len(idx),dtype=int)
        for stage, head in enumerate(heads):
            active = np.flatnonzero(choice==0)
            scores = self.predict(stage,self.full,idx[active],head)
            choice[active[scores>0]] = stage+1
        return choice


def fit(root, timing):
    lock = root/'lock'
    if (lock/'freeze.json').exists():
        raise FileExistsError('Secondary stopping choices already locked')
    lock.mkdir(exist_ok=True)
    kernels, rewards, groups, val_ids, test_ids, model = rows_for(root,timing)
    induction = BackwardInduction(kernels,rewards,groups)
    cal = np.arange(240,240+len(val_ids))
    test = np.arange(cal[-1]+1,cal[-1]+1+len(test_ids))
    grid = []
    best = None
    for price in np.linspace(0,1,41):
        heads = induction.train(price)
        val = induction.choose(heads,cal)
        calls = int((val!=0).sum())
        grid.append([float(price),calls])
        criterion = (abs(calls-len(cal)/2),price)
        if best is None or criterion < best[0]:
            best = criterion,price,heads,calls
    _,price,heads,calls = best
    targets = np.empty((len(rewards),len(STEPS)))
    induction.train(price,targets=targets)
    train_ids = [p.stem for p in sorted((root/'train_rewards').glob('*.json'))]
    np.savez_compressed(lock/'targets.npz',advantage=targets,trial_id=np.asarray(train_ids),price=price)
    choices = {'stopping': induction.choose(heads,test)}
    fixed_thresholds = {}
    fixed_scores = {}
    for stage, step in enumerate(STEPS):
        fixed = induction.fit_reward(stage,induction.full,rewards[:,stage+1]-rewards[:,0])
        scores = induction.predict(stage,induction.full,cal,fixed)
        ranked = sorted(((float(s),tie_priority(i)) for s,i in zip(scores,val_ids)),reverse=True)
        boundary = ranked[calls-1] if calls else (float(scores.max()+1),0)
        if sum(pair >= boundary for pair in ranked)!=calls:
            raise RuntimeError('Fixed-time rate matching failed')
        fixed_thresholds[str(step)] = list(boundary)
        test_scores = induction.predict(stage,induction.full,test,fixed)
        name = 'fixed_'+str(step)
        fixed_scores[name] = dict(zip(test_ids,map(float,test_scores)))
        chosen = [(score,tie_priority(tid))>=boundary for score,tid in zip(test_scores,test_ids)]
        choices[name] = (stage+1)*np.asarray(chosen,dtype=int)
        model[f's{stage}_beta'],model[f's{stage}_bias'] = heads[stage][1],heads[stage][0]
        model[f's{stage}_bounds'] = np.asarray(heads[stage][2:])
    scores_file = lock/'scores.jsonl'
    with scores_file.open('w') as out:
        for stage, step in enumerate(STEPS):
            scores = induction.predict(stage,induction.full,test,heads[stage])
            for trial,score in zip(test_ids,scores):
                row = dict(id=f'{trial}_t{step:02d}',trial_id=trial,lift_step=step,score=float(score))
                out.write(json.dumps(row)+'\n')
    np.savez_compressed(lock/'model.npz',**model)
    records = [dict(policy=name,trial_id=trial,lift_step=(0,*STEPS)[int(arm)],
                    fixed_score=fixed_scores.get(name,{}).get(trial))
               for name,arms in choices.items() for trial,arm in zip(test_ids,arms)]
    (lock/'choices.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    label_hash = hashlib.sha256()
    for f in sorted((root/'train_rewards').glob('*.json')):
        label_hash.update(f.read_bytes())
    freeze = dict(utc=datetime.now(timezone.utc).isoformat(),train_trials=len(rewards),val_trials=len(cal),test_trials=len(test),
                  selected_price=float(price),calibration_calls=calls,validation_price_grid=grid,fixed_thresholds=fixed_thresholds,
                  train_payoff_sha256=label_hash.hexdigest(),targets_sha256=digest(lock/'targets.npz'),script_sha256=digest(Path(__file__)),
                  choices_sha256=digest(lock/'choices.jsonl'),scores_sha256=digest(scores_file),model_sha256=digest(lock/'model.npz'),
                  test_manifest_sha256=digest(timing/'test.jsonl'))
    (lock/'freeze.json').write_text(json.dumps(freeze,indent=2))
    print('Sealed:',len(records),'decisions, price',price,'validation refreshes',calls,flush=True)


def score_current(model, stage, prefix, visual):
    blocks = features(prefix,visual)
    kernel = None
    for label, block in enumerate(blocks):
        key = f's{stage}_b{label}'
        transformed = np.clip((block-model[key+'_center'])/model[key+'_scale'],-8,8)
        d = ((model[key+'_train']-transformed)**2).sum(axis=1)
        component = WEIGHTS[label]*np.exp(-d/(2*model[key+'_bandwidth']))
        kernel = component if kernel is None else kernel+component
    score = model[f's{stage}_bias'] + kernel@model[f's{stage}_beta']
    return float(np.clip(score,*model[f's{stage}_bounds']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('timing',type=Path)
    args = parser.parse_args()
    fit(args.root,args.timing)
